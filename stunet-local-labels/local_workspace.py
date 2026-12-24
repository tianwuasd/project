import os
import math
from contextlib import contextmanager
from time import perf_counter

import numpy as np
import psutil

from chd_segmentation.artifacts.cache import release_process_working_set
from chd_segmentation.observability.events import event
from chd_segmentation.prediction.workspace import PredictionWorkspace


# 2026-12-17｜STUNet本机工程代码助手：真实Windows工作集回收，不修改概率或路由。
class LocalPredictionWorkspace(PredictionWorkspace):
    # 2026-12-17 先心代码助手1-2：临时累加数组只存活到本例输出校验结束。
    @contextmanager
    def buffers(self, shape, spec, native):
        self.in_memory = False
        self.resident_counts = False
        if self.guard is None:
            yield
            return
        padded = tuple(max(a, b) for a, b in zip(shape, spec['patch'], strict=True))
        self.layouts = {'logits': ((spec['num_classes'], *padded), np.float32),
                        'counts': (padded, np.float32), 'native': (tuple(native), np.uint8)}
        size = int(sum(math.prod(dims)*np.dtype(dtype).itemsize for dims, dtype in self.layouts.values()))
        budget = self.guard.snapshot()['budget']
        # 2026-12-24 科研助手1-2。大图仍使用原滑窗次序和浮点精度，计数单独申请主存。
        if self.owner['identity'].get('xy_resident'):
            count_bytes = int(4 * math.prod(padded))
            if count_bytes + max(2**30, 4*self.block_bytes, 3*math.prod(native)) > budget['headroom_bytes']:
                raise MemoryError('可用主存不足以保留计数和原图读回空间')
            with self.guard.admit(count_bytes, label='xy_counts', wait=False) as ready:
                if ready is None:
                    raise MemoryError('未获得滑窗计数的主存额度')
                self.resident_counts = True
                self.count_bytes = count_bytes
                self.window_check_bytes = count_bytes*(spec['num_classes']+1) + 4*math.prod(shape)
                self.trim_statistics.update(storage='ram_image_counts', array_bytes=size,
                                            count_bytes=count_bytes, image_bytes=int(4*math.prod(shape)))
                with self.reserved_case():
                    yield
            return
        # 留出网络、插值和输出回读空间。大图仍使用原有磁盘分块。
        spare = 4*math.prod(shape) + max(2**30, 4*self.block_bytes, 3*math.prod(native))
        if size + spare <= budget['headroom_bytes']:
            with self.guard.admit(size, label='prediction_arrays', wait=False) as ready:
                if ready is not None:
                    self.in_memory = True
                    self.trim_statistics.update(storage='ram', array_bytes=size)
                    with self.reserved_case():
                        yield
                    return
        self.trim_statistics.update(storage='memmap', array_bytes=size)
        yield

    def check_disk(self, amount):
        if not self.in_memory:
            if self.resident_counts and 'counts' in self.layouts:
                # 只扣本次已获准的常驻计数。原图恢复阶段的磁盘检查保持原值。
                if amount != self.window_check_bytes:
                    raise ValueError('滑窗布局与固定版本不符')
                amount -= self.count_bytes
            super().check_disk(amount)

    def progress(self, phase, completed, total, **fields):
        if completed == total:
            self.trim_statistics[phase + '_completed'] = completed
            self.trim_statistics[phase + '_elapsed_seconds'] = perf_counter() - self.phase_start
            self.phase_start = perf_counter()
        super().progress(phase, completed, total, **fields)

    def create(self, name, shape, dtype, fortran=False):
        if not self.in_memory and not (self.resident_counts and name == 'counts'):
            return super().create(name, shape, dtype, fortran)
        if self.layouts.pop(name) != (tuple(shape), dtype):
            raise ValueError('预测数组与已预留布局不符')
        return np.zeros(shape, dtype=dtype, order='F' if fortran else 'C')

    def __init__(self, *args, memory_budget_bytes=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.in_memory = False
        self.phase_start = perf_counter()
        self.process = psutil.Process()
        facts = psutil.virtual_memory()
        self.host_reserve = max(1024 ** 3, int(facts.total * .05))
        self.trim_margin = max(256 * 1024 ** 2, 2 * self.block_bytes)
        self.baseline_rss = self.process.memory_info().rss
        self.rss_trigger = self.baseline_rss + max(512 * 1024 ** 2, int(max(0, facts.available - self.host_reserve) * .5))
        if memory_budget_bytes is not None:
            if memory_budget_bytes < self.baseline_rss:
                raise MemoryError('显式主存额度不足已加载模型及运行状态')
            self.rss_trigger = min(self.rss_trigger, int(memory_budget_bytes * .9))
        self.memory_budget_bytes = memory_budget_bytes
        self.last_trim = float('-inf')
        self.last_trim_rss = self.baseline_rss
        self.trim_statistics = dict(calls=0, seconds=0., observed_rss_drop_bytes=0,
                                    initial_rss_bytes=self.baseline_rss, rss_trigger_bytes=self.rss_trigger,
                                    host_reserve_bytes=self.host_reserve, interval_seconds=5.)

    def release(self, *extra):
        if self.in_memory and not self.guard.client.snapshot().paused:
            return
        super().release(*extra)
        if os.name != 'nt':
            return
        mappings = {id(value): value for value in (*self.maps.values(), *extra) if isinstance(value, np.memmap)}
        mapped_bytes = sum(value.nbytes for value in mappings.values())
        if mapped_bytes <= 64 * 1024 ** 2:
            return
        now = perf_counter()
        rss = self.process.memory_info().rss
        available = psutil.virtual_memory().available
        own_pressure = rss > self.rss_trigger
        host_pressure = available < self.host_reserve + self.trim_margin
        critical = available < self.host_reserve or (
            self.memory_budget_bytes is not None and rss > self.memory_budget_bytes)
        new_pages = rss > self.last_trim_rss + self.trim_margin
        if not (own_pressure or host_pressure) or (now - self.last_trim < 5 and not (critical and new_pages)):
            return
        began = perf_counter()
        release_process_working_set(mapped_bytes)
        after = self.process.memory_info().rss
        elapsed = perf_counter() - began
        self.last_trim, self.last_trim_rss = now, after
        self.trim_statistics['calls'] += 1
        self.trim_statistics['seconds'] += elapsed
        self.trim_statistics['observed_rss_drop_bytes'] += max(0, rss - after)
        event(self.config['run_dir'], 'local_windows_working_set_trim',
              reason='host_pressure' if host_pressure else 'own_rss_budget',
              rss_before_bytes=rss, rss_after_bytes=after, host_available_before_bytes=available,
              mapped_bytes=mapped_bytes, seconds=elapsed)
