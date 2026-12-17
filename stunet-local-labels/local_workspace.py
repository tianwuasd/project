import os
from time import perf_counter

import numpy as np
import psutil

from chd_segmentation.artifacts.cache import release_process_working_set
from chd_segmentation.observability.events import event
from chd_segmentation.prediction.workspace import PredictionWorkspace


# 2026-12-17｜STUNet本机工程代码助手：真实Windows工作集回收，不修改概率或路由。
class LocalPredictionWorkspace(PredictionWorkspace):
    def __init__(self, *args, memory_budget_bytes=None, **kwargs):
        super().__init__(*args, **kwargs)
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
