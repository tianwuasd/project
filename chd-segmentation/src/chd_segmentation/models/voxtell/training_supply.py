# 2026-12-06，模型未提供，代码助手3：有界只读整卷LRU及按绝对attempt有序的双线程补丁预取。
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from threading import Condition, current_thread
from time import monotonic

import psutil

from ...artifacts.store import digest
from .experiment import sampling_order


class PrefetchCancelled(InterruptedError):
    pass


class PreparedSupply:
    def __init__(self, config, sources, pairs, *, device, check_source, boundary, stride=1):
        from hc06.native_io import inspect_native_volume_bytes, load_native_volume, sample_native_patch

        self.config, self.sources, self.pairs = config, sources, pairs
        self.device, self.check_source, self.boundary = device, check_source, boundary
        if type(stride) is not int or stride not in (1,2):
            raise ValueError('预取步幅仅支持单卡1或双卡2')
        self.stride = stride
        self.inspect, self.load, self.sample = inspect_native_volume_bytes, load_native_volume, sample_native_patch
        self.budget = config['workspace_bytes']
        self.patch_bytes = 6*192**3+1
        # 消费1份+预取2份，另预留两线程pin副本及补丁布尔运算暂存。
        self.patch_reservation_bytes = 5*self.patch_bytes+6*192**3
        if self.budget <= self.patch_reservation_bytes:
            raise MemoryError('工作区不足以容纳三个192³补丁及双线程暂存')
        self.max_bytes = min(int(self.budget*.75),self.budget-self.patch_reservation_bytes)
        self.records, self.leases = OrderedDict(), {}
        self.resident_bytes = 0
        self.condition = Condition()
        self.pool, self.pending, self.next_index = None, {}, None
        self.stopping = False
        self.hits, self.loads, self.evictions = 0, 0, 0
        self.load_seconds, self.sample_seconds = 0., 0.
        self.peak_resident_bytes, self.peak_cached_cases = 0, 0
        self.sample_threads = set()

    @staticmethod
    def stamps(case):
        return tuple((str(Path(case[key]).resolve(strict=True)),Path(case[key]).stat().st_size,
                      Path(case[key]).stat().st_mtime_ns) for key in ('image','label'))

    def evict_until(self, resident_need, workspace_need):
        while (self.resident_bytes+resident_need > self.max_bytes or
               self.resident_bytes+workspace_need+self.patch_reservation_bytes > self.budget):
            name = next((name for name in self.records if self.leases[name] == 0),None)
            if name is None:
                self.condition.wait(.1)
                self.boundary()
                if self.stopping:
                    raise PrefetchCancelled('训练预取已主动停止')
                continue
            record, _ = self.records.pop(name)
            self.resident_bytes -= record['resident_bytes']
            del self.leases[name]
            self.evictions += 1

    def prepare(self, index):
        epoch, cursor = divmod(index,len(self.pairs))
        name,label_id = sampling_order(self.pairs,self.config['seed'],epoch)[cursor]
        case = self.sources[name]
        crop_seed = int(digest([self.config['seed'],epoch,cursor,name,label_id])[:8],16)
        with self.condition:
            while index != self.next_index and not self.stopping:
                self.condition.wait(.1)
            if self.stopping:
                raise PrefetchCancelled('训练预取已主动停止')
            try:
                self.boundary()
                self.check_source(case,label=True)
                stamp = self.stamps(case)
                if name in self.records:
                    record, previous_stamp = self.records[name]
                    if stamp != previous_stamp:
                        raise ValueError('缓存命中时原CT/GT大小或mtime发生变化')
                    self.records.move_to_end(name)
                    self.hits += 1
                else:
                    estimate = self.inspect(case['image'],case['label'])
                    upper = estimate['resident_upper_bound_bytes']
                    workspace = estimate['load_workspace_upper_bound_bytes']
                    if upper > self.max_bytes or workspace+self.patch_reservation_bytes > self.budget:
                        raise MemoryError('单例整卷或载入工作集超过明确LRU/工作区预算')
                    self.evict_until(upper,workspace)
                    memory = psutil.virtual_memory()
                    if memory.available-workspace < memory.total*.05:
                        raise MemoryError('预取整卷的新增工作集将侵入共同5%主存余量')
                    mark = monotonic()
                    record = self.load(case['image'],case['label'],geometry_policy=case['geometry_policy'],
                        dataset=case['dataset'],spacing_xyz=case['spacing_xyz'],spacing_source=case['spacing_source'],
                        source_contract=case['source_contract'])
                    self.load_seconds += monotonic()-mark
                    if self.stamps(case) != stamp:
                        raise ValueError('载入整卷期间原件发生变化')
                    if record['resident_bytes'] > upper:
                        raise MemoryError('真实整卷驻留超过头信息保守估计')
                    self.records[name] = (record,stamp)
                    self.leases[name] = 0
                    self.resident_bytes += record['resident_bytes']
                    self.peak_resident_bytes = max(self.peak_resident_bytes,self.resident_bytes)
                    self.peak_cached_cases = max(self.peak_cached_cases,len(self.records))
                    self.loads += 1
                self.leases[name] += 1
            finally:
                self.next_index += self.stride
                self.condition.notify_all()
        try:
            mark = monotonic()
            batch,geometry = self.sample(record,label_ids=[label_id],known=[True],
                annotation_coverage=case['annotation_coverage'],annotated_voxels=case.get('annotated_voxels'),
                crop_seed=crop_seed,ignore_label_ids=case['ignore_label_ids'])
            actual_patch_bytes = sum(value.numel()*value.element_size() for value in batch.values())
            if actual_patch_bytes != self.patch_bytes:
                raise MemoryError('真实单query补丁张量驻留与预留字节公式不同')
            if self.device.type == 'cuda':
                batch = {key:value.pin_memory() for key,value in batch.items()}
            return dict(name=name,label_id=label_id,crop_seed=crop_seed,epoch=epoch,cursor=cursor,
                        batch=batch,geometry=geometry)
        finally:
            with self.condition:
                self.sample_seconds += monotonic()-mark
                self.sample_threads.add(current_thread().name)
                self.leases[name] -= 1
                self.condition.notify_all()

    def take(self, index, limit):
        if not 0 <= index < limit:
            raise RuntimeError(f'预取累计attempt={index}已达到明确上限{limit}，未增加训练尝试')
        if self.pool is None:
            self.stopping = False
            self.next_index = index
            self.pool = ThreadPoolExecutor(max_workers=2,thread_name_prefix='voxtell-patch')
        for step in range(index,min(index+2*self.stride,limit),self.stride):
            if step not in self.pending:
                self.pending[step] = self.pool.submit(self.prepare,step)
        prepared = self.pending.pop(index).result()
        ahead = index+2*self.stride
        if ahead < limit:
            self.pending[ahead] = self.pool.submit(self.prepare,ahead)
        return prepared

    def clear(self):
        active_error = sys.exc_info()[1]
        with self.condition:
            self.stopping = True
            self.condition.notify_all()
        if self.pool is not None:
            for future in self.pending.values():
                future.cancel()
            self.pool.shutdown(wait=True,cancel_futures=True)
        failures = [(index,future.exception()) for index,future in self.pending.items() if not future.cancelled()]
        failures = [(index,error) for index,error in failures if error is not None and
                    error is not active_error and type(error) is not PrefetchCancelled]
        self.pending.clear()
        self.pool = None
        if failures:
            print(json.dumps(dict(event='voxtell_prefetch_failed',errors=[dict(attempt=index,
                type=type(error).__name__,message=str(error)) for index,error in failures])),flush=True)
            errors = [error for _,error in failures]
            for left,right in zip(errors,errors[1:]):
                left.__context__ = right
            if active_error is None:
                raise errors[0]
            errors[-1].__context__ = active_error.__context__
            active_error.__context__ = errors[0]

    def close(self):
        try:
            self.clear()
        finally:
            with self.condition:
                if any(self.leases.values()):
                    raise RuntimeError('预取结束后仍存在整卷租用')
                self.records.clear()
                self.leases.clear()
                self.resident_bytes = 0
