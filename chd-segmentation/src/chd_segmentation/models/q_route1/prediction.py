from contextlib import contextmanager, ExitStack
from dataclasses import replace
import math
from pathlib import Path
from time import monotonic

import numpy as np
import psutil
import torch

from ...artifacts.cache import release_private_mapping
from ...observability.events import event
from ...prediction.blocks import window_probabilities, restore_blocks
from ...prediction.slabs import slab_probabilities
from ...prediction.frozen_windows import window_options, window_buffer_bytes
from ..stunet.streaming import tiles
from .validation import local_probability
from .validation_store import ValidationWorkspace


MIB = 1024**2


def refreshed(guard):
    handle,began = guard.client.handle,monotonic()
    with handle.condition:
        while handle.state['sampled_monotonic'] < began:
            if handle.cancel.is_set():
                raise InterruptedError('Q预测刷新资源读数时已取消')
            remaining = 2.-(monotonic()-began)
            if remaining <= 0:
                raise TimeoutError('Q预测资源监控两秒内没有新采样')
            handle.condition.wait(timeout=min(.25,remaining))
    return guard.client.snapshot()


def prediction_planner(planner, *, cpu=False, max_threads=None, reserve_available=True):
    def plan(**limits):
        result = planner(**limits)
        if result['admitted']:
            demand = result['demand']
            quota = int(limits['memory_budget_bytes']) if reserve_available else demand.memory_bytes
            if quota < demand.memory_bytes:
                raise MemoryError('Q预测的获准额度小于已核算工作集')
            slots = demand.cpu_slots
            supply = dict(result['supply'],ram_bytes=quota)
            if cpu:
                workers = sum(result['layout']['workers'])
                threads = max(1,(limits['cpu_budget_slots']-workers)//limits['world'])
                if max_threads is not None:
                    threads = min(threads,max_threads)
                slots = workers+threads*limits['world']
                supply.update(cpu_slots=slots,prediction_threads=[threads]*limits['world'])
            result['demand'] = replace(demand,fixed_bytes=demand.fixed_bytes+quota-demand.memory_bytes,cpu_slots=slots)
            result['supply'] = supply
        return result
    return plan


def prediction_plan(shape, patch, original_shape, quota, storage='auto', *, max_block_bytes=None):
    # 2026-12-02，模型未提供，先心代码助手1-2：预算与实际连续滑窗及分块恢复共同使用。
    padded = tuple(max(int(n),int(p)) for n,p in zip(shape,patch))
    voxel = math.prod(map(int,shape))
    coarse = math.prod(math.ceil(int(n)/32)*8 for n in shape)
    fixed = math.prod(patch)*512 + 256*MIB
    minimum_block = max(16*MIB,window_buffer_bytes(patch,11))
    minimum_slab = patch[0]*math.prod(padded[1:])*48
    minimum = fixed + minimum_slab + 8*minimum_block
    arrays = math.prod(padded)*48 + voxel*52 + coarse*1536 + math.prod(original_shape)
    if storage == 'auto':
        storage = 'memory' if fixed+arrays+8*minimum_block <= quota else 'disk'
    if storage not in ('memory','disk'):
        raise ValueError('Q预测存储配置无效')
    if storage == 'memory':
        if fixed+arrays+8*minimum_block > quota:
            raise MemoryError('Q预测显式内存存储超过当前获准额度')
        block = max(minimum_block,(quota-fixed-arrays)//8)
        slab = 0
    else:
        slab = min(math.prod(padded)*48,max(minimum_slab,(quota-fixed)//3))
        block = max(minimum_block,(quota-fixed-slab)//8)
    if max_block_bytes is not None:
        if max_block_bytes < minimum_block:
            raise MemoryError('预测最大块额度不足以容纳单窗口缓冲')
        block = min(block,max_block_bytes)
    return dict(minimum_bytes=minimum,fixed_bytes=fixed,storage=storage,array_bytes=arrays,
                slab_bytes=slab,block_bytes=block,minimum_block_bytes=minimum_block,quota_bytes=int(quota))


class PredictionWorkspace(ValidationWorkspace):
    def __init__(self, config, identity, plan, guard):
        super().__init__(config,identity,plan['block_bytes'],None,storage=plan['storage'],
                         array_budget_bytes=plan['array_bytes'])
        self.prediction_guard = guard
        self.plan = plan
        self.baseline_rss = psutil.Process().memory_info().rss
        self.flush_seconds = 0.

    def release(self, *extra, force=False):
        if self.storage != 'disk':
            return
        # 已持有病例额度；页缓存达到实际额度后批量归还，避免每个小块刷整例文件。
        if not force and psutil.Process().memory_info().rss-self.baseline_rss < self.plan['quota_bytes']//2:
            return
        for value in (*self.maps.values(),*extra):
            if isinstance(value,np.memmap):
                release_private_mapping(value)

    def drop(self, array):
        for key,value in list(self.maps.items()):
            if value is array:
                if isinstance(value,np.memmap):
                    value._mmap.close()
                    (self.path/(key+'.npy')).unlink()
                del self.maps[key]
                return
        raise ValueError('Q预测工作区没有对应数组')

    def __exit__(self, *error):
        for value in self.maps.values():
            if isinstance(value,np.memmap):
                value._mmap.close()
        self.maps.clear()
        self._remove_files()
        return False

    @contextmanager
    def boundary(self):
        guard = self.prediction_guard
        if guard is not None:
            state = guard.client.snapshot()
            if state.cancelled:
                raise InterruptedError('Q预测已取消')
            if state.paused:
                self.release(force=True)
                self.block_bytes = max(self.plan['minimum_block_bytes'],self.block_bytes//2)
                if refreshed(guard).paused:
                    raise MemoryError('Q预测触及整机内存保护，保留已完成病例并停止')
        yield

    def write_probability(self, target, native, first, last, result, reservation=None):
        if reservation is not None:
            raise ValueError('Q预测的输出已包含在病例额度内')
        target[:,native].reshape(target.shape[0],-1)[:,first:last] = result
        self.release()

    def progress(self, phase, completed, total, **fields):
        from time import perf_counter
        now = perf_counter()
        if now-self.last_log >= self.config['logging']['heartbeat_seconds'] or completed == total:
            event(Path(self.config['run_dir'])/'prediction','q_prediction_blocks',case_id=self.identity['case_id'],
                  phase=phase,completed=completed,total=total,storage=self.storage,
                  block_bytes=self.block_bytes,quota_bytes=self.plan['quota_bytes'],**fields)
            self.last_log = now


def export_blocks(probability, dataset, workspace):
    from .adapter import MAPPING,export_probabilities
    mapping = MAPPING[dataset]
    output = workspace.create('layer',(len(mapping),*probability.shape[1:]),np.float32)
    for section in tiles(probability.shape[1:],max(1,workspace.block_bytes//256)):
        with workspace.boundary():
            value = np.array(probability[(slice(None),*section)],copy=True)
            output[(slice(None),*section)] = export_probabilities(value,dataset)
        workspace.release()
    return output


@contextmanager
def predict_source(bundle,entry):
    from .streaming import enabled,full_stream
    if enabled(bundle):
        with full_stream(bundle,entry) as result:
            yield result
        return
    guard = getattr(bundle,'training_guard',None)
    shape,patch = entry['image'].shape[1:],bundle.spec['patch']
    minimum = prediction_plan(shape,patch,entry['source_shape_xyz'],0)['minimum_bytes']
    with ExitStack() as cleanup:
        if guard is None:
            from ...acceleration.host import host_capacity
            resources = bundle.config['execution']
            host = host_capacity()
            virtual = psutil.virtual_memory()
            safe = max(0,int(virtual.total*resources.get('ram_fraction',.8))-(virtual.total-virtual.available))
            quota = min(resources.get('memory_limit_bytes',100_000_000_000),
                        safe,max(0,host['available_bytes']-resources.get('reserve_ram_bytes',4*1024**3)))
        else:
            from ...acceleration.accounting import available
            refreshed(guard)
            handle = guard.client.handle
            with handle.condition:
                quota = int(available(handle.state,protect_pool=True))
                if quota < minimum:
                    raise MemoryError(f'Q预测最小工作区需要{minimum}字节，当前可用{quota}字节')
                ticket = cleanup.enter_context(guard.client.reserve(quota,purpose='q_prediction_case',wait=False))
                if ticket is None:
                    raise MemoryError('Q预测病例额度当前不可用')
        if quota < minimum:
            raise MemoryError(f'Q预测最小工作区需要{minimum}字节，当前可用{quota}字节')
        plan = prediction_plan(shape,patch,entry['source_shape_xyz'],quota,
            bundle.config['execution'].get('validation_storage','auto'),max_block_bytes=(4*2**30
            if bundle.config['execution'].get('memory_policy') == 'shared_host_95' else None))
        event(Path(bundle.config['run_dir'])/'prediction','q_prediction_plan',case_id=entry['case_id'],
              cpu_threads=torch.get_num_threads(),**plan)
        identity = dict(case_id=entry['case_id'],run_dir=bundle.config['run_dir'],operation='prediction')
        workspace = cleanup.enter_context(PredictionWorkspace(bundle.config,identity,plan,guard))
        options = window_options(bundle.device,patch,11,bundle.config['execution'],workspace.block_bytes)
        with torch.inference_mode():
            if workspace.storage == 'memory':
                probability = window_probabilities(entry['image'],bundle.base,patch,11,options,bundle.device,workspace)
            else:
                probability = slab_probabilities(entry['image'],bundle.base,patch,11,options,bundle.device,
                    workspace,None,plan['slab_bytes'])
            if 'counts' in workspace.maps:
                workspace.drop(workspace.maps['counts'])
            diagnostics = []
            probability = local_probability(bundle,entry,probability,workspace,diagnostics=diagnostics)
            exported = export_blocks(probability,bundle.prepared['dataset'],workspace)
            native = restore_blocks(exported,entry,workspace)
        yield native,dict(candidates=len(diagnostics),solver=dict(steps=3,gamma=1.,lambda_=0.5,eta=1/3),
                          rois=diagnostics,execution='bounded',storage=workspace.storage,
                          block_bytes=workspace.block_bytes)
