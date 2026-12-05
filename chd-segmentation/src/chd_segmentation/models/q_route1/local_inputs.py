from dataclasses import asdict
from contextlib import contextmanager, ExitStack
from pathlib import Path
from time import sleep
import os
import math
import weakref

import numpy as np
import torch

from ...acceleration.accounting import expandable
from ...artifacts.cache import release_mapping_range
from ...prediction.blocks import window_probabilities
from ...prediction.slabs import slab_probabilities
from ...prediction.frozen_windows import window_options
from .local_cache import LocalCache
from .preparation import preparation, preparation_options
from .validation import validity
from .validation_candidates import bounded_candidates
from .validation_network import LayerInference, localizer_forward
from .validation_store import ValidationWorkspace


class LocalWorkspace(ValidationWorkspace):
    def __init__(self, *args, directory, **kwargs):
        super().__init__(*args, **kwargs)
        self.path = directory/'work'
        self.flush_seconds = 0.
        self.claim_bytes = 0
        self.ram_arrays = []
        self.peak_array_bytes = 0
        self.output_tickets = ExitStack()
        self.dirty_ranges = {}
        self.dirty_bytes = 0
        self.flush_count = 0

    def release(self, *extra, force=False, required_bytes=0):
        # 2026-11-29，模型未提供，先心代码助手1-2：只在页面额度不足或保护暂停时批量刷盘。
        if not force or not self.dirty_ranges:
            return
        from time import perf_counter
        from ...observability.events import event
        began = perf_counter()
        fields = {}
        if self.guard is not None:
            handle = self.guard.client.handle
            with handle.condition:
                fields = dict(available_bytes=expandable(handle.state),paused=handle.state['paused'])
        event(self.config['run_dir'],'q_probability_pressure_flush',case_id=self.identity.get('case'),
              dirty_bytes=self.dirty_bytes,required_bytes=required_bytes,**fields)
        target = self.maps['logits']
        for begin,end in self.dirty_ranges.values():
            release_mapping_range(target,begin,end,write=True)
        self.flush_seconds += perf_counter()-began
        self.flush_count += 1
        self.dirty_ranges.clear()
        self.dirty_bytes = 0
        self.output_tickets.close()

    def write_probability(self, target, native, first, last, result, reservation=None):
        if reservation is not None:
            self.output_tickets.enter_context(reservation)
        elif self.guard is not None:
            handle = self.guard.client.handle
            with handle.condition:
                room = expandable(handle.state)
            if self.guard.client.boundary().action=='wait' or result.nbytes>room:
                self.release(force=True,required_bytes=result.nbytes)
            ticket = self.output_tickets.enter_context(self.guard.admit(
                result.nbytes,label='q_probability_written_pages',release=lambda:self.release(force=True,required_bytes=result.nbytes)))
            if ticket is None:
                raise InterruptedError('概率输出页面等待已取消')
        destination = target[:,native].reshape(target.shape[0],-1)
        destination[:,first:last] = result
        plane = math.prod(target.shape[2:])
        for channel in range(target.shape[0]):
            begin = ((channel*target.shape[1]+native.start)*plane+first)*4
            end = begin+(last-first)*4
            previous = self.dirty_ranges.get(channel,(begin,end))
            self.dirty_ranges[channel] = min(begin,previous[0]),max(end,previous[1])
        self.dirty_bytes += result.nbytes

    def __exit__(self, *error):
        try:
            return super().__exit__(*error)
        finally:
            self.output_tickets.close()

    def _array(self, key, shape, dtype, fortran):
        if self.storage == 'disk' and key.startswith('layer_'):
            amount = math.prod(shape)*np.dtype(dtype).itemsize
            self.ram_arrays = [ref for ref in self.ram_arrays if ref() is not None]
            used = sum(ref().nbytes for ref in self.ram_arrays)
            if used+amount > self.array_budget_bytes:
                raise MemoryError('冻结定位中间数组超过已申请的内存额度')
            value = np.zeros(shape,dtype=dtype,order='F' if fortran else 'C')
            self.ram_arrays.append(weakref.ref(value))
            self.peak_array_bytes = max(self.peak_array_bytes,used+amount)
            self.maps[key] = value
            return value
        return super()._array(key,shape,dtype,fortran)

    @contextmanager
    def boundary(self):
        if self.guard is not None:
            if self.guard.client.boundary().action=='wait':
                self.release(force=True,required_bytes=self.claim_bytes)
            if not self.claim_bytes:
                # 2026-11-30，模型未提供，先心代码助手1-2：已获准的滑窗累积区继续计算，新增分配仍独立申请。
                self.guard.client.wait_active()
                yield
                return
            with self.guard.admit(self.claim_bytes, label='q_local_block',release=lambda:self.release(force=True,required_bytes=self.claim_bytes)):
                yield
        else:
            yield

    def progress(self, phase, completed, total, **fields):
        from ...observability.events import event
        from time import perf_counter
        now = perf_counter()
        if now-self.last_log >= self.config['logging']['heartbeat_seconds'] or completed == total:
            event(self.config['run_dir'], 'q_local_input_blocks', phase=phase, completed=completed,
                  total=total, case_id=self.identity['case'], storage=self.storage,
                  seconds=now-self.started, flush_seconds=self.flush_seconds,
                  pressure_flushes=self.flush_count,dirty_output_bytes=self.dirty_bytes,
                  cpu_threads=torch.get_num_threads(), block_bytes=self.block_bytes, **fields)
            self.last_log = now

    def take(self, array, destination):
        key = next(key for key, value in self.maps.items() if value is array)
        if isinstance(array, np.memmap):
            from time import perf_counter
            began = perf_counter()
            array.flush()
            self.flush_seconds += perf_counter()-began
            array._mmap.close()
            os.replace(self.path/(key+'.npy'), destination)
            if key=='logits':
                self.output_tickets.close()
                self.dirty_ranges.clear()
                self.dirty_bytes = 0
        else:
            self.check_disk(array.nbytes)
            np.save(destination, array, allow_pickle=False)
        del self.maps[key]

    def computing(self, runtime, cpu_limit):
        if runtime is not None:
            runtime.executor.companion_threads = 0
            threads = runtime.executor.cpu.request(cpu_limit)
            while threads<1:
                self.guard.checkpoint()
                sleep(.25)
                threads = runtime.executor.cpu.request(cpu_limit)
            torch.set_num_threads(max(1,threads))
            free = self.guard.client.snapshot().headroom_bytes
            self.block_bytes = max(2**20,min(runtime.executor.bytes,free//2))
            self.claim_bytes = self.block_bytes


def frozen_plan(shape, patch, settings, available_bytes, window_batch=1):
    padded = tuple(max(n,p) for n,p in zip(shape,patch))
    voxels = math.prod(shape)
    coarse = math.prod(math.ceil(n/32)*8 for n in shape)
    layers = voxels+coarse*640+64*2**20
    probability = math.prod(padded)*44
    counts = math.prod(padded)*4
    pipeline = math.prod(patch)*28*4*window_batch+64*2**20
    plane_bytes = math.prod(padded[1:])*12*4
    minimum = plane_bytes*patch[0]
    compute_minimum = 16*2**20
    whole = max(probability+counts+pipeline,probability+layers)+compute_minimum
    if whole <= available_bytes:
        storage,arrays,slab = 'memory',max(probability+counts,probability+layers),0
        persistent,phase = probability,counts+pipeline
    else:
        storage,arrays = 'disk',layers
        compute = max(compute_minimum,min(4*settings['block_bytes'],available_bytes//4))
        # 连续累积区保留两个窗口深度，供写出与下一组重叠窗口交替使用；其余额度留给计算和同行。
        wanted = max(minimum,min(2*minimum,available_bytes-pipeline-compute))
        depth = min(padded[0],max(patch[0],wanted//plane_bytes))
        slab = depth*plane_bytes
        persistent,phase = 0,slab+pipeline
    fixed = persistent+phase
    block = max(2**20,min(settings['block_bytes'],max(compute_minimum,(available_bytes-fixed)//2)))
    return dict(storage=storage,array_bytes=arrays,slab_bytes=slab,block_bytes=block,
                fixed_bytes=fixed,pipeline_bytes=pipeline,minimum_compute_bytes=compute_minimum,
                persistent_bytes=persistent,probability_phase_bytes=phase,locator_bytes=layers,
                whole_peak_bytes=whole)


@contextmanager
def local_resources(bundle, entry, guard):
    settings = preparation_options(bundle.config.get('cpu_preparation',{}))
    batch = window_options(bundle.device,bundle.spec['patch'],11,
        bundle.config['execution'],settings['block_bytes'])['window_batch']
    with ExitStack() as stack:
        ticket = None
        if guard is None:
            plan = frozen_plan(entry['image'].shape[1:],bundle.spec['patch'],settings,0,batch)
        else:
            h = guard.client.handle
            with h.condition:
                state = dict(h.state)
                live = expandable(state,protect_waiters=True)
                plan = frozen_plan(entry['image'].shape[1:],bundle.spec['patch'],settings,live,batch)
                # 可放入项目75%预算的整例允许等待同行释放，保留当前主机保护。
                if plan['whole_peak_bytes']<=int(state['project_limit_bytes']*.75):
                    plan = frozen_plan(entry['image'].shape[1:],bundle.spec['patch'],settings,
                                       max(live,plan['whole_peak_bytes']),batch)
                if plan['fixed_bytes']+plan['minimum_compute_bytes']>state['project_limit_bytes']:
                    raise MemoryError('冻结输入的最小连续工作区超过项目内存上限')
                # 在同一共享锁内登记申请，容量不足时沿用公共管理器的扩展等待。
                ticket = stack.enter_context(guard.client.reserve(plan['fixed_bytes'],purpose='q_local_probability_workspace'))
                if ticket is None:
                    raise InterruptedError('局部输入工作区等待已取消')
        def finish_probability():
            if guard is not None:
                ticket.release_bytes(plan['probability_phase_bytes'])
        def start_locator():
            if guard is not None:
                ready = stack.enter_context(guard.admit(plan['locator_bytes'],label='q_local_locator_workspace'))
                if ready is None:
                    raise InterruptedError('冻结定位工作区等待已取消')
        runtime = stack.enter_context(preparation(bundle.config,guard,entry,stage='local'))
        previous = torch.get_num_threads()
        prefetch,asynchronous,cpu_limit = False,False,1
        if runtime is not None:
            cpu_limit = runtime.executor.settings['max_case_threads'] or runtime.executor.ceiling
            threads = runtime.executor.cpu.request(cpu_limit)
            while threads<1:
                guard.checkpoint()
                sleep(.25)
                threads = runtime.executor.cpu.request(cpu_limit)
            prefetch = threads>1
            asynchronous = plan['storage']=='disk' and threads>=2+int(prefetch)
            runtime.executor.companion_threads = 1+int(prefetch) if asynchronous else 0
            torch.set_num_threads(1 if plan['storage']=='disk' else max(1,threads-int(prefetch)))
        try:
            yield dict(plan,prefetch=prefetch,asynchronous=asynchronous,cpu_limit=cpu_limit,
                       window_batch=batch,finish_probability=finish_probability,start_locator=start_locator),runtime
        finally:
            torch.set_num_threads(previous)


def frozen_inputs(bundle, entry):
    if bundle.training_cache.settings.get('sparse_local', False):
        from .sparse_inputs import sparse_frozen_inputs
        return sparse_frozen_inputs(bundle, entry)
    if bundle.training_cache.settings['enabled'] and bundle.training_cache.settings['persistent_local']:
        from .prepared_cache import PreparedLocalCache
        cache = PreparedLocalCache(bundle.training_cache)
    else:
        cache = LocalCache(bundle.training_cache)
    guard = getattr(bundle, 'training_guard', None)
    identity = dict(purpose='q-local-inputs', cache=cache.identity, case=entry['case_id'], pid=os.getpid())
    config = dict(bundle.config, run_dir=str(Path(bundle.config['run_dir'])/'local'),
                  work_root=str(cache.path.parent))

    def build(destination, key):
        with local_resources(bundle, entry, guard) as (plan,runtime), LocalWorkspace(
                config, dict(identity, key=key), plan['block_bytes'], guard, directory=destination,
                storage=plan['storage'], array_budget_bytes=plan['array_bytes']) as workspace:
            if plan['storage']=='memory':
                workspace.claim_bytes = plan['block_bytes']
            options = dict(overlap=.5,blend='gaussian',window_batch=plan['window_batch'],adaptive=True)
            if plan['storage']=='disk':
                probability = slab_probabilities(entry['image'],bundle.base,bundle.spec['patch'],11,
                    options,bundle.device,workspace,runtime,plan['slab_bytes'],
                    prefetch=plan['prefetch'],asynchronous=plan['asynchronous'])
            else:
                probability = window_probabilities(entry['image'],bundle.base,bundle.spec['patch'],11,
                    options,bundle.device,workspace,prefetch=plan['prefetch'])
            shape = list(entry['image'].shape[1:])
            padded = list(workspace.maps['logits'].shape[1:])
            before = [(b-a)//2 for a, b in zip(shape, padded)]
            if 'counts' in workspace.maps:
                workspace.drop(workspace.maps['counts'])
            plan['finish_probability']()
            if bundle.device.type=='cuda':
                with torch.cuda.device(bundle.device):
                    torch.cuda.synchronize(bundle.device)
                    torch.cuda.empty_cache()
            plan['start_locator']()
            workspace.computing(runtime,plan['cpu_limit'])
            valid = validity(entry, workspace, False)
            logits, features = localizer_forward(bundle.locator, entry['image'], valid, bundle.device, workspace)
            workspace.drop(valid)
            heat = LayerInference(workspace, bundle.device).unary(logits, torch.sigmoid)
            workspace.drop(logits)
            candidates = bounded_candidates(heat, shape, workspace, (4, 4, 8), .2, .8)
            workspace.drop(heat)
            record = dict(shape=shape, before=before,
                          shapes=dict(probability=[11, *padded], features=list(features.shape)),
                          candidates=[asdict(value) for value in candidates])
            del probability
            workspace.take(workspace.maps['logits'], destination/'probability.npy')
            workspace.take(features, destination/'features.npy')
            workspace.progress('cache_commit',1,1)
            workspace.release(entry['image'])
            return record

    return cache.acquire(entry, build, guard)
