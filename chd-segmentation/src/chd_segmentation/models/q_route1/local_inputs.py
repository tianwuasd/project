from dataclasses import asdict
from contextlib import contextmanager, ExitStack
from pathlib import Path
from time import sleep
import os
import math
import weakref

import numpy as np
import torch

from ...acceleration.accounting import available
from ...prediction.blocks import window_probabilities
from ...prediction.slabs import slab_probabilities
from ...prediction.frozen_windows import select_window_batch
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
        self.buffered_bytes = 0
        self.flush_seconds = 0.
        self.claim_bytes = 0
        self.ram_arrays = []
        self.peak_array_bytes = 0

    def release(self, *extra, force=False):
        return None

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
            with self.guard.admit(self.claim_bytes, label='q_local_block'):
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
                  cpu_threads=torch.get_num_threads(), block_bytes=self.block_bytes, **fields)
            self.last_log = now

    def take(self, array, destination):
        key = next(key for key, value in self.maps.items() if value is array)
        if isinstance(array, np.memmap):
            array.flush()
            array._mmap.close()
            os.replace(self.path/(key+'.npy'), destination)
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
    aligned = math.prod(max(p,math.ceil(n/32)*32) for n,p in zip(shape,patch))
    coarse = math.prod(math.ceil(n/32)*8 for n in shape)
    whole = aligned*80+64*2**20
    layers = voxels+coarse*640+64*2**20
    pipeline = math.prod(patch)*28*4*window_batch+64*2**20
    plane_bytes = math.prod(padded[1:])*12*4
    minimum = plane_bytes*patch[0]
    compute_minimum = 16*2**20
    if whole+pipeline+compute_minimum <= available_bytes:
        storage,arrays,slab = 'memory',whole,0
        fixed = whole+pipeline
    else:
        storage,arrays = 'disk',layers
        wanted = max(minimum,min(settings['max_block_bytes'],
            max(0,available_bytes-layers-pipeline-compute_minimum)))
        depth = min(padded[0],max(patch[0],wanted//plane_bytes))
        slab = depth*plane_bytes
        fixed = max(layers,slab+pipeline)
    block = max(2**20,min(settings['block_bytes'],max(compute_minimum,(available_bytes-fixed)//2)))
    return dict(storage=storage,array_bytes=arrays,slab_bytes=slab,block_bytes=block,
                fixed_bytes=fixed,pipeline_bytes=pipeline,minimum_compute_bytes=compute_minimum)


@contextmanager
def local_resources(bundle, entry, guard):
    settings = preparation_options(bundle.config.get('cpu_preparation',{}))
    batch = select_window_batch(bundle.device,bundle.spec['patch'],11,
        bundle.config['execution'].get('vram_reserve_bytes',2**30))
    with ExitStack() as stack:
        if guard is None:
            plan = frozen_plan(entry['image'].shape[1:],bundle.spec['patch'],settings,0,batch)
        else:
            h = guard.client.handle
            with h.condition:
                state = dict(h.state)
                free = available(state,protect_pool=True)
                extra = min(state['project_limit_bytes']-state['limited_project_bytes'],
                            state['system_headroom_bytes']-state['pending_bytes'])
                waiting = sum(row['bytes'] for row in state.get('waiting',{}).values() if row['kind']=='ordinary')
                plan = frozen_plan(entry['image'].shape[1:],bundle.spec['patch'],settings,max(0,free+extra-waiting),batch)
                if plan['fixed_bytes']+plan['minimum_compute_bytes']>state['project_limit_bytes']:
                    raise MemoryError('冻结输入的最小连续工作区超过项目内存上限')
                # 在同一共享锁内登记申请，容量不足时沿用公共管理器的扩展等待。
                ticket = stack.enter_context(guard.admit(plan['fixed_bytes'],label='q_local_frozen_workspace'))
                if ticket is None:
                    raise InterruptedError('局部输入工作区等待已取消')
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
            yield dict(plan,prefetch=prefetch,asynchronous=asynchronous,cpu_limit=cpu_limit,window_batch=batch),runtime
        finally:
            torch.set_num_threads(previous)


def frozen_inputs(bundle, entry):
    cache = LocalCache(bundle.training_cache)
    guard = getattr(bundle, 'training_guard', None)
    identity = dict(purpose='q-local-inputs', cache=cache.identity, case=entry['case_id'], pid=os.getpid())
    config = dict(bundle.config, run_dir=str(Path(bundle.config['run_dir'])/'local'),
                  work_root=str(cache.path.parent))

    def build(destination, key):
        with local_resources(bundle, entry, guard) as (plan,runtime), LocalWorkspace(
                config, dict(identity, key=key), plan['block_bytes'], guard, directory=destination,
                storage=plan['storage'], array_budget_bytes=plan['array_bytes']) as workspace:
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
            workspace.release(entry['image'])
            return record

    return cache.acquire(entry, build, guard)
