from contextlib import contextmanager, nullcontext
from dataclasses import asdict
import math
from pathlib import Path

import blosc2
import numpy as np
import torch

from ...acceleration.accounting import available
from ...prediction.frozen_windows import window_options, window_buffer_bytes
from ...prediction.sparse import candidate_probabilities
from ...preprocessing.arrays import save_compressed, compression_chunks
from .preparation import preparation, preparation_options
from .geometry import crop_start
from .prepared_cache import PreparedLocalCache
from .local_cache import LocalCache, FrozenInputs
from .sparse_cache import SparseLocalCache
from .validation import validity
from .validation_candidates import bounded_candidates
from .validation_network import LayerInference, localizer_forward
from .validation_store import ValidationWorkspace


def compression_workspace_bytes(shape, settings):
    chunks = compression_chunks(shape,np.float32,settings['compression_chunk_bytes'])
    return 8*math.prod(chunks)*4+64*2**20


def sparse_capacity(guard):
    if guard is None:
        return 4*2**30
    guard.checkpoint()
    handle = guard.client.handle
    with handle.condition:
        if handle.state['paused'] or handle.state.get('replanning', False):
            raise MemoryError('稀疏准备当前触及资源保护，保留已有缓存')
        return available(handle.state, protect_pool=True)


@contextmanager
def sparse_workspace(bundle, entry, destination, key, guard, amount, arrays, block):
    config = dict(bundle.config, run_dir=str(Path(bundle.config['run_dir'])/'local'),
                  work_root=str(destination))
    claim = guard.client.reserve(amount, purpose='q_sparse_workspace', wait=False) if guard else nullcontext(True)
    with claim as ticket:
        if ticket is None:
            raise MemoryError('当前内存不足以执行稀疏准备最小工作区')
        workspace = ValidationWorkspace(config, dict(case_id=entry['case_id'], key=key), block, guard,
                storage='memory', array_budget_bytes=arrays, reserved_bytes=amount)
        workspace.path = destination/'work'
        with workspace:
            yield workspace


def build_sparse_inputs(bundle, entry, destination, key, guard):
    # 2026-12-03｜模型未提供｜代码助手1-2｜冻结定位与候选先行，概率按可用RAM分组写出。
    shape = tuple(map(int, entry['image'].shape[1:]))
    settings = preparation_options(bundle.config.get('cpu_preparation', {}))
    configured = settings['max_block_bytes'] or settings['block_bytes']
    if configured > 4*2**30 or settings['block_bytes'] > 4*2**30:
        raise ValueError('稀疏准备独立块上限为4GiB')
    minimum_block = window_buffer_bytes(bundle.spec['patch'], 11)
    if settings['block_bytes'] < minimum_block:
        raise MemoryError('稀疏准备块不足以容纳原基座单窗口')
    previous_threads = torch.get_num_threads()
    try:
        with preparation(bundle.config, guard, entry, stage='local') as runtime:
            if runtime is not None:
                requested = runtime.executor.settings['max_case_threads'] or runtime.executor.ceiling
                threads = runtime.executor.cpu.request(requested)
                if threads < 1:
                    raise MemoryError('稀疏准备当前没有可用CPU份额')
                torch.set_num_threads(threads)
            quota = sparse_capacity(guard)
            block = max(minimum_block, min(settings['block_bytes'], quota//8))
            layers = math.prod(shape)+math.prod(math.ceil(n/32)*8 for n in shape)*640+64*2**20
            compression = bundle.training_cache.settings
            feature_compression = compression_workspace_bytes((64,*(math.ceil(n/32)*2 for n in shape)),compression)
            amount = layers+2*block+feature_compression
            if amount > quota:
                raise MemoryError('当前内存不足以执行原冻结定位器')
            with sparse_workspace(bundle, entry, destination, key, guard, amount, layers, block) as workspace:
                valid = validity(entry, workspace, False)
                logits, features = localizer_forward(bundle.locator, entry['image'], valid, bundle.device, workspace)
                workspace.drop(valid)
                del valid
                heat = LayerInference(workspace, bundle.device).unary(logits, torch.sigmoid)
                workspace.drop(logits)
                del logits
                candidates = bounded_candidates(heat, shape, workspace, (4,4,8), .2, .8)
                workspace.drop(heat)
                del heat
                feature_shape = list(features.shape)
                save_compressed(destination/'features.b2nd', features, bundle.training_cache.settings,
                    boundary=guard.checkpoint if guard is not None else None)
                workspace.drop(features)
                del features
            starts = [list(crop_start(candidate,128)) for candidate in candidates]
            if not candidates:
                return dict(shape=list(shape), shapes=dict(probability=[0,11,128,128,128], features=feature_shape),
                            candidates=[], read_starts=[], inference=dict(evaluated_windows=0))
            if bundle.device.type == 'cuda':
                with torch.cuda.device(bundle.device):
                    torch.cuda.synchronize(bundle.device)
                    torch.cuda.empty_cache()
            quota = sparse_capacity(guard)
            block = max(minimum_block, min(settings['block_bytes'], quota//8))
            options = window_options(bundle.device, bundle.spec['patch'], 11, bundle.config['execution'], block)
            one_window = math.prod(bundle.spec['patch'])*28*4
            candidate_bytes = 128**3*12*4
            probability_compression = compression_workspace_bytes((1,11,128,128,128),compression)
            possible_batch = (quota-candidate_bytes-2*block-64*2**20-probability_compression)//one_window
            if possible_batch < 1:
                raise MemoryError('当前内存不足以执行一个稀疏概率候选')
            options['window_batch'] = min(options['window_batch'], possible_batch)
            pipeline = one_window*options['window_batch']+64*2**20+probability_compression
            group = min(len(candidates), 24, (quota-pipeline-2*block)//candidate_bytes)
            if group < 1:
                raise MemoryError('当前内存不足以执行一个稀疏概率候选')
            arrays = group*candidate_bytes
            amount = arrays+pipeline+2*block
            probability_shape = (len(candidates), 11, 128, 128, 128)
            with sparse_workspace(bundle, entry, destination, key, guard, amount, arrays, block) as workspace:
                output = blosc2.empty(probability_shape, dtype=np.float32,
                    urlpath=str(destination/'probability.b2nd'), mode='w',
                    chunks=compression_chunks((1,11,128,128,128),np.float32,compression['compression_chunk_bytes']),
                    cparams={'codec': blosc2.Codec.ZSTD, 'clevel': compression['compression_level'], 'nthreads': 1},
                    dparams={'nthreads': 1})
                def consume(index, section, values):
                    output[(index, slice(None), *section)] = values
                try:
                    metrics = candidate_probabilities(entry['image'], bundle.base, bundle.spec['patch'],
                        starts, options, bundle.device, workspace, consume,
                        group_size=group)
                finally:
                    del output
            metrics.update(reserved_workspace_bytes=amount, accumulator_bytes=arrays, block_bytes=block,
                           compression_workspace_bytes=probability_compression)
            return dict(shape=list(shape), shapes=dict(probability=list(probability_shape), features=feature_shape),
                candidates=[asdict(candidate) for candidate in candidates], read_starts=starts, inference=metrics)
    finally:
        torch.set_num_threads(previous_threads)


def sparse_frozen_inputs(bundle, entry):
    if (bundle.config['model'] != 'q_route1' or 'q3' in bundle.config or
            bundle.config.get('localizer', {}).get('mode') == 'landmark_l1' or
            bundle.config['local_size'] != 128 or bundle.config['precision'] != 'fp32'):
        raise ValueError('候选稀疏准备仅适用于普通Q的128立方FP32局部阶段')
    guard = getattr(bundle, 'training_guard', None)
    if guard is None and not bundle.config['technical']:
        raise RuntimeError('正式稀疏准备需要实际资源会话')
    legacy = PreparedLocalCache(bundle.training_cache)
    existing = legacy.open_existing(entry,guard)
    if existing is not None:
        return existing
    legacy = LocalCache(bundle.training_cache)
    if legacy.path.is_symlink():
        raise ValueError('既有局部块缓存不能为链接')
    if legacy.path.exists():
        with legacy.lock():
            legacy.limit = 2**63-1
            existing = legacy._existing(legacy.key(entry))
            if existing is not None:
                path, receipt, temporary = existing
                return FrozenInputs(legacy,path,receipt,False,guard=guard)
    cache = SparseLocalCache(bundle)
    return cache.acquire(entry, lambda destination, key: build_sparse_inputs(bundle, entry, destination, key, guard), guard)
