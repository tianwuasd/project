# 2026-12-03｜模型未提供｜代码助手1-2｜普通Q候选概率独立持久协议与读取入口。
from contextlib import ExitStack
import os
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import torch

from ...artifacts.store import digest, file_digest, json_data, read_json, write_json
from ...observability.events import event
from ...preprocessing.arrays import CompressedArray
from .candidates import Candidate
from .geometry import crop_start
from .local_cache import BuildLock, _remove
from .prepared_cache import PreparedLocalCache


PROTOCOL = 'q-local-candidate-b2nd-v1'
PROBABILITY_LIMIT = 22*2**30//10


class CandidateProbability:
    def __init__(self, array, shape, candidates):
        self.array = array
        self.shape, self.device = (1, 11, *shape), torch.device('cpu')
        self.indices = {}
        for index, value in enumerate(candidates):
            self.indices.setdefault(crop_start(value,128), index)

    def read_candidate(self, start, size=128):
        if size != 128 or tuple(start) not in self.indices:
            raise IndexError('概率读取范围未在稀疏候选中登记')
        value = np.asarray(self.array[self.indices[tuple(start)], :, :, :, :])
        if value.shape != (11, 128, 128, 128) or not np.isfinite(value).all():
            raise ValueError('候选概率块尺寸或数值无效')
        return torch.from_numpy(value)[None]

    def __getitem__(self, index):
        raise IndexError('稀疏概率仅支持显式read_candidate区域读取')


class SparseInputs:
    def __init__(self, store, path, guard=None):
        self.tickets, self.receipt = ExitStack(), None
        self.probability, self.features = None, None
        record = read_json(path/'entry.json')
        candidates = [Candidate(tuple(c['start']), c['source'], c['task'], c['score']) for c in record['candidates']]
        if (record['format'] != PROTOCOL or record['key'] != path.stem or
                read_json(path/'owner.json') != dict(protocol=PROTOCOL, key=record['key']) or
                record['read_starts'] != [list(crop_start(c,128)) for c in candidates] or
                record['candidate_identity'] != digest(dict(candidates=record['candidates'],starts=record['read_starts'])) or
                not 0 <= len(candidates) <= 24 or
                record['shapes']['probability'] != [len(candidates), 11, 128, 128, 128] or
                any((path/name).is_symlink() for name in ('entry.json','owner.json','probability.b2nd','features.b2nd'))):
            raise ValueError('稀疏准备记录与候选身份不同')
        names = ('probability','features') if candidates else ('features',)
        arrays = {name: CompressedArray(path/(name+'.b2nd')) for name in names}
        if any(array.dtype != np.float32 or list(array.shape) != record['shapes'][name]
               for name, array in arrays.items()):
            raise ValueError('稀疏准备数组与登记尺寸不同')
        try:
            amount = (arrays['features'].nbytes+(128**3*192 if candidates else 0)
                      +sum(a.decode_workspace_bytes for a in arrays.values()))
            self.reserved_bytes = amount if guard is not None else 0
            if guard is not None:
                ready = self.tickets.enter_context(guard.admit(amount, label='q_sparse_prepared_read', wait=False))
                if ready is None:
                    raise MemoryError('当前额度不足以读取一个稀疏候选')
            self.receipt = store._reader(path)
            self.candidates = candidates
            self.probability = CandidateProbability(arrays.get('probability'), record['shape'], candidates)
            self.features = torch.from_numpy(np.asarray(arrays['features']))[None]
        finally:
            if self.features is None:
                self.close()

    def release(self):
        pass

    def close(self):
        self.probability, self.features = None, None
        self.tickets.close()
        if self.receipt is not None:
            self.receipt.unlink()
            self.receipt = None


class SparseLocalCache(PreparedLocalCache):
    def __init__(self, bundle):
        super().__init__(bundle.training_cache)
        self.bundle = bundle
        self.owner = dict(protocol=PROTOCOL, run_dir=str(Path(bundle.config['run_dir']).resolve()))
        self.path = bundle.training_cache.path.parent/'local-sparse-prepared'/digest(self.owner)[:24]
        source = Path(__file__).parents[2]
        implementation = {name:file_digest(source/name) for name in ('prediction/blocks.py',
            'prediction/frozen_windows.py','prediction/sparse.py','models/q_route1/geometry.py',
            'models/q_route1/localizer.py','models/q_route1/network.py','models/q_route1/validation_network.py',
            'models/q_route1/validation_candidates.py','models/q_route1/sparse_inputs.py')}
        self.identity = dict(frozen=bundle.training_cache.identity, protocol=PROTOCOL,
            implementation=implementation,
            inference=dict(patch=list(bundle.spec['patch']), overlap=.5, blend='gaussian',
                window_grid='dense-patch-slices-original-v1', accumulation='weighted-logits-counts-softmax-fp32-v1',
                quotas=[4,4,8], threshold=.2, dedup_iou=.8, validity='image', local_size=128,
                precision=bundle.config['precision'], device_type=bundle.device.type))

    def key(self, entry):
        geometry = {name: entry.get(name) for name in ('processed_spacing','source_shape_xyz','roi_xyz',
            'spacing_xyz','affine_xyz','source_plan','properties')}
        return digest(json_data(dict(identity=self.identity, case=entry['case_id'],
            shape=list(entry['image'].shape), geometry=geometry, data_identity=entry.get('data_identity'),
            unknown_classes=entry['unknown_classes'])))

    def acquire(self, entry, build, guard=None):
        if self.path.is_symlink() or self.path.parent.is_symlink():
            raise ValueError('稀疏准备根不能为链接')
        self.path.mkdir(parents=True, exist_ok=True)
        with self.lock():
            owner_path = self.path/'owner.json'
            if owner_path.exists():
                if owner_path.is_symlink() or read_json(owner_path) != self.owner:
                    raise ValueError('稀疏准备根归属不同')
            else:
                if any(p.is_symlink() or not p.is_file() or p.name not in ('cache.lock','owner.json.pending')
                       for p in self.path.iterdir()):
                    raise ValueError('稀疏准备根缺少归属')
                write_json(owner_path, self.owner)
        key = self.key(entry)
        lock = BuildLock(self.path/(key+'.lock'), timeout=self.timeout)
        lock.guard = guard
        began = perf_counter()
        with lock.acquire(poll_interval=1):
            target, pending = self.path/(key+'.case'), self.path/(key+'.pending')
            if any(p.is_symlink() or p.resolve().parent != self.path.resolve() for p in (target, pending)):
                raise ValueError('稀疏准备条目路径不同')
            if target.exists():
                result = SparseInputs(self, target, guard)
                delivered = False
                try:
                    event(self.log_dir, 'q_sparse_prepared_hit', case_id=entry['case_id'], key=key,
                          seconds=perf_counter()-began)
                    delivered = True
                    return result
                finally:
                    if not delivered:
                        result.close()
            if pending.exists():
                self.remove_pending(pending, key)
            coarse = np.prod([(int(n)+31)//32*2 for n in entry['image'].shape[1:]], dtype=object)
            if shutil.disk_usage(self.path).free < PROBABILITY_LIMIT+int(coarse)*256+2**30:
                raise OSError('稀疏准备磁盘余量不足')
            pending.mkdir()
            committed = False
            try:
                write_json(pending/'owner.json', dict(protocol=PROTOCOL, key=key))
                record = build(pending, key)
                names = ('probability','features') if record['candidates'] else ('features',)
                for name in names:
                    array = CompressedArray(pending/(name+'.b2nd'))
                    try:
                        if array.dtype != np.float32 or list(array.shape) != record['shapes'][name]:
                            raise ValueError('稀疏准备写出头信息与登记不同')
                    finally:
                        del array
                record = dict(record, key=key, format=PROTOCOL,
                    candidate_identity=digest(dict(candidates=record['candidates'], starts=record['read_starts'])))
                write_json(pending/'entry.json', record)
                names = ('entry.json','owner.json')+ (('probability.b2nd',) if record['candidates'] else ())
                probability_bytes = sum((pending/name).stat().st_size for name in names)
                if probability_bytes > PROBABILITY_LIMIT:
                    raise ValueError('稀疏概率及索引超过2.2GiB')
                os.replace(pending, target)
                committed = True
                event(self.log_dir, 'q_sparse_prepared_saved', case_id=entry['case_id'], key=key,
                    candidates=len(record['candidates']), probability_bytes=probability_bytes,
                    seconds=perf_counter()-began)
            finally:
                if not committed and pending.exists():
                    _remove(pending, key)
            return SparseInputs(self, target, guard)
