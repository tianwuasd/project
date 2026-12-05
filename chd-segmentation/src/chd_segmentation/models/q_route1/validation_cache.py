from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
import mmap
import os
from time import perf_counter

from filelock import FileLock
import numpy as np
import torch

from ...artifacts.store import digest,json_data,read_json,write_json
from ...observability.events import event
from ...preprocessing.arrays import CompressedArray,save_compressed
from .candidates import Candidate
from .local_cache import LocalCache,_readers
from .prepared_cache import ProbabilityTensor


# 2026-12-01，模型未提供，先心代码助手1-2：普通Q局部验证的冻结输入跨轮无损复用。
class ValidationCache:
    def __init__(self,bundle):
        self.bundle = bundle
        self.log_dir = Path(bundle.config['run_dir'])/'local'
        self.owner = dict(protocol='q-validation-prepared-b2nd-v1',
                          run_dir=str(Path(bundle.config['run_dir']).resolve()))
        root = Path(bundle.config.get('work_root') or bundle.config['run_dir'])/'q-training-cache'
        self.path = root/'local-validation-prepared'/digest(self.owner)[:24]
        self.settings = bundle.training_cache.settings

    def key(self,entry):
        geometry = {key:np.asarray(entry[key]).tolist() for key in
            ('processed_spacing','source_shape_xyz','roi_xyz','spacing_xyz','affine_xyz') if entry.get(key) is not None}
        properties = entry.get('properties',{})
        geometry['properties'] = {key:np.asarray(properties[key]).tolist() for key in
            ('bbox_used_for_cropping','shape_before_cropping','shape_after_cropping_and_before_resampling','spacing') if key in properties}
        geometry['source_plan'] = entry.get('source_plan')
        return digest(json_data(dict(protocol=self.owner['protocol'],frozen=self.bundle.training_cache.identity,
            case=entry['case_id'],shape=list(entry['image'].shape),geometry=geometry,
            inference=dict(overlap=.5,blend='gaussian',window_batch=1,validity='image',
                           quotas=[4,4,8],threshold=.2,dedup_iou=.8),
            max_candidates=self.bundle.config['max_candidates'])))

    def initialize(self):
        if self.path.is_symlink():
            raise ValueError('验证准备目录不能为链接')
        self.path.mkdir(parents=True,exist_ok=True)
        with FileLock(self.path/'cache.lock',timeout=5):
            path = self.path/'owner.json'
            if path.is_symlink():
                raise ValueError('验证准备归属不能为链接')
            if path.exists():
                if read_json(path)!=self.owner:
                    raise ValueError('验证准备目录归属不同')
            else:
                if any(p.name not in ('cache.lock','owner.json.pending') or not p.is_file() or p.is_symlink()
                       for p in self.path.iterdir()):
                    raise ValueError('验证准备目录缺少归属')
                write_json(path,self.owner)

    def remove_pending(self,path,key):
        if path.is_symlink() or path.resolve().parent!=self.path.resolve():
            raise ValueError('未完成验证准备归属不同')
        files = list(path.iterdir())
        if not (path/'owner.json').exists():
            if any(p.is_symlink() or not p.is_file() or p.name!='owner.json.pending' for p in files):
                raise ValueError('未登记验证准备存在未知文件')
        elif read_json(path/'owner.json')!=dict(self.owner,key=key):
            raise ValueError('未完成验证准备归属不同')
        allowed = {'owner.json','entry.json','entry.json.pending','probability.b2nd','features.b2nd'}
        if any(p.is_symlink() or not p.is_file() or p.name not in allowed for p in files):
            raise ValueError('未完成验证准备存在未知文件')
        for file in files:
            file.unlink()
        path.rmdir()

    @contextmanager
    def acquire(self,entry,workspace,produce,*,only_existing=False,guard=None):
        key,began = self.key(entry),perf_counter()
        target,pending = self.path/(key+'.case'),self.path/(key+'.pending')
        if only_existing and not target.exists():
            yield None
            return
        self.initialize()
        receipt = None
        with FileLock(self.path/(key+'.lock'),timeout=5):
            if any(p.is_symlink() or p.resolve().parent!=self.path.resolve() for p in (target,pending)):
                raise ValueError('验证准备条目路径不同')
            if not target.exists():
                if only_existing:
                    raise FileNotFoundError('既有验证准备在读取前消失')
                if pending.exists():
                    self.remove_pending(pending,key)
                pending.mkdir()
                write_json(pending/'owner.json',dict(self.owner,key=key))
                probability,features,candidates = produce()
                shapes = dict(probability=list(probability.shape),features=list(features.shape))
                for name,array in (('probability',probability),('features',features)):
                    workspace.check_disk(array.nbytes)
                    if isinstance(array,np.memmap):
                        array.flush()
                    touched = 0
                    def boundary():
                        nonlocal touched
                        with workspace.boundary():
                            pass
                        touched += self.settings['compression_chunk_bytes']
                        if touched>=256*2**20 and isinstance(array,np.memmap) and hasattr(array._mmap,'madvise'):
                            array._mmap.madvise(mmap.MADV_DONTNEED)
                            touched = 0
                    save_compressed(pending/(name+'.b2nd'),array,self.settings,boundary=boundary)
                write_json(pending/'entry.json',dict(key=key,format=self.owner['protocol'],shapes=shapes,
                    candidates=[asdict(value) for value in candidates]))
                del probability
                workspace.drop(features)
                for name in ('logits','counts'):
                    if name in workspace.maps:
                        workspace.drop(workspace.maps[name])
                os.replace(pending,target)
                event(self.log_dir,'q_validation_prepared_saved',case_id=entry['case_id'],key=key,
                      bytes=sum(p.stat().st_size for p in target.iterdir()),seconds=perf_counter()-began)
            else:
                event(self.log_dir,'q_validation_prepared_hit',case_id=entry['case_id'],key=key,
                      seconds=perf_counter()-began)
            record = read_json(target/'entry.json')
            if (record['key']!=key or record['format']!=self.owner['protocol'] or
                    read_json(target/'owner.json')!=dict(self.owner,key=key) or
                    record['shapes']['probability']!=[11,*entry['image'].shape[1:]] or
                    any((target/name).is_symlink() for name in ('owner.json','entry.json','probability.b2nd','features.b2nd'))):
                raise ValueError('验证准备记录身份不同')
            _readers(target)
            receipt = LocalCache(self.bundle.training_cache)._reader(target)
        from contextlib import ExitStack
        value,arrays = {},{}
        tickets = ExitStack()
        try:
            arrays = {name:CompressedArray(target/(name+'.b2nd')) for name in ('probability','features')}
            if any(array.dtype!=np.float32 or list(array.shape)!=record['shapes'][name]
                   for name,array in arrays.items()):
                raise ValueError('验证准备数组尺寸或类型不同')
            amount = arrays['features'].nbytes+sum(a.decode_workspace_bytes for a in arrays.values())
            if guard is not None:
                ready = tickets.enter_context(guard.admit(amount,label='q_validation_prepared_read',wait=False))
                if ready is None:
                    raise MemoryError('既有验证准备读取额度不足')
            value = dict(probability=arrays['probability'],reserved_bytes=amount if guard is not None else 0,
                base=ProbabilityTensor(arrays['probability'],arrays['probability'].shape[1:],(0,0,0)),
                features=torch.from_numpy(np.asarray(arrays['features']))[None],
                candidates=[Candidate(tuple(c['start']),c['source'],c['task'],c['score']) for c in record['candidates']])
            yield value
        finally:
            value.clear()
            arrays.clear()
            tickets.close()
            with FileLock(self.path/(key+'.lock'),timeout=5):
                receipt.unlink()


class FusedProbability:
    def __init__(self,probability,total,weights):
        self.probability,self.total,self.weights = probability,total,weights
        self.shape = probability.shape

    def __getitem__(self,index):
        w = np.array(self.weights[index[1:]],copy=True)
        p = np.array(self.probability[index],copy=True)
        sums = np.array(self.total[index],copy=True)
        result = (np.maximum(0,1-w)*p+sums)/np.maximum(1,w)
        return np.where(w[None]==0,p,result)
