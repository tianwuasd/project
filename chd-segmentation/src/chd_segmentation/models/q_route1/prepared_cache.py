from contextlib import ExitStack
import mmap
import os
import shutil
from time import perf_counter

import numpy as np
import torch

from ...artifacts.store import digest,read_json,write_json
from ...observability.events import event
from ...preprocessing.arrays import CompressedArray,save_compressed,compression_threads
from .candidates import Candidate
from .local_cache import LocalCache,BuildLock,disk_plan,_remove


# 2026-11-30，模型未提供，先心代码助手1-2：冻结输入按任务无损压缩保存，保持原始数值和坐标。
class ProbabilityTensor:
    def __init__(self,array,shape,before):
        self.array,self.before = array,tuple(before)
        self.shape,self.device = (1,11,*shape),torch.device('cpu')

    def __getitem__(self,index):
        if len(index)!=5 or index[0]!=slice(None) or index[1]!=slice(None):
            raise IndexError('冻结概率区域读取需要单例全部通道和三个空间索引')
        coordinates = []
        for value,offset,size in zip(index[2:],self.before,self.shape[2:]):
            if isinstance(value,torch.Tensor):
                value = value.cpu().numpy()
            if isinstance(value,slice):
                start,stop,step = value.indices(size)
                value = slice(start+offset,stop+offset,step)
            else:
                value = np.asarray(value)
                if value.dtype.kind not in 'iu' or np.any(value<0) or np.any(value>=size):
                    raise IndexError('冻结概率空间索引越界')
                value = value+offset
            coordinates.append(value)
        return torch.from_numpy(np.asarray(self.array[(slice(None),*coordinates)]))[None]


class PreparedInputs:
    def __init__(self,store,path,guard=None):
        self.tickets = ExitStack()
        self.receipt = None
        self.probability,self.features = None,None
        record = read_json(path/'entry.json')
        if record.get('format')!='q-local-prepared-b2nd-v1' or record['key']!=path.stem:
            raise ValueError('Q持久准备记录身份无效')
        arrays = {name:CompressedArray(path/(name+'.b2nd')) for name in ('probability','features')}
        for name,array in arrays.items():
            if array.dtype!=np.float32 or list(array.shape)!=record['shapes'][name]:
                raise ValueError('Q持久准备数组与尺寸记录不一致')
        amount = arrays['features'].nbytes+512*2**20+sum(a.decode_workspace_bytes for a in arrays.values())
        try:
            self.receipt = store._reader(path)
            if guard is not None:
                ticket = self.tickets.enter_context(guard.admit(amount,label='q_local_prepared_read'))
                if ticket is None:
                    raise InterruptedError('Q持久准备读取已取消')
            self.candidates = [Candidate(tuple(c['start']),c['source'],c['task'],c['score']) for c in record['candidates']]
            self.probability = ProbabilityTensor(arrays['probability'],record['shape'],record['before'])
            self.features = torch.from_numpy(np.asarray(arrays['features']))[None]
        finally:
            if self.features is None:
                self.close()

    def release(self):
        pass

    def close(self):
        self.probability,self.features = None,None
        self.tickets.close()
        if self.receipt is not None:
            self.receipt.unlink()
            self.receipt = None


class PreparedLocalCache(LocalCache):
    def __init__(self,cache):
        super().__init__(cache)
        self.legacy = LocalCache(cache)
        self.settings = cache.settings
        owner = dict(protocol='q-local-prepared-b2nd-v1',run_dir=str(cache.log_dir.parent.resolve()))
        self.owner = owner
        self.path = cache.path.parent/'local-prepared'/digest(owner)[:24]
        if self.path.resolve().parent!=cache.path.parent.resolve()/'local-prepared':
            raise ValueError('Q持久准备父目录不能重定向到其他位置')

    def remove_pending(self,path,key):
        if path.resolve().parent!=self.path.resolve() or path.name!=key+'.pending':
            raise ValueError('Q未提交准备目录归属不同')
        if (path/'owner.json').exists():
            _remove(path,key)
            return
        files = list(path.iterdir())
        if any(p.is_symlink() or not p.is_file() or p.name!='owner.json.pending' for p in files):
            raise ValueError('Q未登记准备目录包含未知文件')
        for path in files:
            path.unlink()
        (self.path/(key+'.pending')).rmdir()

    def open_existing(self,entry,guard=None):
        if not self.path.exists():
            return None
        if self.path.is_symlink() or read_json(self.path/'owner.json') != self.owner:
            raise ValueError('既有局部准备目录归属不同')
        key = self.key(entry)
        with self.lock():
            target = self.path/(key+'.case')
            if target.is_symlink():
                raise ValueError('既有局部准备条目不能为链接')
            return PreparedInputs(self,target,guard) if target.exists() else None

    def acquire(self,entry,build,guard=None):
        key = self.key(entry)
        if self.path.is_symlink():
            raise ValueError('Q持久准备目录不能为链接')
        self.path.mkdir(parents=True,exist_ok=True)
        with self.lock():
            owner_path = self.path/'owner.json'
            if owner_path.is_symlink():
                raise ValueError('Q持久准备归属记录不能为链接')
            if owner_path.exists():
                if read_json(owner_path)!=self.owner:
                    raise ValueError('Q持久准备目录归属不同')
            else:
                if any(p.is_symlink() or not p.is_file() or p.name not in ('cache.lock','owner.json.pending')
                       for p in self.path.iterdir()):
                    raise ValueError('Q持久准备目录缺少归属')
                orphan = self.path/'owner.json.pending'
                if orphan.exists():
                    orphan.unlink()
                write_json(owner_path,self.owner)
        lock = BuildLock(self.path/(key+'.lock'),timeout=-1 if guard is not None else self.timeout)
        lock.guard = guard
        began = perf_counter()
        with lock.acquire(poll_interval=1):
            target,pending = self.path/(key+'.case'),self.path/(key+'.pending')
            if (target.is_symlink() or pending.is_symlink() or
                    target.resolve().parent!=self.path.resolve() or pending.resolve().parent!=self.path.resolve()):
                raise ValueError('Q持久准备条目不能为链接')
            if target.exists():
                result = PreparedInputs(self,target,guard)
                delivered = False
                try:
                    event(self.log_dir,'q_local_prepared_hit',case_id=entry['case_id'],format='b2nd',seconds=perf_counter()-began)
                    delivered = True
                    return result
                finally:
                    if not delivered:
                        result.close()
            if pending.exists():
                self.remove_pending(pending,key)
            # 同时保留已生成的NPY与压缩输出，按未压缩大小预估新增磁盘需求。
            plan = disk_plan(entry['image'].shape[1:],self.identity['patch'])
            required = plan['peak_bytes']+2*plan['retained_bytes']+2**30
            if shutil.disk_usage(self.path).free<required:
                raise OSError('Q持久准备磁盘余量不足，保留已有结果')
            legacy = None
            committed = False
            pending.mkdir()
            try:
                write_json(pending/'owner.json',dict(protocol=self.owner['protocol'],key=key))
                if self.legacy.path.exists():
                    with self.legacy.lock():
                        self.legacy.limit = 2**63-1
                        legacy = self.legacy._existing(key)
                record = read_json(legacy[0]/'entry.json') if legacy else build(pending,key)
                source = legacy[0] if legacy else pending
                for name in ('probability','features'):
                    array = np.load(source/(name+'.npy'),mmap_mode='r',allow_pickle=False)
                    try:
                        if array.dtype!=np.float32 or list(array.shape)!=record['shapes'][name]:
                            raise ValueError('Q旧准备数组与记录不同')
                        touched = 0
                        def boundary():
                            nonlocal touched
                            touched += self.settings['compression_chunk_bytes']
                            if touched>=256*2**20:
                                if hasattr(array._mmap,'madvise'):
                                    array._mmap.madvise(mmap.MADV_DONTNEED)
                                touched = 0
                            if guard is not None:
                                guard.checkpoint()
                        with ExitStack() as reservations:
                            if guard is not None:
                                room = reservations.enter_context(guard.admit(
                                    256*2**20+max(4,2*compression_threads())*self.settings['compression_chunk_bytes'],
                                    label='q_local_prepared_compress'))
                                if room is None:
                                    raise InterruptedError('Q压缩准备已取消')
                            save_compressed(pending/(name+'.b2nd'),array,self.settings,boundary=boundary)
                    finally:
                        array._mmap.close()
                    if not legacy:
                        (pending/(name+'.npy')).unlink()
                record = dict(record,key=key,format=self.owner['protocol'])
                record['bytes'] = sum(p.stat().st_size for p in pending.iterdir())+65536
                write_json(pending/'entry.json',record)
                os.replace(pending,target)
                committed = True
                event(self.log_dir,'q_local_prepared_saved',case_id=entry['case_id'],format='b2nd',
                      retained=True,migrated=legacy is not None,bytes=record['bytes'],seconds=perf_counter()-began)
            finally:
                if legacy is not None:
                    with self.legacy.lock():
                        legacy[1].unlink()
                if not committed and pending.exists():
                    self.remove_pending(pending,key)
            return PreparedInputs(self,target,guard)
