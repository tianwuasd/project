# 2026-11-30｜GPT-6｜代码助手2｜任务归属的B2ND缓存、区域读取和成功清理。
from contextlib import contextmanager
from collections import OrderedDict
import math
import os
from pathlib import Path
import re
import shutil
from time import perf_counter

from filelock import FileLock
import numpy as np
import torch

from ...artifacts.store import digest,read_json,write_json,json_data
from ...observability.events import event
from ...preprocessing.arrays import CompressedArray,save_compressed,compression_threads
from .retention import RetainedPayload,payload_bytes


def cache_options(values):
    defaults = dict(enabled=True,root=None,compression_chunk_bytes=4*2**20,compression_level=3,
                    lock_timeout_seconds=3600,cleanup_after_training=True,resident_bytes=256*2**20)
    if not isinstance(values,dict) or set(values)-defaults.keys():
        raise ValueError('Q3压缩准备配置字段无效')
    result = {**defaults,**values}
    if any(type(result[k]) is not bool for k in ('enabled','cleanup_after_training')) or (
            type(result['compression_chunk_bytes']) is not int or result['compression_chunk_bytes']<4096 or
            type(result['compression_level']) is not int or not 0<=result['compression_level']<=9 or
            type(result['resident_bytes']) is not int or result['resident_bytes']<0 or
            type(result['lock_timeout_seconds']) is not int or result['lock_timeout_seconds']<1):
        raise ValueError('Q3压缩块、等级、清理或等待参数无效')
    if result['root'] is not None and not isinstance(result['root'],str):
        raise ValueError('Q3准备目录需要路径字符串')
    return result


def location(config,prepared):
    settings = cache_options(config.get('prepared_cache',{}))
    source = Path(prepared['storage']['root']).resolve()
    raw = Path(prepared['manifest']['data_root']).resolve()
    root = Path(settings['root']).resolve() if settings['root'] else source.parent/'q3-prepared'
    for protected in (source,raw,Path(__file__).resolve().parents[4]):
        if root==protected or root.is_relative_to(protected) or protected.is_relative_to(root):
            raise ValueError('Q3派生缓存目录不能与原始数据、公共输入或代码重叠')
    owner = dict(protocol='q3-prepared-b2nd-v1',run_dir=str(Path(config['run_dir']).resolve()))
    return settings,root,root/digest(owner)[:24],owner


def ensure(directory,owner):
    if directory.is_symlink():
        raise ValueError('Q3缓存目录不能为符号链接')
    directory.mkdir(parents=True,exist_ok=True)
    receipt = directory/'owner.json'
    if receipt.exists():
        if read_json(receipt)!=owner:
            raise ValueError('Q3缓存目录归属不同')
    else:
        if any(directory.iterdir()):
            raise ValueError('Q3缓存目录缺少归属且非空')
        write_json(receipt,owner)


@contextmanager
def cache_lease(config,prepared):
    settings,root,directory,owner = location(config,prepared)
    root.mkdir(parents=True,exist_ok=True)
    with FileLock(root/(directory.name+'.use.lock'),timeout=settings['lock_timeout_seconds']):
        ensure(directory,owner)
        yield directory


def remove_payload(directory,key):
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError('Q3缓存载荷目录无效')
    record = read_json(directory/'record.json') if (directory/'record.json').exists() else read_json(directory/'owner.json')
    if record['key']!=key:
        raise ValueError('Q3缓存载荷身份不同')
    files = list(directory.iterdir())
    if any(p.is_symlink() or not p.is_file() or not (
            re.fullmatch(r'a\d+\.b2nd',p.name) or p.name in ('owner.json','record.json','record.json.pending')) for p in files):
        raise ValueError('Q3缓存载荷存在未登记文件')
    amount = sum(p.stat().st_size for p in files)
    for path in files:
        path.unlink()
    directory.rmdir()
    return len(files),amount


def cleanup(config,prepared):
    _,root,directory,owner = location(config,prepared)
    if not directory.exists():
        return dict(files=0,bytes=0)
    if directory.resolve().parent!=root.resolve() or read_json(directory/'owner.json')!=owner:
        raise ValueError('清理目录不属于当前Q3训练')
    entries = list(directory.iterdir())
    if any(p.is_symlink() or not (p.name=='owner.json' or re.fullmatch(r'[0-9a-f]{64}(\.pending|\.lock)?',p.name)) for p in entries):
        raise ValueError('Q3缓存目录存在非本协议文件')
    count,amount = 0,0
    for path in entries:
        if path.is_dir():
            n,size = remove_payload(path,path.name.removesuffix('.pending'))
            count,amount = count+n,amount+size
        else:
            if not path.is_file():
                raise ValueError('Q3缓存条目类型无效')
            count,amount = count+1,amount+path.stat().st_size
            path.unlink()
    directory.rmdir()
    return dict(files=count,bytes=amount,root_absent=not directory.exists())


class BlockTensor:
    def __init__(self,path):
        self.array = CompressedArray(path)
        self.shape,self.ndim = self.array.shape,self.array.ndim
        self.device = torch.device('cpu')
        self.resident_bytes = 4096+self.array.decode_workspace_bytes

    def __getitem__(self,index):
        index = tuple(v.cpu().numpy() if isinstance(v,torch.Tensor) else v for v in index)
        return torch.from_numpy(np.asarray(self.array[index]))


class PreparedCache:
    def __init__(self,config,prepared,payload,identity):
        self.settings,self.root,self.path,self.owner = location(config,prepared)
        self.limit = 2**63-1
        self.prepared,self.payload = prepared,payload
        self.identity = identity
        self.reuse_only = False
        self.resident_source = digest(dict(prepared_identity=prepared['identity'],storage=prepared['storage'],
                                           manifest=prepared['manifest']))
        self.log_dir = Path(config['run_dir'])/'cpu-prepare'
        self.guard = None
        self.last_observation = None
        self.resident = OrderedDict()
        self.resident_bytes = 0

    def clear(self):
        while self.resident:
            self.evict()

    def evict(self):
        _,(retained,_) = self.resident.popitem(last=False)
        self.resident_bytes -= retained.nbytes
        retained.close()

    def fingerprint(self,target):
        return tuple((p.name,p.stat().st_size,p.stat().st_mtime_ns) for p in sorted(target.iterdir()))

    def remember(self,key,target,value):
        amount = payload_bytes(value)
        limit = self.settings['resident_bytes']
        if self.guard is None or amount>limit:
            return
        while self.resident and self.resident_bytes+amount>limit:
            self.evict()
        retained = RetainedPayload(self.guard,value,'q3_resident_'+self.payload,required=False)
        if retained.value is not None:
            self.resident[(key,self.resident_source)] = retained,self.fingerprint(target)
            self.resident_bytes += retained.nbytes

    def report(self,entry,started,lock_seconds,*,reused,compressed_bytes,compute_seconds=None,
               write_seconds=None,read_seconds=None):
        # 2026-12-02｜GPT-6｜代码助手2｜观测仅写事件与外层汇总，不进入缓存载荷和身份。
        self.last_observation = dict(reused=reused,seconds=perf_counter()-started,lock_wait_seconds=lock_seconds,
            compute_seconds=compute_seconds,write_seconds=write_seconds,read_seconds=read_seconds,
            compressed_bytes=compressed_bytes)
        event(self.log_dir,'q3_prepared_cache',case_id=entry['case_id'],payload=self.payload,
              format='b2nd',**self.last_observation)

    def key(self,entry):
        return digest(dict(protocol=self.owner['protocol'],payload=self.payload,identity=self.identity,
            source=self.prepared['storage']['cases'][entry['case_id']],case=entry['case_id'],
            shape=list(entry['image'].shape),spacing=entry['processed_spacing'],unknown=entry['unknown_classes']))

    def get(self,entry,produce,estimated_bytes):
        scratch = 2*compression_threads()*self.settings['compression_chunk_bytes']
        if self.guard is None or not self.settings['enabled']:
            return self.get_admitted(entry,produce,estimated_bytes)
        with self.guard.admit(scratch,label='q3_compression_scratch') as ready:
            if ready is None:
                raise InterruptedError('Q3压缩缓存已取消')
            return self.get_admitted(entry,produce,estimated_bytes)

    def get_admitted(self,entry,produce,estimated_bytes):
        self.last_observation = None
        if not self.settings['enabled']:
            return produce()
        started = perf_counter()
        key = self.key(entry)
        target = self.path/key
        resident_key = key,self.resident_source
        if resident_key in self.resident:
            retained,signature = self.resident[resident_key]
            if target.is_dir() and self.fingerprint(target)==signature:
                if read_json(target/'record.json')['key']!=key:
                    raise ValueError('Q3驻留缓存身份不同')
                self.resident.move_to_end(resident_key)
                self.report(entry,started,0.,reused=True,read_seconds=0.,
                    compressed_bytes=sum(row[1] for row in signature))
                return retained.value
            self.resident.move_to_end(resident_key,last=False)
            self.evict()
        self.root.mkdir(parents=True,exist_ok=True)
        lock_started = perf_counter()
        with FileLock(self.root/'.directories.lock',timeout=self.settings['lock_timeout_seconds']):
            lock_seconds = perf_counter()-lock_started
            ensure(self.path,self.owner)
        lock_started = perf_counter()
        with FileLock(self.path/(key+'.lock'),timeout=self.settings['lock_timeout_seconds']):
            lock_seconds += perf_counter()-lock_started
            target,pending = self.path/key,self.path/(key+'.pending')
            hit = target.exists()
            if not hit:
                if self.reuse_only:
                    raise FileNotFoundError(f'原单卡冻结缓存缺失，拒绝重新计算：{key}')
                if pending.exists():
                    remove_payload(pending,key)
                if shutil.disk_usage(self.path).free<int(estimated_bytes)+2**30:
                    raise OSError('Q3压缩缓存磁盘余量不足')
                pending.mkdir()
                write_json(pending/'owner.json',dict(key=key))
                arrays = []

                def encode(value):
                    if isinstance(value,(torch.Tensor,np.ndarray)):
                        tensor = isinstance(value,torch.Tensor)
                        array = value.detach().cpu().numpy() if tensor else value
                        name = 'a'+str(len(arrays))+'.b2nd'
                        arrays.append(name)
                        save_compressed(pending/name,array,self.settings,
                            boundary=self.guard.checkpoint if self.guard is not None else None)
                        return dict(kind='tensor' if tensor else 'array',name=name,shape=list(array.shape),dtype=str(array.dtype))
                    if isinstance(value,dict):
                        return dict(kind='dict',items={k:encode(v) for k,v in value.items()})
                    if isinstance(value,(tuple,list)):
                        return dict(kind='tuple' if isinstance(value,tuple) else 'list',items=[encode(v) for v in value])
                    return dict(kind='scalar',value=json_data(value))

                compute_started = perf_counter()
                value = produce()
                compute_seconds = perf_counter()-compute_started
                write_started = perf_counter()
                tree = encode(value)
                write_json(pending/'record.json',dict(key=key,tree=tree,arrays=arrays))
                os.replace(pending,target)
                write_seconds = perf_counter()-write_started
                if self.payload=='frozen':
                    value['coarse'] = BlockTensor(target/tree['items']['coarse']['name'])
                self.report(entry,started,lock_seconds,reused=False,compute_seconds=compute_seconds,
                    write_seconds=write_seconds,compressed_bytes=sum(p.stat().st_size for p in target.iterdir()))
                self.remember(key,target,value)
                return value
            read_started = perf_counter()
            record = read_json(target/'record.json')
            if record['key']!=key:
                raise ValueError('Q3准备缓存身份不同')

            def decode(node,path=()):
                kind = node['kind']
                if kind in ('tensor','array'):
                    name = node['name']
                    if name not in record['arrays'] or not re.fullmatch(r'a\d+\.b2nd',name):
                        raise ValueError('Q3压缩数组路径无效')
                    array = CompressedArray(target/name)
                    if list(array.shape)!=node['shape'] or str(array.dtype)!=node['dtype']:
                        raise ValueError('Q3压缩数组头与记录不同')
                    if kind=='tensor' and path==('coarse',):
                        return BlockTensor(target/name)
                    values = np.asarray(array)
                    return torch.from_numpy(values) if kind=='tensor' else values
                if kind=='dict':
                    return {k:decode(v,(*path,k)) for k,v in node['items'].items()}
                if kind in ('tuple','list'):
                    values = [decode(v,(*path,i)) for i,v in enumerate(node['items'])]
                    return tuple(values) if kind=='tuple' else values
                if kind!='scalar':
                    raise ValueError('Q3缓存节点类型无效')
                return node['value']

            value = decode(record['tree'])
            read_seconds = perf_counter()-read_started
            self.report(entry,started,lock_seconds,reused=True,read_seconds=read_seconds,
                compressed_bytes=sum(p.stat().st_size for p in target.iterdir()))
            self.remember(key,target,value)
            return value
