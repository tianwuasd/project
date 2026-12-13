# 2026-12-13｜先心代码助手2-2｜隔离诊断仍使用宿主统一卷锁。
from contextlib import contextmanager,nullcontext
from contextlib import ExitStack
from pathlib import Path
from filelock import FileLock
import os
import shutil
import math
import sys
from time import monotonic
import numpy as np
import torch
from torch.nn import functional as F
from ..stunet.streaming import tiles
from ...acceleration.limits import raw_capacity
from .receivers import ATLAS_BYTES


def case_evidence_limit(settings):
    return settings['case_evidence_mib']*2**20


def exported_bytes(value):
    if isinstance(value,torch.Tensor):
        # Python 浮点、列表槽位及每维的嵌套列表，另计容器扩容。
        nodes = sum(math.prod(value.shape[:i]) for i in range(value.ndim))
        return 256+64*value.numel()+128*nodes
    if isinstance(value,dict):
        return sys.getsizeof(value)+256+sum(exported_bytes(k)+exported_bytes(v) for k,v in value.items())
    if isinstance(value,(list,tuple)):
        return sys.getsizeof(value)+128+sum(exported_bytes(v) for v in value)
    return sys.getsizeof(value)+16


class CaseEvidenceBudget:
    def __init__(self,settings):
        self.limit = case_evidence_limit(settings)
        self.used = self.branches = self.points = self.edges = 0
        self.omitted = []

    def admit(self,roi,out):
        branches = self.branches+len(out['branches'])
        points = self.points+sum(len(b['points_mm']) for b in out['branches'])
        edges = self.edges+len(out['edges'])
        records = [out[k] for k in ('branches','edges','anatomy_fields')]
        size = self.used+exported_bytes(records)+4096+2048*len(out.get('queries',[]))
        # 原始逐点列表、复制的规范分支、规则字段引用、序列化缓冲及跨区域配对。
        total = 8*size+branches*(256*branches+16*points)+128*edges*edges
        if total>self.limit:
            self.omitted.append(dict(roi=roi,reason='case_curve_evidence_limit',required_bytes=total,
                branches=len(out['branches']),edges=len(out['edges']),fields=len(out['anatomy_fields'])))
            return False
        self.used,self.branches,self.points,self.edges = size,branches,points,edges
        return True


def budget(shape,native_shape,patch,local_size,block,stage):
    pooled = math.prod(math.ceil(int(n)/32)*8 for n in shape)
    window = math.prod(patch)
    local = local_size**3
    base = stage!='localizer'
    geometry = stage in ('local','prediction')
    disk = math.prod(max(int(n),p) for n,p in zip(shape,patch))*48 if base else 0
    disk += math.prod(shape)*48+math.prod(native_shape) if geometry else 0
    target_host = math.prod(map(int,shape))*192 if stage=='localizer' else 0
    window_buffer = max(window,local if geometry else 0)*192 if base else 0
    return dict(rank_prediction_bytes=target_host+4*block+(pooled*96 if stage!='base' else 0)
        +window_buffer+(ATLAS_BYTES if geometry else 0),window_buffer_bytes=window_buffer,
        prediction_disk_bytes=int(disk)+65536 if disk else 0,block_workspace_bytes=4*block,
        locator_device_bytes=pooled*512 if stage!='base' else 0,
        local_device_estimate_bytes=local*1024 if geometry else 0,base_device_bytes=window*512 if base else 0)


def has_disk_space(path,amount,held=0):
    usage = shutil.disk_usage(path)
    if amount+2**30>usage.total:
        raise OSError(f'病例磁盘上限不足，需要 {amount} 字节及 1 GiB 预留')
    return amount+held+2**30<=usage.free


class EvaluationLock(FileLock):
    def _acquire(self):
        self.heartbeat()
        return super()._acquire()


class SharedVolumeLock(EvaluationLock):
    def _release(self):
        # 保留固定 inode，关闭持有 flock 的描述符即释放锁。
        fd = self._context.lock_file_fd
        self._context.lock_file_fd = None
        os.close(fd)

    def _fallback_to_soft_lock(self):
        raise OSError('公共卷锁所在本机文件系统必须支持 flock')


def linux_system_volume_lock(device):
    import grp
    import stat
    root = Path('/var/lib/chd-segmentation/locks')
    group = grp.getgrnam('chd-q3').gr_gid
    directory = root.lstat()
    if not stat.S_ISDIR(directory.st_mode) or directory.st_uid!=0 or directory.st_gid!=group or (
            stat.S_IMODE(directory.st_mode)!=0o750):
        raise PermissionError('公共锁目录须由 root:chd-q3 管理，权限 0750')
    path = root/f'q3-evaluation-{device}.lock'
    record = path.lstat()
    if not stat.S_ISREG(record.st_mode) or record.st_uid!=0 or record.st_gid!=group or (
            record.st_nlink!=1 or stat.S_IMODE(record.st_mode)!=0o660):
        raise PermissionError('卷锁文件须由 root:chd-q3 预建，权限 0660')
    return SharedVolumeLock(str(path),mode=0o660)


def linux_volume_lock(device):
    import stat
    configured = os.environ.get('CHD_Q3_VOLUME_LOCK_ROOT')
    root = Path(configured) if configured else Path(os.environ.get('XDG_STATE_HOME',Path.home()/'.local/state'))/'chd-segmentation/locks'
    if not root.is_absolute():
        raise ValueError('卷锁目录必须使用绝对路径')
    if configured and root==Path('/var/lib/chd-segmentation/locks'):
        return linux_system_volume_lock(device)
    if root.is_symlink():
        raise PermissionError('用户卷锁目录不能是符号链接')
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    directory = root.lstat()
    if not stat.S_ISDIR(directory.st_mode) or directory.st_uid!=os.getuid() or stat.S_IMODE(directory.st_mode)&0o077:
        raise PermissionError('用户卷锁目录须由当前账号所有，权限 0700')
    path = root/f'q3-evaluation-{device}.lock'
    if path.exists() or path.is_symlink():
        record = path.lstat()
        if not stat.S_ISREG(record.st_mode) or record.st_uid!=os.getuid() or record.st_nlink!=1 or (
                stat.S_IMODE(record.st_mode)&0o077):
            raise PermissionError('用户卷锁须为当前账号所有的私有常规文件')
    return SharedVolumeLock(str(path),mode=0o600)


@contextmanager
def disk_lease(guard,path,amount):
    if getattr(guard.client.handle,'remote_resource',False):
        with guard.client.disk_lease(path,amount):
            yield
        return
    with host_disk_lease(guard,path,amount):
        yield


@contextmanager
def host_disk_lease(guard,path,amount):
    directory = Path(path)
    # 同主机参与作业使用统一锁目录，结果目录与资源会话均不参与锁的命名。
    device = directory.stat().st_dev
    if os.name=='nt':
        lock_root = Path(os.environ['PROGRAMDATA'])/'chd-segmentation-locks'
        lock_root.mkdir(exist_ok=True)
        lock = EvaluationLock(str(lock_root/f'q3-evaluation-{device}.lock'))
    else:
        lock = linux_volume_lock(device)
    def checkpoint():
        if guard.client.handle.cancel.is_set():
            raise InterruptedError('病例卷锁等待已取消')
    lock.heartbeat = checkpoint
    handle = guard.client.handle
    limit = handle.resources.get('max_wait')
    deadline = None if limit is None else monotonic()+limit
    while True:
        timeout = -1 if deadline is None else max(0,deadline-monotonic())
        with lock.acquire(timeout=timeout):
            checkpoint()
            if has_disk_space(directory,amount):
                yield
                return
        remaining = None if deadline is None else deadline-monotonic()
        if remaining is not None and remaining<=0:
            raise TimeoutError('评价结果写入等待磁盘空间超时')
        if handle.cancel.wait(.2 if remaining is None else min(.2,remaining)):
            raise InterruptedError('评价结果写入已取消')


def wait_device(guard,device,required,started,release):
    if device.type!='cuda':
        return
    handle = guard.client.handle
    resources = handle.resources
    limit = resources.get('max_wait')
    cleared = False
    while True:
        if guard.client.snapshot().cancelled:
            raise InterruptedError('病例设备等待已取消')
        free,total = torch.cuda.mem_get_info(device)
        reserve = max(resources['vram_reserve_bytes'],int(total*resources['vram_reserve_fraction']))
        ceiling = total-reserve-torch.cuda.memory_allocated(device)
        if required>ceiling:
            raise MemoryError(f'病例需要新增显存{required}字节，扣除预留和本进程活动张量后容量为{ceiling}字节')
        if free>=required+reserve:
            return
        if not cleared:
            if release is not None:
                release()
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
            cleared = True
            continue
        remaining = None if limit is None else limit-(monotonic()-started)
        if remaining is not None and remaining<=0:
            raise TimeoutError('病例设备等待已达到会话时限')
        if handle.cancel.wait(.2 if remaining is None else min(.2,remaining)):
            raise InterruptedError('病例设备等待已取消')


@contextmanager
def active_resources(guard,device,host,required,label,release=None):
    handle = guard.client.handle
    started = monotonic()
    completed = False
    try:
        facts = guard.client.snapshot().host
        with handle.condition:
            protected = handle.state['workspace_capacity']+handle.state['fixed_rss']
        # 额度可在等待时增长；永久上限由物理内存、项目策略及工作池决定。
        ceiling = max(0,raw_capacity(handle.resources,facts,protected)-1)
        if host>ceiling:
            raise MemoryError(f'病例需要活动内存{host}字节，扣除保留空间后项目上限为{ceiling}字节')
        with guard.admit(host,label=label,wait=True,release=release) as ticket:
            if ticket is None:
                raise InterruptedError('病例内存等待已取消')
            wait_device(guard,device,required,started,release)
            yield
        completed = True
    finally:
        if not completed:
            # 不同进程病例份额可不同，使用已有共享取消信号唤醒病例等待与批次就绪门。
            handle.cancel.set()
            with handle.condition:
                handle.condition.notify_all()


@contextmanager
# 2026-11-29｜GPT-6｜代码助手2｜允许L1提供实际池化尺度预算。
def admit_case(entry,workspace,device,patch,local_size,stage,settings,copies=1,estimate=None):
    if estimate is None:
        estimate = budget(entry['image'].shape[1:],entry['source_shape_xyz'],patch,local_size,workspace.block_bytes,stage)
    if copies not in (1,2) or workspace.guard is None:
        raise ValueError('方案A资源准入需要活动的病例资源会话')
    demands = {}
    output = workspace.owner['identity'].get('output')
    volumes = [(workspace.path,estimate['prediction_disk_bytes'])]
    if output is not None:
        volumes.append((output,2*math.prod(entry['source_shape_xyz'])+2*case_evidence_limit(settings)+2**20))
    for path,size in volumes:
        if size:
            device_id = os.stat(path).st_dev
            demands[device_id] = path,demands.get(device_id,(None,0))[1]+copies*size
    required = max(estimate[k] for k in ('locator_device_bytes','local_device_estimate_bytes','base_device_bytes'))
    host = estimate['rank_prediction_bytes']+(copies-1)*ATLAS_BYTES
    if stage=='prediction':
        host += copies*case_evidence_limit(settings)
    if device.type!='cuda':
        host += required
    release = getattr(workspace,'pressure_release',workspace.release)
    with ExitStack() as leases,active_resources(workspace.guard,device,host,required,'q3_active_'+stage,release):
        for _,(path,size) in sorted(demands.items()):
            leases.enter_context(disk_lease(workspace.guard,path,size))
        with workspace.reserved_case():
            previous = getattr(workspace,'q3_window_buffer_bytes',None)
            workspace.q3_window_buffer_bytes = estimate['window_buffer_bytes']
            try:
                yield estimate
            finally:
                if previous is None:
                    del workspace.q3_window_buffer_bytes
                else:
                    workspace.q3_window_buffer_bytes = previous


def locate(model,image,device,boundary=None,block_bytes=16*2**20):
    shape = tuple(image.shape[1:])
    grid = tuple(math.ceil(n/32)*8 for n in shape)
    pooled = torch.empty((1,1,*grid),device='cpu')
    fraction = torch.empty_like(pooled)
    for section in tiles(grid,max(1,block_bytes//1024)):
        with boundary() if boundary else nullcontext():
            axes = [np.arange(s.start*4,s.stop*4) for s in section]
            slices = np.ix_(*[a.clip(0,n-1) for a,n in zip(axes,shape)])
            ct = torch.from_numpy(np.ascontiguousarray(image[(0,*slices)]))[None,None]
            valid = np.ones(tuple(map(len,axes)),bool)
            for dim,(axis,n) in enumerate(zip(axes,shape)):
                sizes = [1,1,1]
                sizes[dim] = -1
                valid &= (axis<n).reshape(sizes)
            pooled[(0,0,*section)] = F.avg_pool3d(ct,4,4)[0,0]
            fraction[(0,0,*section)] = F.avg_pool3d(torch.from_numpy(valid).float()[None,None],4,4)[0,0]
    with boundary() if boundary else nullcontext():
        return model.forward_pooled(pooled.to(device),fraction.to(device))
