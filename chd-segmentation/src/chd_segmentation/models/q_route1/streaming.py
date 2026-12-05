# 2026-12-03｜模型未提供｜代码助手1-2｜普通Q全图概率按原窗口与候选顺序消费。
from contextlib import contextmanager, ExitStack
import math
from pathlib import Path

import numpy as np
import torch

from ...observability.events import event
from ...prediction.frozen_windows import window_options, window_buffer_bytes
from ...prediction.slabs import slab_probabilities
from ...prediction.streaming import ProbabilityPlanes, NativePlaneRestore
from ..stunet.streaming import tiles
from .geometry import crop_start, crop_local_input, sample_context
from .comparisons import infer_local
from .fusion import core_weight
from .validation_store import ValidationWorkspace
from .validation_loss import SegmentationStatistics


MIB = 2**20


def enabled(bundle):
    return (bundle.stage=='local' and bundle.config['model']=='q_route1' and 'q3' not in bundle.config
            and bundle.config.get('localizer',{}).get('mode')!='landmark_l1'
            and bundle.training_cache.settings.get('sparse_local',False))


def stream_plan(shape,patch,candidates,quota,settings,*,native_shape=None,cached=False):
    padded = tuple(max(n,p) for n,p in zip(shape,patch))
    plane = math.prod(padded[1:])
    if 11*plane*4>4*2**30:
        raise MemoryError('单个概率平面超过4GiB独立数组上限')
    corrections = candidates*96**3*12*4
    native = math.prod(native_shape) if native_shape is not None else 0
    if native>4*2**30 or not 0<=candidates<=24:
        raise ValueError('流式输出数组或候选数量超出既定上限')
    # 包含组装、融合、映射、两张保留平面、插值双平面副本与逐块统计。
    plane_work = plane*11*4*12
    local = 128**3*512+64*MIB
    minimum_block = window_buffer_bytes(patch,11)
    maximum = min(settings.get('validation_max_block_bytes') or 4*2**30,4*2**30)
    if maximum<minimum_block:
        raise MemoryError('流式最大块不能容纳原基座单窗口缓冲')
    ring = 0 if cached else patch[0]*plane*48
    fixed = corrections+native+plane_work+local
    minimum = fixed+ring+4*minimum_block
    if quota<minimum:
        raise MemoryError(f'全图流式最小工作区需要{minimum}字节，当前额度为{quota}')
    block = min(maximum,max(minimum_block,(quota-fixed-ring)//4))
    ring = 0 if cached else min(math.prod(padded)*48,ring+max(0,(quota-fixed-ring-4*block)//2))
    amount = fixed+ring+4*block
    return dict(quota_bytes=amount,minimum_bytes=minimum,block_bytes=block,
        ring_bytes=ring,array_bytes=corrections+native,plane_workspace_bytes=plane_work,
        local_workspace_bytes=local,cached_base=cached,candidates=candidates)


class StreamWorkspace(ValidationWorkspace):
    def __init__(self,bundle,entry,plan,guard,*,rank=0,operation='validation'):
        root = Path(bundle.config['run_dir'])/('local' if operation=='validation' else 'prediction')
        config = dict(bundle.config,run_dir=str(root))
        super().__init__(config,dict(case_id=entry['case_id'],operation=operation),
            plan['block_bytes'],guard,storage='memory',array_budget_bytes=plan['array_bytes'],
            reserved_bytes=plan['quota_bytes'],rank=rank,operation=operation)
        self.flush_seconds = 0.


@contextmanager
def frozen_source(bundle,entry,guard):
    from .validation_cache import ValidationCache
    from .sparse_cache import SparseLocalCache
    from .sparse_inputs import build_sparse_inputs
    with ValidationCache(bundle).acquire(entry,None,None,only_existing=True,guard=guard) as legacy:
        if legacy is not None:
            yield legacy
            return
        cache = SparseLocalCache(bundle)
        source = cache.acquire(entry,lambda destination,key:
            build_sparse_inputs(bundle,entry,destination,key,guard),guard)
        try:
            yield dict(base=source.probability,features=source.features,candidates=source.candidates,
                       probability=None,reserved_bytes=source.reserved_bytes)
        finally:
            source.close()


class CoreCorrections:
    def __init__(self,bundle,entry,frozen,workspace,*,validation):
        from .adapter import SOLVER
        self.workspace,self.shape = workspace,tuple(entry['image'].shape[1:])
        candidates = frozen['candidates'][:bundle.config['max_candidates']]
        self.scores = workspace.create('layer',(len(candidates),11,96,96,96),np.float32)
        self.weights = workspace.create('layer',(len(candidates),96,96,96),np.float32)
        self.starts,self.diagnostics = [],[]
        for index,candidate in enumerate(candidates):
            with workspace.boundary(),torch.inference_mode():
                start = crop_start(candidate,128)
                inputs,editable = crop_local_input(entry['image'],frozen['base'],start,128)
                context = sample_context(frozen['features'],candidate.center,samples=16)
                output = bundle.model(inputs.to(bundle.device),context.to(bundle.device),editable.to(bundle.device))
                final,trace = infer_local(output,editable.to(bundle.device),bundle.config['method'],SOLVER)
                core = (slice(None),slice(None),*output['core'])
                weight = (core_weight(96,width=8)*editable[core][0,0]).numpy()
                scores = final.softmax(1)[0].cpu().numpy()
                self.scores[index] = scores*weight
                self.weights[index] = weight
                self.starts.append(tuple(s+16 for s in start))
                self.diagnostics.append(dict(start=list(start),energy=trace.energy_F.cpu().tolist() if trace is not None else []))
                del inputs,editable,context,output,final,trace,weight,scores
            workspace.release(entry['image'])
            workspace.progress('q_local_stream_cores',index+1,len(candidates))

    def apply(self,depth,base):
        total = np.zeros_like(base)
        weights = np.zeros(self.shape[1:],np.float32)
        for index,start in enumerate(self.starts):
            if not start[0]<=depth<start[0]+96:
                continue
            dst = tuple(slice(max(0,s),min(n,s+96)) for s,n in zip(start[1:],self.shape[1:]))
            if any(s.stop<=s.start for s in dst):
                continue
            src = (depth-start[0],*(slice(t.start-s,t.stop-s) for t,s in zip(dst,start[1:])))
            total[(slice(None),*dst)] += self.scores[(index,slice(None),*src)]
            weights[dst] += self.weights[(index,*src)]
        result = (np.maximum(0,1-weights)*base+total)/np.maximum(1,weights)
        return np.where(weights[None]==0,base,result)

    def close(self):
        self.workspace.drop(self.scores)
        self.workspace.drop(self.weights)
        self.scores,self.weights = None,None


@contextmanager
def full_stream(bundle,entry,*,validation=False,quota_bytes=None):
    from ...acceleration.accounting import available
    from .sparse_inputs import sparse_capacity
    guard = getattr(bundle,'validation_guard' if validation else 'training_guard',None)
    if bundle.config['local_size']!=128 or bundle.config['precision']!='fp32':
        raise ValueError('普通Q全图流式需要128立方FP32局部配置')
    if guard is None and not bundle.config['technical']:
        raise RuntimeError('正式全图流式需要实际资源会话')
    with ExitStack() as cleanup,torch.inference_mode():
        frozen = cleanup.enter_context(frozen_source(bundle,entry,guard))
        quota = sparse_capacity(guard)
        policy = getattr(bundle,'validation_policy',None) if validation else None
        if policy is not None or quota_bytes is not None:
            limit = policy['quota_bytes'] if quota_bytes is None else quota_bytes
            quota = min(quota,max(0,limit-frozen['reserved_bytes']))
        candidates = frozen['candidates'][:bundle.config['max_candidates']]
        shape = tuple(entry['image'].shape[1:])
        plan = stream_plan(shape,bundle.spec['patch'],len(candidates),quota,bundle.config['execution'],
            native_shape=None if validation else entry['source_shape_xyz'],cached=frozen['probability'] is not None)
        if guard is not None:
            handle = guard.client.handle
            with handle.condition:
                if available(handle.state,protect_pool=True)<plan['quota_bytes']:
                    raise MemoryError('流式病例实际额度在准备后不足')
                ready = cleanup.enter_context(guard.client.reserve(plan['quota_bytes'],purpose='q_full_stream',wait=False))
                if ready is None:
                    raise MemoryError('流式病例最小额度当前不可用')
        rank = policy['rank'] if policy is not None else 0
        operation = 'validation' if validation else 'prediction'
        workspace = cleanup.enter_context(StreamWorkspace(bundle,entry,plan,guard,rank=rank,operation=operation))
        event(workspace.config['run_dir'],'q_full_stream_plan',case_id=entry['case_id'],rank=rank,operation=operation,**plan)
        cores = CoreCorrections(bundle,entry,frozen,workspace,validation=validation)
        cleanup.callback(cores.close)
        if validation:
            statistics = SegmentationStatistics(entry['unknown_classes'],bundle.prepared['dataset'])
            def consume(depth,base):
                probability = cores.apply(depth,base)
                for section in tiles((1,*shape[1:]),max(1,workspace.block_bytes//320)):
                    with workspace.boundary():
                        spatial = (slice(depth,depth+1),*section[1:])
                        values = probability[(slice(None),*section[1:])][:,None]
                        statistics.update(values,np.array(entry['label'][spatial],copy=True))
                    workspace.release()
        else:
            from .adapter import MAPPING,export_probabilities
            restore = NativePlaneRestore(shape,len(MAPPING[bundle.prepared['dataset']]),entry,workspace)
            def consume(depth,base):
                restore(depth,export_probabilities(cores.apply(depth,base),bundle.prepared['dataset']))
        if frozen['probability'] is not None:
            for depth in range(shape[0]):
                with workspace.boundary():
                    consume(depth,np.asarray(frozen['probability'][:,depth,:,:]))
        else:
            options = window_options(bundle.device,bundle.spec['patch'],11,bundle.config['execution'],workspace.block_bytes)
            options['window_batch'] = min(options['window_batch'],max(1,4*workspace.block_bytes//(math.prod(bundle.spec['patch'])*112)))
            planes = ProbabilityPlanes(shape,tuple(max(n,p) for n,p in zip(shape,bundle.spec['patch'])),11,consume)
            slab_probabilities(entry['image'],bundle.base,bundle.spec['patch'],11,options,bundle.device,
                               workspace,None,plan['ring_bytes'],consume=planes)
            planes.finish()
        from .adapter import SOLVER
        yield (statistics.result() if validation else restore.finish()),dict(
            execution='full-stream',operation=operation,solver=dict(SOLVER),rois=cores.diagnostics,**plan)
