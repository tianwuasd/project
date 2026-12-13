# 2026-11-30｜GPT-6｜代码助手2｜GPU准入前的纯CPU准备与压缩缓存复用。
# 2026-12-12｜先心代码助手2-2｜CPU准备使用定位器的有界网格。
# 2026-12-13｜先心代码助手2-2｜诊断CPU准备仅消费外层已批准的会话。
from pathlib import Path
from dataclasses import replace
import gc
import math
from time import perf_counter

import psutil
import torch

from ...acceleration import ResourceSession,ResourceDemand,RuntimeRequest
from ...acceleration.contracts import SafeBoundary
from .memory import AGuard
from ...artifacts.store import write_json
from ...observability.events import event
from ...preprocessing.inputs import resolve_preprocessed
from .cache import cache_options
from .dataset import native_labels,CanonicalLabelArray,case_rows
from .training_cache import Q3TrainingCache
from .l1.config import overrides
from .l1.inputs import pooled,targets,grid,preparation_config


def enabled(config,stage):
    return (config.get('localizer',{}).get('mode')=='landmark_l1' and stage in ('localizer','local') and
            cache_options(config.get('prepared_cache',{}))['enabled'])


def selected_cases(config,prepared,stage,case_ids):
    # 2026-12-02｜GPT-6｜代码助手2｜短测只过滤执行范围，不更改冻结组别或参考集合。
    from ..workflow import stage_case_names
    permitted = stage_case_names(config,prepared,stage)
    if case_ids is None:
        return permitted
    if not isinstance(case_ids,(list,tuple)) or not 1<=len(case_ids)<=2 or any(
            not isinstance(name,str) or not name for name in case_ids) or len(set(case_ids))!=len(case_ids):
        raise ValueError('局部准备必须显式指定1至2个不重复的病例ID')
    if set(case_ids)-set(permitted):
        raise ValueError(f'局部准备病例不属于原{stage}阶段允许集合')
    return [name for name in permitted if name in case_ids]


# 2026-12-13，N1：准备预算与实际准备共用同一网格和工作集尺寸。
def preparation_case_plan(shape,settings,stage):
    if stage not in ('localizer','local'):
        raise ValueError('CPU准备只支持定位器及局部输入准备')
    pooled_shape = tuple(grid(shape,settings))
    voxels, cells = math.prod(int(n) for n in shape),math.prod(int(n) for n in pooled_shape)
    image_bytes = cells*8
    target_bytes = cells*108 if stage=='localizer' else 0
    return dict(stage=stage,shape_zyx=[int(n) for n in shape],pooled_shape_zyx=list(pooled_shape),
        source_voxels=voxels,pooled_voxels=cells,image_payload_bytes=image_bytes,
        target_payload_bytes=target_bytes,image_admission_bytes=image_bytes+16*2**20,
        target_admission_bytes=target_bytes+16*2**20 if target_bytes else 0,
        image_cache_reserve_bytes=image_bytes+2**20,
        target_cache_reserve_bytes=target_bytes+2**20 if target_bytes else 0)


def preparation_plan(config,prepared):
    config = preparation_config(config)
    stages = []
    for current in ('localizer','local'):
        if not enabled(config,current):
            raise ValueError('CPU准备计划需要启用实际压缩准备流程')
        rows = []
        for name in selected_cases(config,prepared,current,None):
            shape = prepared['storage']['cases'][name]['shape_czyx']
            if len(shape)!=4 or any(type(n) is not int or n<1 for n in shape):
                raise ValueError('CPU准备元数据必须包含四维正整数shape_czyx')
            rows.append(dict(case_id=name,**preparation_case_plan(shape[1:],config['localizer'],current)))
        if not rows:
            raise ValueError('CPU准备阶段不能没有原分组病例')
        stages.append(dict(stage=current,cases=rows,models_loaded=0,gpus_requested=0))
    return stages


def prepare(config,prepared_path,stage,*,case_ids=None,diagnostic_path=None):
    from ..workflow import load_prepared,selected_prepared
    from ..offline import model_storage_lease
    from .cache import cache_lease
    config = preparation_config(config)
    stages = ('localizer','local') if stage=='all' else (stage,)
    if not all(enabled(config,current) for current in stages):
        raise ValueError('独立准备仅支持启用压缩准备的Q3-A L1')
    prepared = load_prepared(prepared_path)
    names = list(dict.fromkeys(name for current in stages for name in selected_cases(config,prepared,current,case_ids)))
    report = Path(diagnostic_path).absolute() if diagnostic_path is not None else None
    if case_ids is not None:
        root = (Path(config['run_dir'])/'cpu-prepare'/'diagnostics').resolve()
        if report is None or report.resolve()!=report or not report.parent.is_relative_to(root) or report.exists():
            raise ValueError('局部准备需要run_dir/cpu-prepare/diagnostics内尚不存在的独立报告路径')
    elif report is not None:
        raise ValueError('独立诊断报告只用于显式病例筛选')
    if config.get('input_source',{}).get('path'):
        from ...data.input_binding import bind_prepared_source
        prepared = bind_prepared_source(prepared,config['input_source']['path'],case_ids=names)
    with model_storage_lease(config,selected_prepared(prepared,names),stage),cache_lease(config,prepared):
        result = dict(stages=[run(config,prepared,current,case_ids=case_ids) for current in stages],
                      models_loaded=0,gpus_requested=0,partial=case_ids is not None)
        if report is not None:
            write_json(report,result)
        return result


def complete(config,prepared,stage,result):
    settings = cache_options(config.get('prepared_cache',{}))
    finished = result['update']==config['updates'] or result.get('reason')=='early_stopping'
    if stage=='local' and finished and settings['cleanup_after_training']:
        from .cache import cleanup
        record = cleanup(config,prepared)
        write_json(Path(config['run_dir'])/stage/'prepared-cleanup.json',record)
        event(Path(config['run_dir'])/stage,'q3_prepared_cleanup',**record)
        return record
    return dict(retained=True,reason='pipeline_pending_or_interrupted')


def release_cpu_capacity(session):
    # 2026-12-02｜GPT-6｜代码助手2｜释放病例引用后通过公共重规划归还本任务空闲额度。
    if session.applied_demand.gpu_count:
        raise ValueError('CPU准备额度归还不能改变GPU作业')
    gc.collect()
    before = session.capacity
    demand = replace(session.applied_demand,fixed_bytes=psutil.Process().memory_info().rss+64*2**20)
    session.replan(demand,safe_boundary=SafeBoundary('before_case'))
    torch.set_num_threads(max(1,session.allocation.cpu_threads))
    event(session.request.run_dir,'q3_cpu_capacity_released',previous_bytes=before,
        memory_bytes=session.capacity,released_bytes=max(0,before-session.capacity))


def run(config,prepared,stage,*,case_ids=None):
    from ..execution import execution_config
    from ..workflow import stage_case_names,selected_prepared
    from ..offline import validate_model_storage
    config = preparation_config(config)
    permitted = stage_case_names(config,prepared,stage)
    names = selected_cases(config,prepared,stage,case_ids)
    if config.get('input_source',{}).get('path'):
        from ...data.input_binding import bind_prepared_source
        prepared = bind_prepared_source(prepared,config['input_source']['path'],case_ids=names)
    validate_model_storage(config,selected_prepared(prepared,names))
    source = resolve_preprocessed(prepared['storage']['root'],dataset=prepared['dataset'],case_ids=names,storage=prepared['storage'])
    # 仅独立准备队列按工作量排序；names及训练随机序列保持原样。
    order = sorted(names,key=lambda name:(-math.prod(source.cases[name]['shape_czyx']),name))
    common = execution_config(config)
    common['resources'] = dict(common['resources'],device='cpu',gpu_count=0,gpu_ids=None,min_gpus=None,
        cpu_processes=1,max_wait=common['resources']['host_max_wait'])
    log = Path(config['run_dir'])/'cpu-prepare'
    demand = ResourceDemand(fixed_bytes=psutil.Process().memory_info().rss+64*2**20,
        cpu_slots=max(1,config['threads']),allow_partial_cpu=True)
    request = RuntimeRequest(str(Path(config['run_dir']).resolve())+':cpu-prepare','cpu-prepare',
        Path(common['work_root'])/'resources',log,common['resources'],demand)
    before = torch.get_num_threads()
    result = dict(stage=stage,cases=[],device='cpu',models_loaded=0,gpus_requested=0,
        partial=case_ids is not None,selected_case_ids=list(names),original_case_count=len(permitted))
    began = perf_counter()
    rows,native = case_rows(prepared),native_labels(prepared)
    references = overrides(config['localizer']) if stage=='localizer' else {}
    if references.keys()-set(permitted):
        raise ValueError('CPU准备的L1参考超出当前训练及验证分组')
    cache = Q3TrainingCache(config,prepared,stage)
    try:
        from contextlib import ExitStack
        from .check import cpu_session
        session_context = cpu_session(config,request) if config.get('q3_check') is not None else ResourceSession(request)
        with session_context as session,AGuard(session.handle) as guard,ExitStack() as retained:
            retained.callback(cache.clear)
            guard.config = dict(common,run_dir=str(log))
            cache.pool_cache.guard = cache.cache.guard = guard
            torch.set_num_threads(max(1,session.allocation.cpu_threads))
            for name in order:
                start = perf_counter()
                entry = source.open(name,with_label=stage=='localizer',with_locations=False)
                open_seconds = perf_counter()-start
                shape = tuple(entry['image'].shape[1:])
                planned = preparation_case_plan(shape,config['localizer'],stage)
                voxels,cells = planned['source_voxels'],planned['pooled_voxels']
                began_pool = perf_counter()
                with guard.admit(planned['image_admission_bytes'],label='q3_cpu_prepared_image') as ready:
                    if ready is None:
                        raise InterruptedError('Q3 CPU准备已取消')
                    value = cache.pool_cache.get(entry,lambda:pooled(entry,config,guard,stage),planned['image_cache_reserve_bytes'])
                    del value
                pool_seconds = perf_counter()-began_pool
                payloads = dict(image=cache.pool_cache.last_observation)
                target_seconds = None
                if stage=='localizer':
                    began_target = perf_counter()
                    labels = CanonicalLabelArray(entry['label'],entry['unknown_classes'],native)
                    entry = dict(entry,label=labels,unknown_classes=labels.unknown_classes)
                    with guard.admit(planned['target_admission_bytes'],label='q3_cpu_prepared_target'):
                        value = cache.cache.get(entry,lambda:targets(entry,rows[name],config,guard,stage,references),planned['target_cache_reserve_bytes'])
                        del value
                    target_seconds = perf_counter()-began_target
                    payloads['targets'] = cache.cache.last_observation
                elapsed = perf_counter()-start
                with session.condition:
                    observed = dict(sampled_task_peak_rss_bytes=session.state['peak_task_rss'],
                        sampled_task_rss_bytes=session.state['task_rss'],capacity_bytes=session.state['capacity'],
                        allocated_cpu_slots=session.state['cpu_slots'])
                row = dict(case_id=name,seconds=elapsed,shape_zyx=list(shape),source_voxels=voxels,
                    pooled_voxels=cells,voxels_per_second=voxels/max(elapsed,1e-9),
                    open_seconds=open_seconds,pool_seconds=pool_seconds,target_seconds=target_seconds,
                    cache=payloads,process_rss_bytes=psutil.Process().memory_info().rss,
                    torch_threads=torch.get_num_threads(),**observed)
                result['cases'].append(row)
                event(log,'q3_cpu_case_prepared',stage=stage,partial=result['partial'],
                    completed=len(result['cases']),total=len(order),**row)
                del entry
                release_cpu_capacity(session)
    finally:
        torch.set_num_threads(before)
    result['seconds'] = perf_counter()-began
    if case_ids is None:
        write_json(log/(stage+'.json'),result)
    return result
