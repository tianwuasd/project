# 2026-11-30｜GPT-6｜代码助手2｜GPU准入前的纯CPU准备与压缩缓存复用。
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
from .l1.inputs import pooled,targets,grid


def enabled(config,stage):
    return (config.get('localizer',{}).get('mode')=='landmark_l1' and stage in ('localizer','local') and
            cache_options(config.get('prepared_cache',{}))['enabled'])


def prepare(config,prepared_path,stage):
    from ..workflow import load_prepared,stage_case_names,selected_prepared
    from ..offline import model_storage_lease
    from .cache import cache_lease
    stages = ('localizer','local') if stage=='all' else (stage,)
    if not all(enabled(config,current) for current in stages):
        raise ValueError('独立准备仅支持启用压缩准备的Q3-A L1')
    prepared = load_prepared(prepared_path)
    names = list(dict.fromkeys(name for current in stages for name in stage_case_names(config,prepared,current)))
    if config.get('input_source',{}).get('path'):
        from ...data.input_binding import bind_prepared_source
        prepared = bind_prepared_source(prepared,config['input_source']['path'],case_ids=names)
    with model_storage_lease(config,selected_prepared(prepared,names),stage),cache_lease(config,prepared):
        return dict(stages=[run(config,prepared,current) for current in stages],models_loaded=0,gpus_requested=0)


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


def run(config,prepared,stage):
    from ..execution import execution_config
    from ..workflow import stage_case_names,selected_prepared
    from ..offline import validate_model_storage
    names = stage_case_names(config,prepared,stage)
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
    result = dict(stage=stage,cases=[],device='cpu',models_loaded=0,gpus_requested=0)
    began = perf_counter()
    rows,native = case_rows(prepared),native_labels(prepared)
    references = overrides(config['localizer']) if stage=='localizer' else {}
    if references.keys()-set(names):
        raise ValueError('CPU准备的L1参考超出当前训练及验证分组')
    cache = Q3TrainingCache(config,prepared,stage)
    try:
        with ResourceSession(request) as session,AGuard(session.handle) as guard:
            guard.config = dict(common,run_dir=str(log))
            cache.pool_cache.guard = cache.cache.guard = guard
            torch.set_num_threads(max(1,session.allocation.cpu_threads))
            for name in order:
                start = perf_counter()
                entry = source.open(name,with_label=stage=='localizer',with_locations=False)
                cells = math.prod(grid(entry['image'].shape[1:]))
                with guard.admit(cells*8+16*2**20,label='q3_cpu_prepared_image') as ready:
                    if ready is None:
                        raise InterruptedError('Q3 CPU准备已取消')
                    value = cache.pool_cache.get(entry,lambda:pooled(entry,config,guard,stage),cells*8+2**20)
                    del value
                if stage=='localizer':
                    labels = CanonicalLabelArray(entry['label'],entry['unknown_classes'],native)
                    entry = dict(entry,label=labels,unknown_classes=labels.unknown_classes)
                    with guard.admit(cells*108+16*2**20,label='q3_cpu_prepared_target'):
                        value = cache.cache.get(entry,lambda:targets(entry,rows[name],config,guard,stage,references),cells*108+2**20)
                        del value
                row = dict(case_id=name,seconds=perf_counter()-start)
                result['cases'].append(row)
                event(log,'q3_cpu_case_prepared',stage=stage,completed=len(result['cases']),total=len(order),**row)
                del entry
                release_cpu_capacity(session)
    finally:
        torch.set_num_threads(before)
    result['seconds'] = perf_counter()-began
    write_json(log/(stage+'.json'),result)
    return result
