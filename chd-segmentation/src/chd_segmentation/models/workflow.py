from copy import deepcopy
from contextlib import nullcontext,ExitStack
from dataclasses import asdict
import json
import os
from pathlib import Path
import random
from time import perf_counter

from filelock import FileLock
import numpy as np
import psutil
import torch
import yaml

from ..artifacts.store import digest, file_digest, read_json, write_json
from ..data.dataset import CaseDataset
from ..preprocessing.prepare import load_prepared
from ..training.attempts import settle_attempts


def options(path,overrides=None):
    path = Path(path)
    content = path.read_text(encoding='utf-8')
    raw = json.loads(content) if path.suffix.lower()=='.json' else yaml.safe_load(content)
    if overrides:
        overrides = deepcopy(overrides)
        if 'epochs' in overrides and 'updates' not in overrides:
            raw['updates'] = None
        if 'updates' in overrides and 'epochs' not in overrides:
            raw['epochs'] = None
        if 'global_batch' in overrides:
            overrides['accumulation' if raw['model']=='q_route1' else 'batch'] = overrides.pop('global_batch')
        if 'execution' in overrides:
            raw['execution'] = {**raw.get('execution',{}),**overrides.pop('execution')}
        for key in ('early_stopping','input_source'):
            if key in overrides:
                raw[key] = {**raw.get(key,{}), **overrides.pop(key)}
        raw.update(overrides)
    defaults = dict(model=None, run_dir=None, device='cpu', precision='fp32', threads=2,
                    tf32=None, cudnn_benchmark=None,
                    seed=20261114, updates=None, accumulation=4, learning_rate=0.0002,
                    patch=128, local_size=128, frames=8, resolution=512,
                    pretrained=None, parents={}, groups=None, technical=False,
                    official_root=None, dependency_root=None, freeze_image_encoder=False,
                    max_candidates=24, warmup_updates=2000,method='M07',key_references=None,
                    validate_every=1000,batch=2,workers=15,epochs=None,gray_window=None,
                    work_root=None,execution={},logging=dict(heartbeat_seconds=15,case_details=True),
                    input_source={}, technical_roles={}, attempt_ledger=None, early_stopping={},
                    checkpoint_dir=None, updates_per_epoch=None, save_every_updates=250,
                    save_every_seconds=300.,distributed_backend=None,training_cache={},resume_budget=False,cpu_preparation={},
                    technical_update_limit=2)
    if isinstance(raw,dict) and 'q3' in raw:
        if 'resume_local_1to4' in raw:
            if raw['resume_local_1to4'] is not True:
                raise ValueError('四卡续训只接受显式 true')
            defaults['resume_local_1to4'] = True
        defaults['q3'] = None
        defaults['prepared_cache'] = {}
    if isinstance(raw,dict) and 'localizer' in raw:
        defaults['localizer'] = None
    if not isinstance(raw, dict) or set(raw)-set(defaults):
        raise ValueError('模型配置字段无效')
    config = {**defaults, **raw}
    if 'technical_update_limit' not in raw:
        config.pop('technical_update_limit')
    from ..training.attempts import diagnostic_limit
    update_limit = diagnostic_limit(config)
    if type(config['resume_budget']) is not bool:
        raise ValueError('resume_budget必须为布尔值')
    from .q_route1.training_cache import cache_options
    config['training_cache'] = cache_options(config['training_cache'])
    if config['training_cache'].get('sparse_local',False) and (
            config['model']!='q_route1' or 'q3' in config or
            config.get('localizer',{}).get('mode')=='landmark_l1'):
        raise ValueError('sparse_local仅适用于普通Q的局部训练准备')
    from .q_route1.preparation import preparation_options
    config['cpu_preparation'] = preparation_options(config['cpu_preparation'])
    if config['technical'] and config['updates'] is None:
        config['updates'] = update_limit
    from ..training.stopping import selection_options
    config['early_stopping'] = selection_options(config['early_stopping'], config['model'])
    if isinstance(config['logging'],dict):
        config['logging'] = {**defaults['logging'],**config['logging']}
    if config['model']=='medsam2':
        if 'learning_rate' not in raw:
            config['learning_rate'] = .00005
        if 'seed' not in raw:
            config['seed'] = 123
    if config['model'] not in ('medsam2', 'q_route1') or not config['run_dir']:
        raise ValueError('必须指定模型与独立运行目录')
    if config['distributed_backend'] not in (None,'gloo','nccl') or (
            config['model']!='medsam2' and 'q3' not in config and config['distributed_backend'] is not None):
        raise ValueError('MedSAM2与Q3可显式选择gloo或nccl；普通Q保持现有后端策略')
    for key in ('updates', 'accumulation', 'threads', 'patch', 'local_size', 'frames', 'resolution', 'max_candidates'):
        if key == 'updates' and config[key] is None:
            continue
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError('模型配置需要正整数：'+key)
    if config['precision'] not in ('fp32','bf16'):
        raise ValueError('模型精度必须是fp32或bf16')
    for key in ('tf32','cudnn_benchmark'):
        if config[key] is not None and type(config[key]) is not bool:
            raise ValueError('CUDA数值策略需要显式布尔值或历史缺省：'+key)
        if config[key] is not None and ('q3' not in config or config['technical'] or
                                       torch.device(config['device']).type != 'cuda'):
            raise ValueError('显式CUDA数值策略仅适用于正式Q3 CUDA任务')
    if config['technical'] and (config['updates'] > update_limit or config['accumulation'] > 4):
        raise ValueError(f'技术验证限定每阶段最多{update_limit}次更新、每次最多四个输入')
    if not config['technical'] and (config['patch'] != 128 or config['local_size'] != 128) and config['model']=='q_route1':
        raise ValueError('Q正式任务固定128读取尺寸')
    if config['model']=='medsam2' and config['resolution'] != 512:
        raise ValueError('MedSAM2当前配方固定官方512分辨率')
    if config['model']=='medsam2' and (type(config['batch']) is not int or config['batch']<1 or
        type(config['workers']) is not int or config['workers']<0 or config['epochs'] is not None and
        (type(config['epochs']) is not int or config['epochs']<1)):
        raise ValueError('MedSAM2的batch、worker和epoch数量无效')
    if config['max_candidates'] > 24:
        raise ValueError('Q候选数量上限为24')
    if config['model']=='q_route1' and config['method'] not in ('M02','M07'):
        raise ValueError('Q统一训练入口支持M02同监督对照及M07完整求解')
    if config['model']=='q_route1' and not config['technical'] and config['accumulation']!=4:
        raise ValueError('Q正式训练每次更新需要四次梯度累积')
    if type(config['validate_every']) is not int or config['validate_every']<1:
        raise ValueError('验证间隔必须为正整数')
    if not np.isfinite(config['learning_rate']) or config['learning_rate'] <= 0:
        raise ValueError('学习率必须为有限正数')
    logging = config['logging']
    if not isinstance(logging,dict) or set(logging)!= {'heartbeat_seconds','case_details'} or \
            type(logging['heartbeat_seconds']) not in (int,float) or not np.isfinite(logging['heartbeat_seconds']) or \
            logging['heartbeat_seconds']<0 or type(logging['case_details']) is not bool:
        raise ValueError('模型日志心跳需要有限非负秒数，病例细节开关需要布尔值')
    root = Path(path).resolve().parent
    for key in ('run_dir','pretrained','groups','official_root','dependency_root','key_references','work_root',
                'attempt_ledger','checkpoint_dir'):
        if config[key] is not None:
            config[key] = str((root/Path(config[key])).resolve())
    config['parents'] = {key:str((root/Path(value)).resolve()) for key,value in config['parents'].items()}
    if 'q3' in config:
        from .q3.config import configure
        configure(config,root)
        from .q3.cache import cache_options
        config['prepared_cache'] = cache_options(config['prepared_cache'])
        if config['prepared_cache']['root'] is not None:
            config['prepared_cache']['root'] = str((root/config['prepared_cache']['root']).resolve())
    # 2026-11-29｜GPT-6｜代码助手2｜L1限定Q-3-A科学模式。
    if 'localizer' in config:
        if config['localizer']=={'mode':'legacy'}:
            config.pop('localizer')
        else:
            if config.get('q3',{}).get('route')!='Q3-A':
                raise ValueError('L1定位器本轮仅供Q-3-A使用')
            from .q3.l1.config import configure as configure_l1
            config['localizer'] = configure_l1(config['localizer'],root)
            if config['local_size']!=128 or config['max_candidates']<12:
                raise ValueError('L1局部网络固定128³，扩大视野通过坐标映射处理')
    if not isinstance(config['input_source'],dict):
        raise ValueError('input_source必须为来源配置对象')
    if config['input_source'].get('path') is not None:
        config['input_source'] = dict(config['input_source'],path=str((root/Path(config['input_source']['path'])).resolve()))
    from .execution import execution_config
    execution_config(config)
    return config


def resources(config):
    torch.set_num_threads(config['threads'])
    device = torch.device(config['device'])
    if device.type not in ('cpu','cuda'):
        raise ValueError('模型仅支持显式CPU或CUDA设备')
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('请求的CUDA设备不可用')
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    if config['precision']=='bf16' and (device.type!='cuda' or not torch.cuda.is_bf16_supported()):
        raise ValueError('BF16需要支持该精度的CUDA设备')
    return device


def adapter(config, prepared, stage, initialize=True, parent_states=None):
    if 'q3' in config:
        if stage=='local' and config['q3']['local_mode']=='region_refinement':
            from .q3.refinement_adapter import RefinementAdapter
            return RefinementAdapter(config,prepared,stage,initialize,parent_states)
        if config.get('localizer',{}).get('mode')=='landmark_l1':
            from .q3.l1.adapter import LandmarkAdapter
            return LandmarkAdapter(config,prepared,stage,initialize,parent_states)
        from .q3.adapter import DenseAdapter
        return DenseAdapter(config,prepared,stage,initialize,parent_states)
    if config['model']=='q_route1':
        from .q_route1.adapter import QAdapter
        return QAdapter(config,prepared,stage,initialize=initialize,parent_states=parent_states)
    from .medsam2.adapter import MedSAM2Adapter
    return MedSAM2Adapter(config,prepared,stage,initialize=initialize)


def source_identity(config):
    root = Path(__file__).resolve().parents[1]
    return {str(path.relative_to(root)):file_digest(path) for path in sorted(root.rglob('*.py'))}


def validated_q_groups(config,prepared):
    if not config['groups']:
        raise ValueError('Q正式训练需要显式A/B/C/D分组')
    groups = yaml.safe_load(Path(config['groups']).read_text(encoding='utf-8'))
    if not isinstance(groups,dict) or set(groups)!=set('ABCD') or any(
            not isinstance(groups[key],list) or not groups[key] for key in groups):
        raise ValueError('Q分组必须包含非空A/B/C/D病例名单')
    rows = {row['case_id']:row for row in prepared['manifest']['cases']}
    frozen = prepared['manifest'].get('split_source',{}).get('format')=='q1282' or any('q_group' in row for row in rows.values())
    unit = prepared['manifest'].get('split_source',{}).get('unit',
        'case' if prepared['dataset']=='imagechd' else 'patient')
    if unit not in ('case','patient') or frozen and unit != 'patient':
        raise ValueError('Q划分单位无效或与1282冻结患者协议不符')
    seen_patients,seen_cases = set(),set()
    for role in 'ABCD':
        names = groups[role]
        if any(not isinstance(name,str) for name in names) or len(set(names))!=len(names) or \
                not set(names)<=rows.keys() or seen_cases & set(names):
            raise ValueError('Q分组病例重复、重叠或未登记')
        patients = {rows[name].get('patient') for name in names} if unit=='patient' else set()
        if unit=='patient' and (seen_patients & patients or not all(patients)):
            raise ValueError('Q患者分组重叠或缺少患者身份')
        seen_cases.update(names)
        seen_patients.update(patients)
    if 'q3' in config:
        if prepared['dataset']=='chd1282' and (not frozen or unit!='patient' or
                [len(groups[k]) for k in 'ABCD']!=[393,197,128,456] or len(seen_patients)!=1174):
            raise ValueError('方案A正式使用冻结的1174位患者及A/B/C/D四组名单')
        if prepared['dataset'] not in ('chd1282','imagechd'):
            raise ValueError('方案A的数据集无效')
        hashes = {}
        for key,names in groups.items():
            for name in names:
                sha = rows[name].get('sha256',{}).get('image')
                if sha and sha in hashes and hashes[sha]!=key:
                    raise ValueError('相同影像跨越冻结患者组')
                if sha:
                    hashes[sha] = key
    if frozen:
        expected = {key:set() for key in 'ABCD'}
        source_roles = dict(A={'train'},B={'train'},C={'development'},
                            D={'source_test','target_primary','target_secondary'})
        for name,row in rows.items():
            if 'q3' in config and name not in seen_cases and not row.get('roles') and row.get('patient') in seen_patients:
                continue
            group = row.get('q_group')
            if group not in expected or row.get('source_role') not in source_roles[group]:
                raise ValueError('Q1282准备描述缺少冻结组别或来源角色')
            expected[group].add(name)
        if any(set(groups[key])!=expected[key] for key in 'ABCD'):
            raise ValueError('Q1282外部分组与准备描述的冻结名单不一致')
    return groups


def training_names(config, prepared, stage):
    if config['technical']:
        if prepared['scope']!='technical' or len(prepared['manifest']['cases'])>2:
            raise ValueError('技术验证必须使用最多两例的技术准备描述')
        from .roles import technical_names
        return technical_names(config.get('technical_roles', {}), stage, 'train',
                               [row['case_id'] for row in prepared['manifest']['cases']])
    if prepared['scope']!='formal':
        raise ValueError('正式模型训练需要正式准备描述')
    if config['model']=='q_route1':
        groups = validated_q_groups(config,prepared)
        return groups['B' if stage=='local' else 'A']
    names = [row['case_id'] for row in prepared['manifest']['cases'] if 'train' in row['roles']]
    if not names:
        raise ValueError('没有训练病例')
    return names


def dataset_for(prepared, with_label, resources=None, log_dir=None, logging=None):
    if resources is None:
        resources = dict(reserve_ram_bytes=4*2**30,cache_bytes=512*2**20)
    return CaseDataset(prepared,resources,with_label=with_label,log_dir=log_dir,logging=logging)


def selected_prepared(prepared, names):
    names = set(names)
    rows = prepared['manifest']['cases']
    if not names or not names <= {row['case_id'] for row in rows}:
        raise ValueError('当前消费名单不属于实验描述')
    return dict(prepared,manifest=dict(prepared['manifest'],cases=[row for row in rows if row['case_id'] in names]))


def stage_case_names(config, prepared, stage):
    names = training_names(config,prepared,stage)
    if config['technical']:
        from .roles import technical_names
        validation = technical_names(config['technical_roles'],stage,'validation',
            [row['case_id'] for row in prepared['manifest']['cases']])
    elif config['model']=='q_route1':
        validation = validated_q_groups(config,prepared)['C']
    else:
        validation = [row['case_id'] for row in prepared['manifest']['cases'] if 'validation' in row['roles']]
    if not validation:
        raise ValueError('训练选模需要独立验证病例')
    return list(dict.fromkeys(names+validation))


def load_state(path):
    state = torch.load(path,map_location='cpu',weights_only=False)
    # 2026-12-14｜先心代码助手1-2｜隔离旧诊断产物，保留正式训练来源检查。
    if (state.get('q3_check') is not None or state.get('config',{}).get('q3_check') is not None
            or state.get('scope') in ('q3_diagnostic','q3_cpu_preparation')):
        raise ValueError('普通任务禁止加载历史诊断检查点')
    return state


def save_state(path, state):
    pending = path.with_suffix('.pending')
    with pending.open('wb') as stream:
        torch.save(state,stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending,path)


def save_training_latest(root, state, previous, payload):
    # 2026-12-16｜先心代码助手1-2｜先原子提交完整状态，再更新可从状态恢复的进程布局。
    migrate = state['config'].get('resume_local_1to4',False)
    if migrate:
        state['local_migration'] = previous.get('local_migration',dict(
            update=previous['update'],from_layout=[4],to_layout=[1]*4,validation=[1000,250],
            sampling='global-ordered-four-v1',frozen_source='cuda:0'))
    save_state(root/'latest.pt',state)
    if migrate and payload['saved_topology']['world']==1:
        from .q3.continuation import FOUR
        write_json(root/'execution-topology.json',FOUR)
        payload['saved_topology'] = FOUR


def model_identity(config,prepared,stage,initialization_sha256=None,code=None):
    scientific = {key:value for key,value in config.items() if key not in
                  ('run_dir','threads','dependency_root','official_root','execution','work_root','device','logging','distributed_backend','prepared_cache')}
    if 'sparse_local' in scientific.get('training_cache',{}):
        scientific['training_cache'] = {k:v for k,v in scientific['training_cache'].items() if k!='sparse_local'}
    for key in ('tf32','cudnn_benchmark'):
        if scientific.get(key) is None:
            scientific.pop(key,None)
    return digest(dict(config=scientific, dataset=prepared['dataset'], stage=stage))


def checked_identity(config,prepared,stage,initialization_sha256=None,previous=None):
    return previous if previous is not None else model_identity(config,prepared,stage)


def initialization_digest(config,previous=None):
    # 历史摘要仅作为来源记录；实际初始化直接由框架读取配置路径。
    return previous


def train(config, prepared_path, stage, resume=False, stop_after=None):
    if config.get('q3',{}).get('local_mode')=='region_refinement' and (
            stage!='local' or config['q3']['refinement_arm']!='geometry'):
        raise ValueError('区域纠错仅训练 local，其他对照只用于固定检查点预测')
    from ..training.stopping import resolve_budget
    config = dict(config, **resolve_budget(config, config['model'], stage))
    config.pop('unit', None)
    migrate = config.get('resume_local_1to4',False)
    if migrate and (not resume or stage!='local'):
        raise ValueError('四卡迁移仅允许 local --resume')
    from ..training.attempts import diagnostic_budget
    diagnostic = diagnostic_budget(config, stage)
    if config['model']=='medsam2':
        from .medsam2.official import train_official
        return train_official(config,prepared_path,stage,resume,stop_after)
    from .execution import admitted,run_workers
    from .offline import model_storage_lease
    prepared = load_prepared(prepared_path)
    training_names(config,prepared,stage)
    consumed = stage_case_names(config,prepared,stage)
    if config.get('input_source',{}).get('path'):
        from ..data.input_binding import bind_prepared_source
        prepared = bind_prepared_source(prepared,config['input_source']['path'],case_ids=consumed)
    root = Path(config['run_dir'])/stage
    if root.resolve().is_relative_to(Path(prepared['manifest']['data_root']).resolve()):
        raise ValueError('训练输出不能位于原始数据目录内')
    if stop_after is not None and not 1<=stop_after<=config['updates']:
        raise ValueError('stop-after超出预算')
    root.parent.mkdir(parents=True,exist_ok=True)
    cache_context = nullcontext()
    preparing = False
    if config.get('localizer',{}).get('mode')=='landmark_l1':
        from .q3.prepare import enabled as prepare_enabled
        preparing = prepare_enabled(config,stage)
    if preparing:
        from .q3.cache import cache_lease
        cache_context = cache_lease(config,prepared)
    with FileLock(root.parent/(stage+'.lock'),timeout=0), model_storage_lease(config,selected_prepared(prepared,consumed),stage),cache_context:
        saved_topology = read_json(root/'execution-topology.json') if resume else None
        topology = saved_topology
        if migrate:
            from .q3.continuation import target_topology
            topology = target_topology(config,stage,saved_topology)
        if not resume:
            from .startup import check_start
            check_start(root,config['model'],prepared['identity'],stage)
        if resume and not (root/'latest.pt').is_file():
            raise FileNotFoundError('阶段缺少完整检查点')
        if preparing:
            from .q3.prepare import run as prepare_cpu
            for current in (('localizer','local') if stage=='localizer' else (stage,)):
                prepare_cpu(config,prepared,current)
        with admitted(config,prepared,stage,topology) as (common,allocation):
            result = run_workers(dict(config=config,prepared=prepared,stage=stage,
                resume=resume,stop_after=stop_after,diagnostic_budget=diagnostic,saved_topology=saved_topology),common,allocation)
        if preparing:
            from .q3.prepare import complete
            result['prepared_cleanup'] = complete(config,prepared,stage,result)
        if config['model']=='q_route1' and stage=='local' and 'q3' not in config and not preparing:
            from .q_route1.cache_lifecycle import complete
            result['prepared_cleanup'] = complete(config,stage,result)
            write_json(root/'summary.json',result)
        return result


@settle_attempts
def _train_q_rank(payload,rank,common,allocation,gate,device,memory):
    with ExitStack() as cleanup:
        return _train_q_body(payload,rank,common,allocation,gate,device,memory,cleanup)


def _train_q_body(payload,rank,common,allocation,gate,device,memory,cleanup):
    from .execution import all_states,synchronize_gradients,pressure,rank_measurement
    from ..observability.events import event
    from ..training.resources import record_peaks
    config,prepared,stage = payload['config'],payload['prepared'],payload['stage']
    resume,stop_after = payload['resume'],payload['stop_after']
    started = perf_counter()
    names = training_names(config,prepared,stage)
    root = Path(config['run_dir'])/stage
    seed = config['seed']
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(np.random.SeedSequence([seed,rank]))
    previous = load_state(root/'latest.pt') if resume else None
    diagnostic = payload.get('diagnostic_budget')
    if previous is not None and previous.get('diagnostic_budget') != diagnostic:
        raise ValueError('恢复的独立诊断台账或累计更新预算不同')
    q3_local = 'q3' in config and stage=='local'
    migrate = config.get('resume_local_1to4',False)
    if 'q3' in config:
        from .q3.config import checkpoint_contract
        q3_contract = checkpoint_contract(config,prepared,stage)
        if previous is not None and previous.get('q3_contract')!=q3_contract:
            raise ValueError('方案A续跑的父权重、科学合同或独立参考发生变化')
    if previous:
        if (previous['stage']!=stage or previous['config']['model']!=config['model'] or
            previous['prepared']['dataset']!=prepared['dataset'] or previous['scope']!=prepared['scope'] or
            previous['prepared']['dataset_json']!=prepared['dataset_json'] or previous['training_cases']!=names):
            raise ValueError('Q恢复的模型阶段、数据集类别或当前训练名单不同')
        from ..training.checkpoint import require_resume_device
        require_resume_device(previous['config']['device'],device)
    initial_sha = initialization_digest(config,previous['initialization_sha256'] if previous else None)
    source_changed = False
    if previous is not None:
        from .contracts import require_resume_contract
        source_changed = require_resume_contract(previous['config'],previous['prepared'],config,prepared,stage)
        if 'q3' in config and source_changed:
            raise ValueError('方案A续跑需要相同的离线数据版本、采样几何和输入配方')
        if migrate:
            from .q3.continuation import resume_rank
            local_state = resume_rank(previous,rank,device,payload['saved_topology'],config)
    bundle = adapter(dict(config,device=str(device),seed=seed+rank),prepared,stage,initialize=not resume,
        parent_states=previous.get('parent_models') if previous else None)
    if 'q3' in config:
        cleanup.callback(bundle.clear_frozen)
    if migrate:
        frozen = bundle.q3_cache.frozen_cache
        frozen.identity = dict(frozen.identity,device='cuda:0')
        frozen.reuse_only = True
    bundle.training_guard = memory
    model = bundle.model.to(device)
    if diagnostic is not None and any(parameter.dtype != torch.float32 for parameter in model.parameters()):
        raise ValueError('独立诊断的实际模型参数必须全部为FP32')
    if 'q3' in config:
        bundle.guard = memory
    model.train()
    optimizer = bundle.optimizer()
    identity = checked_identity(config,prepared,stage,initial_sha,previous['identity'] if previous else None)
    from .supply import AdmittedCases
    dataset = AdmittedCases(selected_prepared(prepared,stage_case_names(config,prepared,stage)),dict(reserve_ram_bytes=common['resources']['reserve_ram_bytes'],
        cache_bytes=allocation['supply']['cache_bytes'][rank]),with_label=True,
        log_dir=root,logging=config['logging'],rank=rank,gate=gate,device=device)
    from ..observability.progress import Progress
    from ..observability.events import event
    feedback = Progress(dict(common,run_dir=str(root)),'train',total=config['updates'],unit='updates') if rank==0 else None
    if rank==0:
        feedback.update(done=previous['update'] if previous else 0,phase='准备候选',
            epoch=(previous['update'] if previous else 0)//config['updates_per_epoch']+1)
        feedback.snapshot(force=True)
        event(root,'model_candidates_started',stage=stage,cases=len(names))
    candidates_started = perf_counter()
    if 'q3' in config:
        gate.start(rank,'q-candidates',[0]*allocation['world'],device)
        bundle.prepare_training(dataset,names)
        gate.finish(rank,'q-candidates',device)
    else:
        from .q_route1.preparation import prepare_candidates
        resume_records = (previous['rank_states'][rank]['extra']['sampler']['identity']
            if previous is not None and stage=='local' and not source_changed else None)
        prepare_candidates(bundle,dataset,names,rank,allocation['world'],gate,device,resume_records=resume_records)
    if rank==0:
        event(root,'model_candidates_completed',stage=stage,seconds=perf_counter()-candidates_started)
    update,history,best = 0,[],None
    selection = None
    from ..training.stopping import selection_options, update_selection
    stopping = selection_options(config.get('early_stopping', {}), config['model'])
    restored = False
    if resume:
        state = previous
        if state['identity']!=identity:
            raise ValueError('恢复的配置、数据、源码或上游身份不同')
        model.load_state_dict(state['model'],strict=True)
        optimizer.load_state_dict(state['optimizer'])
        from ..training.checkpoint import verify_optimizer_device
        verify_optimizer_device(optimizer)
        if not migrate:
            if len(state['rank_states'])!=allocation['world'] or state['batch_layout']!=allocation['shares']:
                raise ValueError('Q恢复需要相同进程数量与批量份额')
            local_state = state['rank_states'][rank]
        bundle.restore_resource(local_state.get('resource_mode'))
        torch.set_rng_state(local_state['torch_rng'])
        random.setstate(local_state['python_rng'])
        np.random.set_state(local_state['numpy_rng'])
        rng.bit_generator.state = local_state['data_rng']
        if device.type=='cuda':
            torch.cuda.set_rng_state(local_state['cuda_rng'],device)
        if not source_changed:
            bundle.restore_extra(local_state['extra'])
        from ..training.checkpoint import tensors_equal
        restored = (torch.equal(torch.get_rng_state(),local_state['torch_rng']) and
            random.getstate()==local_state['python_rng'] and
            np.random.get_state()[0]==local_state['numpy_rng'][0] and
            np.array_equal(np.random.get_state()[1],local_state['numpy_rng'][1]) and
            np.random.get_state()[2:]==local_state['numpy_rng'][2:] and
            (device.type!='cuda' or torch.equal(torch.cuda.get_rng_state(device),local_state['cuda_rng'])) and
            (source_changed or tensors_equal(bundle.extra_state(),local_state['extra'])) and
            rng.bit_generator.state==local_state['data_rng'])
        if config['technical']:
            restored = restored and tensors_equal(model.state_dict(),state['model']) and tensors_equal(optimizer.state_dict(),state['optimizer'])
        if not restored:
            raise ValueError('Q模型、优化器或逐进程随机状态未完整恢复')
        if source_changed:
            restored = False
        update,history,best = state['update'],state['history'],state['best']
        if source_changed:
            best = None
        selection = None if source_changed else state.get('selection')
    reason = None
    saved_at = perf_counter()
    peak_vram = 0
    vram_complete = True
    replicas_equal = None
    resumed_update = update
    empty_batches = previous.get('q3_empty_batches',0) if previous and 'q3' in config else 0
    if type(empty_batches) is not int or empty_batches<0:
        raise ValueError('检查点连续空批次数无效')
    if rank == 0:
        feedback.update(done=update, new=0, step=update,phase='训练更新')
        feedback.snapshot(force=True)
    attempt = previous.get('attempt') if previous else None

    def validation_cases():
        if config['technical']:
            from .roles import technical_names
            validation = technical_names(config['technical_roles'],stage,'validation',names+[
                row['case_id'] for row in prepared['manifest']['cases']])
        else:
            validation = validated_q_groups(config,prepared)['C']
        if not validation:
            raise ValueError('训练选模需要独立验证病例')
        return validation

    def capture_checkpoint(pending_validation=None):
        local = dict(torch_rng=torch.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),
            data_rng=rng.bit_generator.state,cuda_rng=torch.cuda.get_rng_state(device) if device.type=='cuda' else None,
            extra=bundle.extra_state(),resource_mode=bundle.resource_state())
        gate.ready.wait(rank,f'q-checkpoint-state:{update}',device)
        captured = dict(identity=identity,model=model.state_dict(),optimizer=optimizer.state_dict(),rank_states=all_states(local),
            batch_layout=allocation['shares'],update=update,history=history,config=config,prepared_identity=prepared['identity'],
            stage=stage,selection_source_changed=source_changed,spec=bundle.spec,training_cases=names,scope=prepared['scope'],
            best=best,selection=selection,attempt=attempt,prepared=prepared,initialization_sha256=initial_sha)
        if previous is not None and config.get('resume_budget'):
            captured['budget_migration'] = dict(previous_updates=previous['config']['updates'],
                requested_updates=config['updates'],resumed_update=previous['update'],
                epochs=config['epochs'],updates_per_epoch=config['updates_per_epoch'])
        if 'q3' in config:
            captured.update(q3_contract=q3_contract,q3_empty_batches=empty_batches,pending_validation=pending_validation)
        if stage=='local':
            captured['parent_models'] = bundle.parent_models
        if diagnostic is not None:
            captured['diagnostic_budget'] = diagnostic
        return captured

    def save_latest(state):
        save_training_latest(root,state,previous,payload)

    def validate_update(validation):
        nonlocal selection,best
        model.eval()
        began = perf_counter()
        if rank==0:
            feedback.update(phase='独立验证')
            feedback.snapshot(force=True)
            event(root,'model_validation_started',stage=stage,update=update,cases=len(validation))
        if 'q3' in config:
            assignments = [validation[r::allocation['world']] for r in range(allocation['world'])]
            gate.start(rank,f'q-validation:{update}',[len(names) for names in assignments],device)
            dataset.mode,dataset.position = 'validation',0
            with torch.no_grad():
                records = bundle.validation_records(dataset,assignments[rank])
            gate.finish(rank,f'q-validation:{update}',device)
            gathered = all_states(records)
            merged = {}
            for assigned, records in zip(assignments,gathered):
                if set(records) != set(assigned) or set(merged) & set(records):
                    raise ValueError('多进程验证病例缺失、重复或分片不同')
                merged.update(records)
            value = bundle.validation_result({name:merged[name] for name in validation})
            if q3_local and config['q3']['local_mode']=='region_refinement':
                history[-1]['region_selection'] = bundle.selection_report
        else:
            from .q_route1.validation_runtime import validate_parallel
            value = validate_parallel(bundle,dataset,validation,rank,common,allocation,gate,device,memory,update)
        model.train()
        improved = False
        if value is not None:
            selection = update_selection(selection,value,update,stopping)
            improved,best = selection['improved'],selection['best']
        history[-1]['validation_loss'] = value
        if rank==0:
            event(root,'model_validation_completed',stage=stage,update=update,loss=value,seconds=perf_counter()-began)
        return improved

    def q3_training_batch():
        from .q3.training_replay import sample_counts,replay_fields
        with ExitStack() as cleanup:
            field_batch = []
            cleanup.callback(bundle.release_samples,field_batch)
            gate.start(rank,f'q-update:{update}',allocation['shares'],device)
            dataset.mode,dataset.position = 'training',0
            for micro in range(allocation['shares'][rank]):
                sample_started = perf_counter()
                stream = rng
                if migrate:
                    from .q3.continuation import sample_slot
                    stream, expected = sample_slot(rng,names,bundle.candidate_counts,rank)
                    bundle.sample_cursor += 3
                entry = bundle.sample(dataset,names,stream)
                with torch.autocast(device.type,dtype=torch.bfloat16,enabled=config['precision']=='bf16'):
                    field_batch.append(sample_counts(bundle,entry,stream))
                if migrate and stream.bit_generator.state!=expected:
                    raise ValueError('四卡病例或候选抽样游标发生偏移')
                del entry
                event(root,'model_sample_consumed',rank=rank,batch=update,position=micro,
                    seconds=perf_counter()-sample_started,cuda_completion_checked_at='batch_boundary')
            gate.finish(rank,f'q-update:{update}',device)
            communication_started = perf_counter()
            loss,denominators,elements,probe = replay_fields(bundle,dataset,field_batch,all_states,config,
                q3_local and config['technical'] and config['q3']['local_mode']!='region_refinement')
            return loss,denominators,elements,probe,communication_started

    pending_validation = previous.get('pending_validation') if previous and 'q3' in config else None
    if pending_validation is not None:
        validation = validation_cases()
        if pending_validation!={'update':update,'cases':validation} or not history or history[-1]['update']!=update:
            raise ValueError('待完成验证与已保存的更新或验证病例不同')
        improved = validate_update(validation)
        state = capture_checkpoint()
        if rank==0:
            save_latest(state)
            if improved:
                save_state(root/'best.pt',state)
            event(root,'model_pending_validation_completed',stage=stage,update=update,new_updates=0)
        gate.ready.wait(rank,f'q-pending-validation-written:{update}',device)
        saved_at = perf_counter()
        if selection and selection['stop']:
            reason = 'early_stopping'
    with torch.enable_grad():
        while update < (config['updates'] if stop_after is None else stop_after):
            if reason=='early_stopping':
                break
            if 'q3' in config and empty_batches>=config['q3']['max_empty_batches']:
                reason = 'no_supervised_fields'
                break
            mark = perf_counter()
            from ..training.attempts import claim_attempt, remaining_attempts
            remaining = remaining_attempts(config, stage) if rank == 0 else None
            remaining = all_states(remaining)[0]
            if config['technical'] and remaining == 0:
                reason = 'attempt_limit'
                break
            attempt = claim_attempt(config, stage) if rank == 0 else None
            attempt = all_states(attempt)[0]
            optimizer.zero_grad(set_to_none=True)
            if pressure(common,device,gate.ready,rank,f'q-update:{update}',memory,release=dataset.clear,
                        check_vram=stage!='localizer'):
                reason = 'resource_pressure'
                break
            bundle.schedule(optimizer,update)
            loss_sum = 0.
            if 'q3' not in config:
                from .q_route1.training_retry import accumulate
                loss_sum = accumulate(bundle,optimizer,dataset,names,rng,update,rank,allocation,
                                      gate,device,memory,common)
            else:
                loss_sum,denominators,elements,gradient_probe,communication_started = q3_training_batch()
            if 'q3' not in config:
                communication_started = perf_counter()
            if 'q3' in config:
                event(root,'q3_field_patients',rank=rank,update=update,patients=denominators,elements=elements,
                    segmentation_only_gradients=gradient_probe)
                if not any(denominators.values()):
                    empty_batches += 1
                    if rank==0:
                        from ..training.attempts import finish_attempt
                        finish_attempt(config,stage,attempt,'skipped')
                    reason = 'no_supervised_fields'
                    rank_states = all_states(dict(torch_rng=torch.get_rng_state(),python_rng=random.getstate(),
                        numpy_rng=np.random.get_state(),data_rng=rng.bit_generator.state,
                        cuda_rng=torch.cuda.get_rng_state(device) if device.type=='cuda' else None,extra=bundle.extra_state()))
                    if rank==0:
                        save_latest(dict(identity=identity,model=model.state_dict(),
                            optimizer=optimizer.state_dict(),rank_states=rank_states,batch_layout=allocation['shares'],
                            update=update,history=history,config=config,prepared_identity=prepared['identity'],stage=stage,
                            spec=bundle.spec,training_cases=names,scope=prepared['scope'],best=best,selection=selection,
                            attempt=attempt,prepared=prepared,initialization_sha256=initial_sha,parent_models=bundle.parent_models,
                            q3_contract=q3_contract,skipped_field_patients=denominators,q3_empty_batches=empty_batches))
                    gate.ready.wait(rank,f'q3-empty-checkpoint:{update}',device)
                    if (config['technical'] and remaining<=1) or empty_batches>=config['q3']['max_empty_batches']:
                        break
                    reason = None
                    continue
                empty_batches = 0
            synchronize_gradients(model)
            loss_sum = sum(all_states(loss_sum))
            if device.type=='cuda':
                torch.cuda.synchronize(device)
            if 'q3' in config:
                event(root,'model_gradient_communication',rank=rank,batch=update,
                    seconds=perf_counter()-communication_started,all_ranks_data_consumed=True)
            else:
                gate.ready.record('gradient_communication',rank,perf_counter()-communication_started)
            if q3_local and config['q3']['local_mode']=='region_refinement':
                # 单独裁剪，避免另一折或审核损失通过全局梯度范数改变专家更新。
                groups = [[p for name,p in model.named_parameters() if not name.startswith('region.experts.')],
                          *[list(expert.parameters()) for expert in model.region.experts]]
                norms = [torch.nn.utils.clip_grad_norm_(group,5.,error_if_nonfinite=True).to(device)
                         for group in groups]
                norm = torch.stack(norms).norm()
                model.region.calibrated.fill_(False)
            else:
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optimizer.step()
            if q3_local:
                from .q3.anatomy import FIELDS,SUPPORT_KEYS
                from .q3.space import VESSELS
                keys = ['field_'+k for k in FIELDS]+['visibility_'+k for k in VESSELS]
                model.anatomy.trained.add_(model.anatomy.trained.new_tensor([denominators[k] for k in keys]))
                model.anatomy.support_trained.add_(model.anatomy.support_trained.new_tensor([denominators[k] for k in SUPPORT_KEYS]))
                model.receiver_observations.add_(model.receiver_observations.new_tensor(
                    [denominators['receiver_'+name] for name in model.receiver_names]))
            if rank == 0:
                from ..training.attempts import finish_attempt
                finish_attempt(config, stage, attempt)
                from ..observability.events import event
                event(root,'model_optimizer_completed',model=config['model'],stage=stage,
                    attempt=attempt,update=update+1,successful=True)
            if config['technical']:
                import hashlib
                checksum = hashlib.sha256()
                for value in model.state_dict().values():
                    checksum.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
                gate.ready.wait(rank,f'q-parameters:{update}',device)
                replicas_equal = len(set(all_states(checksum.hexdigest())))==1
                if not replicas_equal:
                    raise ValueError('Q各进程更新后的模型参数不一致')
            if device.type=='cuda':
                observed = rank_measurement(device,allocation,rank,common)
                if observed['peak_vram_bytes'] is None:
                    vram_complete = False
                else:
                    peak_vram = max(peak_vram,observed['peak_vram_bytes'])
            update += 1
            gate.ready.flush(rank,force=update%50==0)
            if rank==0:
                feedback.update(done=update,new=update-resumed_update,
                    epoch=(update-1)//config['updates_per_epoch']+1,
                    step=(update-1)%config['updates_per_epoch']+1,phase='优化器更新完成')
                feedback.snapshot(force=True)
            history.append(dict(update=update,loss=loss_sum,gradient_norm=float(norm),seconds=perf_counter()-mark,
                epoch=(update-1)//config['updates_per_epoch']+1,
                step_in_epoch=(update-1)%config['updates_per_epoch']+1))
            improved = False
            validation_due = update%config['validate_every']==0 or update==config['updates'] or update==stop_after
            if validation_due:
                validation_names = validation_cases()
                if 'q3' in config:
                    # 耗时验证前保存完整更新；验证失败后续跑先补验证，不重复优化器更新。
                    state = capture_checkpoint(dict(update=update,cases=validation_names))
                    if rank==0:
                        save_latest(state)
                        event(root,'model_pending_validation_saved',stage=stage,update=update)
                    gate.ready.wait(rank,f'q-pending-validation-saved:{update}',device)
                improved = validate_update(validation_names)
            due = (config['technical'] or 'q3' in config and validation_due or improved or selection and selection['stop'] or
                   update == (config['updates'] if stop_after is None else stop_after) or
                   update % config.get('save_every_updates', 250) == 0 or
                   perf_counter()-saved_at >= config.get('save_every_seconds', 300.)) if rank == 0 else None
            due = all_states(due)[0]
            if due:
                state = capture_checkpoint()
                if rank==0:
                    feedback.update(phase='保存检查点')
                    feedback.snapshot(force=True)
                    checkpoint_started = perf_counter()
                    event(root,'model_checkpoint_started',stage=stage,update=update,best_improved=improved)
                    save_latest(state)
                    if improved:
                        save_state(root/'best.pt',state)
                    from ..observability.events import event
                    event(root,'model_update_completed',model=config['model'],stage=stage,**history[-1])
                    event(root,'model_checkpoint_completed',stage=stage,update=update,
                        seconds=perf_counter()-checkpoint_started)
                saved_at = perf_counter()
                gate.ready.wait(rank,f'q-checkpoint-written:{update}',device)
            if rank == 0:
                feedback.update(done=update, new=update-resumed_update,
                    epoch=(update-1)//config['updates_per_epoch']+1,
                    step=(update-1)%config['updates_per_epoch']+1,
                    pending=config['updates']-update, active=0,phase='当前更新已保存' if due else '优化器更新完成')
                feedback.snapshot(force=True)
            if selection and selection['stop']:
                reason = 'early_stopping'
                break
        measurement = rank_measurement(device,allocation,rank,common)
        if device.type=='cuda':
            if not vram_complete or measurement['peak_vram_bytes'] is None:
                measurement.update(peak_vram_bytes=None,vram_complete=False)
            else:
                measurement['peak_vram_bytes'] = max(measurement['peak_vram_bytes'],peak_vram)
        gate.ready.wait(rank,f'q-summary:{update}',device)
        measurements = all_states(measurement)
        gate.ready.flush(rank,force=True)
        from ..acceleration.measurements import complete_peak
        summary = dict(model=config['model'],stage=stage,scope=prepared['scope'],update=update,history=history,
                       checkpoint=str(root/'latest.pt'),
                       seconds=perf_counter()-started,rss_bytes=psutil.Process().memory_info().rss,
                       peak_vram_bytes=complete_peak(measurements),
                       reason=reason,world_size=allocation['world'],batch_layout=allocation['shares'],
                       ranks=measurements,restored_exact=all(all_states(restored)) if resume and config['technical'] else None,
                       restored_state_loaded=all(all_states(restored)) if resume else None,
                       replicas_equal=replicas_equal)
        if 'q3' in config:
            summary.update(resumed_pending_validation=pending_validation is not None,new_updates=update-resumed_update)
        if rank==0:
            if not (root/'latest.pt').is_file():
                raise MemoryError('Q在第一次更新前资源不足，未生成训练检查点')
            write_json(root/'summary.json',summary)
            if update==(config['updates'] if stop_after is None else stop_after):
                from .execution import record_model_peaks
                record_model_peaks(common,allocation['spec'],allocation['gpus'],allocation['shares'],measurements)
    dataset.clear()
    bundle.clear_frozen()
    if rank == 0:
        feedback.close()
    return summary


from .prediction import predict
