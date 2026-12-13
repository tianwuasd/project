# 2026-12-13｜先心代码助手2-2｜原A/B各单例的隔离诊断生产入口。
from contextlib import contextmanager,ExitStack
from copy import deepcopy
from dataclasses import asdict,replace
import math
import os
from pathlib import Path
import re
from time import monotonic,perf_counter

import psutil

from ...acceleration import ResourceSession,ResourceDemand,RuntimeRequest
from ...acceleration.remote import RemoteHandle,RemoteSession
from ...artifacts.store import digest,file_digest,read_json,write_json
from ...preprocessing.prepare import load_prepared
from .check_protocol import PROTOCOL,SCOPE,PREPARE_SCOPE,STAGES,WORLD,identity,stage_receipt,AttemptLedger,permitted_stages


COURSE = Path('/data4/zhangruichen/course/chd-segmentation')
PREPARED = COURSE/'configs/ImageCHD-Q-R2_fold0/prepared.json'


# 2026-12-13，N1：显式CPU准备与原完整诊断分别验证，资源候选不使用虚构设备。
def validate_plan_schema(plan, *, stage=None):
    fields = {'protocol','job','root','code','registry','allowed','memory_bytes','cpus',
        'min_free_mib','seconds','case_a','case_b','runner_sha'}
    if (not isinstance(plan,dict) or set(plan) not in (fields,fields|{'operation'}) or
            plan['protocol']!=PROTOCOL or not re.fullmatch(r'q3-[a-f0-9]{32}',plan['job'])):
        raise ValueError('两例诊断计划字段、协议或job无效')
    prepare_only = 'operation' in plan
    if prepare_only and plan['operation']!='prepare':
        raise ValueError('显式operation仅支持prepare')
    if stage is not None and (stage not in STAGES or prepare_only and stage!='prepare'):
        raise ValueError('实际阶段不属于计划批准的操作')
    for key,minimum,maximum in (('cpus',2,16),('memory_bytes',2**30,96636764160),
                                ('min_free_mib',0 if prepare_only else 1,262144),('seconds',1,7200)):
        if type(plan[key]) is not int or not minimum<=plan[key]<=maximum:
            raise ValueError('诊断资源或时间范围无效：'+key)
    if prepare_only:
        if plan['allowed']!=[] or plan['min_free_mib']!=0:
            raise ValueError('CPU准备计划必须明确allowed为空且min_free_mib为0')
    elif (not isinstance(plan['allowed'],list) or len(plan['allowed'])<2 or
            any(not isinstance(value,str) or not re.fullmatch(r'GPU-[0-9a-fA-F-]{36}',value) for value in plan['allowed']) or
            len(set(plan['allowed']))!=len(plan['allowed'])):
        raise ValueError('诊断需要至少两张不同的获准物理GPU UUID候选')
    if plan['case_a']==plan['case_b'] or any(not re.fullmatch(r'ct_[0-9]+',plan[k]) for k in ('case_a','case_b')):
        raise ValueError('诊断需要原A/B两例不同的受控病例')
    if not re.fullmatch(r'[a-f0-9]{40}',plan['runner_sha']):
        raise ValueError('沙盒控制器必须固定Git提交')
    return prepare_only


def validate_plan(plan,prepared_path,*,stage=None):
    validate_plan_schema(plan,stage=stage)
    if Path(plan['root'])!=COURSE/plan['job'] or Path(prepared_path).resolve()!=PREPARED:
        raise ValueError('诊断必须使用独立job根与原r2完整prepared')
    for key in ('registry','code'):
        path = Path(plan[key])
        if not path.is_absolute() or path.resolve()!=path:
            raise ValueError('诊断路径须为规范绝对路径：'+key)


def configuration(plan,prepared_path,stage):
    if stage not in STAGES:
        raise ValueError('两例诊断阶段无效')
    validate_plan(plan,prepared_path,stage=stage)
    prepare_only = plan.get('operation')=='prepare'
    code = Path(__file__).resolve().parents[4]
    if code!=Path(plan['code']) or read_json(code/'.snapshot.json').get('modified') is not False:
        raise ValueError('诊断入口须来自计划固定的已审定且无修改源码快照')
    from ..workflow import options,validated_q_groups
    saved = options(PREPARED.parent/'local.json')
    prepared = load_prepared(prepared_path)
    if saved['model']!='q_route1' or saved['technical'] or 'q3' in saved or prepared['dataset']!='imagechd':
        raise ValueError('诊断父来源须为原正式ImageCHD Q-r2')
    registry = Path(saved['work_root'] or str(Path(saved['run_dir']).parent))/'resources'
    if registry.resolve()!=Path(plan['registry']):
        raise ValueError('诊断资源登记必须使用原r2共享账本')
    groups = validated_q_groups(saved,prepared)
    if plan['case_a'] not in groups['A'] or plan['case_b'] not in groups['B']:
        raise ValueError('受控选例不属于原冻结A/B组')
    check = dict(protocol=PROTOCOL,job=plan['job'],root=plan['root'],case_a=plan['case_a'],
        case_b=plan['case_b'],prepared_identity=prepared['identity'],groups_sha256=file_digest(saved['groups']))
    if prepare_only:
        check['operation'] = 'prepare'
    root = Path(plan['root'])/'work'
    run = root/'run'
    template = Path(__file__).resolve().parents[4]/'configs/models/q3_a_l1.yaml'
    values = {key:deepcopy(saved[key]) for key in ('seed','groups','accumulation','input_source',
        'dependency_root','training_cache','cpu_preparation','logging')}
    # 使用已发布ImageCHD L1接入配方中的可用监督通道，保留六地标输出及原候选定义。
    values.update(q3_check=check,technical=False,precision='fp32',
        tf32=None if prepare_only else False,cudnn_benchmark=None if prepare_only else False,
        run_dir=str(run),work_root=str(root),pretrained=None,threads=plan['cpus'],
        parents=dict(base=str(COURSE/'runs/ImageCHD-Q-R2_fold0/base/best.pt'),
                     localizer=str(run/'localizer/latest.pt')),
        attempt_ledger=str(root/'attempts.json'),updates=1 if stage=='localizer' else 2,epochs=None,
        updates_per_epoch=250,early_stopping=dict(enabled=False),
        localizer=dict(mode='landmark_l1',max_input_size=128,enabled_tasks=[0,1,4]),
        prepared_cache=dict(enabled=True,root=str(root/'cache'),cleanup_after_training=False),
        execution={**saved['execution'], 'memory_policy':'shared_host_95','memory_burst':False,
            'memory_limit_bytes':plan['memory_bytes']*9//10,'memory_margin_fraction':0.,
            'share':False,'gpu_ids':None,'gpu_count':1 if prepare_only or stage=='predict' else 2,
            'min_gpus':None if prepare_only else 1 if stage=='predict' else 2,'cpu_threads':plan['cpus'],'cpu_processes':1,
            'batch_layout':None,'workers':0,'wait_seconds':plan['seconds']},
        device='cpu' if prepare_only else 'cuda',distributed_backend=None if prepare_only else 'nccl')
    # 由模板保持全部Q3科学字段，仅明确本批外部父来源。
    import yaml
    settings = yaml.safe_load(template.read_text(encoding='utf-8'))['q3']
    settings['parent_source'] = 'external'
    values['q3'] = settings
    config = options(template,values)
    from .check_protocol import selected
    selected(config,prepared,groups,'localizer')
    selected(config,prepared,groups,'local')
    return config,prepared


def _remote(config,stage=None):
    check = identity(config)
    current = os.environ.get('CHD_Q3_CHECK_STAGE')
    socket = os.environ.get('CHD_Q3_CHECK_SOCKET')
    if check is None or current not in permitted_stages(check) or stage is not None and current!=stage:
        raise PermissionError('诊断入口缺少受控阶段及job身份')
    expected = str(Path(check['root'])/'ipc'/current/'rpc.sock')
    if socket!=expected:
        raise PermissionError('诊断资源通道不属于同job阶段')
    probe = RemoteHandle(socket,current,digest(check),{}, {},60.)
    value = probe.call('hello')
    return RemoteHandle(socket,current,digest(check),value['owner'],value['resources'],value['timeout']),value


@contextmanager
def inner_admitted(config,prepared,stage,topology=None):
    handle,value = _remote(config)
    expected = {'localizer':'localizer','local':'local','resume':'local','predict':'prediction'}
    if expected.get(handle.stage)!=stage or prepared['identity']!=config['q3_check']['prepared_identity']:
        raise PermissionError('诊断内层实际阶段或原prepared不同')
    allocation = value['allocation']
    if topology is not None and (topology['world']!=allocation['world'] or topology['shares']!=allocation['shares']):
        raise ValueError('诊断恢复必须保留原双卡份额')
    common = value['common']
    request = RuntimeRequest(config['q3_check']['job'],stage,Path(config['work_root'])/'resources',
        common['run_dir'],handle.resources,ResourceDemand(**handle.call('demand')))
    common.update(resource_handle=handle,resource_session=RemoteSession(handle,request))
    yield common,allocation


def storage_proof(config,prepared):
    handle,_ = _remote(config)
    value = handle.call('storage')
    names = [row['case_id'] for row in prepared['manifest']['cases']]
    if (value['prepared_identity']!=prepared['identity'] or value['root']!=prepared['storage']['root'] or
            not set(names)<=set(value['cases']) or value['q3_check']!=identity(config)):
        raise PermissionError('诊断内层消费未获宿主真实引用登记')


@contextmanager
def cpu_session(config,request):
    handle,_ = _remote(config,'prepare')
    session = RemoteSession(handle,request)
    if session.applied_demand.gpu_count:
        raise PermissionError('诊断CPU准备不能占用GPU阶段会话')
    yield session


@contextmanager
def host_lease(plan,stage,remaining):
    began = monotonic()
    if not 0<remaining<=plan['seconds']:
        raise ValueError('阶段剩余时限须属于同一批累计期限')
    config,prepared = configuration(plan,PREPARED,stage)
    from ...acceleration.host import host_capacity
    facts = host_capacity()
    groups = facts['cgroups']
    if (not groups or groups[0]['limit_bytes']!=plan['memory_bytes'] or
            groups[0]['cpu_quota']!=plan['cpus'] or
            (Path(groups[0]['path'])/'memory.swap.max').read_text().strip()!='0'):
        raise PermissionError('真实成员cgroup须具备本批MemoryMax、CPUQuota及禁用交换限制')
    check = identity(config)
    from ..execution import execution_config,admission_request
    from ..offline import host_model_storage_lease
    from ..workflow import selected_prepared,stage_case_names
    names = ([check['case_a'],check['case_b']] if stage=='prepare' else
             [check['case_a'] if stage=='localizer' else check['case_b']])
    subset = selected_prepared(prepared,names)
    if stage in ('prepare','evaluate'):
        common = execution_config(config)
        resources = dict(common['resources'],device='cpu',gpu_count=0,min_gpus=None,gpu_ids=None,
            cpu_processes=1,batch_layout=[1])
        common.update(resources=resources,model_stage=stage)
        fixed = max(psutil.Process().memory_info().rss+64*2**20,2*2**30 if stage=='evaluate' else 0)
        demand = ResourceDemand(fixed_bytes=fixed,cpu_slots=plan['cpus'],allow_partial_cpu=True)
        request = RuntimeRequest(check['job'],stage,Path(plan['registry']),
            Path(plan['root'])/'admission'/stage,resources,demand)
        layout,planner,spec = None,None,dict(protocol=PROTOCOL,stage=stage)
    else:
        actual = 'local' if stage=='resume' else 'prediction' if stage=='predict' else stage
        budget = subset if stage=='predict' else prepared
        common,request,layout,planner,spec = admission_request(config,budget,actual)
        request.registry_root = Path(plan['registry'])
        request.run_dir = Path(plan['root'])/'admission'/stage
        common['run_dir'] = str(request.run_dir)
        # 调度器已经确定本批可见候选；真实planner继续按原模型预算与固定世界大小准入。
        request.resources.update(gpu_count=WORLD[stage],min_gpus=WORLD[stage],gpu_ids=None,
            release_and_regroup=False)
        request.demand = replace(request.demand,gpu_count=WORLD[stage])
    limit = plan['memory_bytes']*9//10
    request.resources.update(memory_policy='shared_host_95',share=False,memory_burst=False,
        memory_limit_bytes=limit,wait_seconds=max(.001,remaining-(monotonic()-began)),
        max_wait=max(.001,remaining-(monotonic()-began)),host_max_wait=min(30.,remaining))
    common['resources'] = request.resources
    with host_model_storage_lease(config,subset,stage),ResourceSession(
            request,layout=layout,planner=planner,grant_limit_bytes=limit) as session:
        applied = session.allocation
        if applied.world!=WORLD[stage] or len(applied.gpus)!=(WORLD[stage] if stage in ('localizer','local','resume','predict') else 0):
            raise RuntimeError('实际诊断准入设备数不符合阶段')
        if stage in ('localizer','local','resume') and applied.shares!=[2,2]:
            raise ValueError('诊断训练必须保留原全局累积4及双卡份额[2,2]')
        allocation = dict(owner=session.owner,gpus=applied.gpus,world=applied.world,
            supply=applied.supply,shares=applied.shares,resource_demand=asdict(session.applied_demand),
            resource_layout=session.requested_layout,spec=spec)
        common['resources'] = dict(common['resources'],gpu_ids=[row['uuid'] for row in applied.gpus] or None,
            gpu_count=applied.world if applied.gpus else 0,cpu_processes=applied.world,batch_layout=applied.shares)
        proof = dict(prepared_identity=prepared['identity'],root=prepared['storage']['root'],cases=names,q3_check=check)
        from .check_bridge import HostBridge
        remaining = remaining-(monotonic()-began)
        if remaining<=0:
            raise TimeoutError('资源准入结束时本批累计时限已到')
        with HostBridge(session,common,allocation,check,stage,remaining,proof) as bridge:
            yield bridge


def _receipt_path(config,stage):
    return Path(config['q3_check']['root'])/'work'/'receipts'/(stage+'.json')


def inspect(plan,prepared_path):
    config,prepared = configuration(plan,prepared_path,'prepare')
    check = identity(config)
    if check.get('operation')=='prepare':
        return inspect_preparation(plan,config,prepared)
    names = (check['case_a'],check['case_b'])
    entries = prepared['storage']['cases']
    shapes = {name:list(entries[name]['shape_czyx'][1:]) for name in names}
    voxels_a,voxels_b = (math.prod(shapes[name]) for name in names)
    # 固定通道上限与几何工作数组给出保守估计；压缩文件按未压缩容量两倍计入。
    from .l1.grid import layout
    pooled = {name:math.prod(layout(shapes[name],config['localizer'])['shape']) for name in names}
    base = Path(config['parents']['base']).stat().st_size
    metadata = 16*(Path(prepared_path).stat().st_size+Path(config['groups']).stat().st_size)+64*2**20
    checkpoint = base+4*2**30+metadata
    checkpoint_peak = 2*checkpoint+3*2**30+metadata
    # 两个训练rank各持不同设备身份的冻结载荷，预测运行另有独立缓存命名空间。
    cache = 2*(8*sum(pooled.values())+108*pooled[names[0]]+3*(44*voxels_b+2**20))
    components = 8*voxels_a+64*2**20
    # 原网格采用生产离线case.json中的原始形状，不打开CT、标签或模型文件。
    pointer = entries[names[1]]
    case = read_json(Path(prepared['storage']['root'])/pointer['key'][:16]/'case.json')
    if (case['case_key']!=pointer['key'] or case['entry']['case_id']!=names[1] or
            case['recipe_identity']!=prepared['storage']['recipe_identity']):
        raise ValueError('诊断预算的原网格元数据与原正式指针不符')
    original = list(case['entry']['source_shape_xyz'])
    if len(original)!=3 or any(type(n) is not int or n<1 for n in original):
        raise ValueError('原网格元数据须为三维正整数形状')
    native = math.prod(original)
    windows = math.prod(math.ceil(max(0,n-128)/64)+1 for n in shapes[names[1]])
    prediction = 192*voxels_b+32*native+2**30
    disk = checkpoint_peak+cache+components+prediction+512*2**20
    code = Path(plan['code'])
    record = read_json(code/'.snapshot.json')
    if record.get('modified') is not False:
        raise ValueError('诊断执行需要已审定且无修改的真实源码快照')
    files = [code/name for name in record['files']]
    result = dict(protocol=PROTOCOL,job=check['job'],scope=SCOPE,q3_check=check,
        model_initializations=0,voxel_reads=0,gpus_requested=0,files_written=0,
        shapes_zyx=shapes,original_b_shape_xyz=original,
        budget=dict(memory_group_bytes=plan['memory_bytes'],grant_limit_bytes=plan['memory_bytes']*9//10,
            cpus=plan['cpus'],training_gpu_count=2,prediction_gpu_count=1,training_shares=[2,2],
            attempts_total=3,attempt_limits=dict(localizer=1,local=2),global_updates=3,
            accumulated_case_fields=12,checkpoint_commits=3,checkpoint_names=2,
            l1_training_forwards=4,l1_training_backwards=4,frozen_locator_forwards_max=3,
            local_training_forwards=8,local_training_backwards=8,
            prediction_local_forwards_max=config['max_candidates'],coarse_window_batch=1,
            coarse_volume_passes_max=3,coarse_window_forwards_max=3*windows,oom_retries=0,
            pending_checkpoints_max=1,work_files_estimate_max=2048,work_disk_estimate_bytes=disk,
            checkpoint_file_bound_bytes=checkpoint,checkpoint_peak_bytes=checkpoint_peak,
            cache_bound_bytes=cache,component_bound_bytes=components,prediction_bound_bytes=prediction,
            log_and_receipt_allowance_bytes=512*2**20),
        source=dict(sha=record['sha'],digest=record['digest'],files=len(files),bytes=sum(p.stat().st_size for p in files)),
        storage=dict(root=prepared['storage']['root'],operational_files=['.run.lock','references.json','references.json.pending']),
        uncertainty='压缩大小、实际日志和Git对象待本批实测；预估包含原数组倍数缓冲，不包含Git拉取峰值',
        weights_loaded=0,independent_effect=False)
    return result


def inspect_preparation(plan,config,prepared):
    from .prepare import preparation_plan
    stages = preparation_plan(config,prepared)
    rows = [row for current in stages for row in current['cases']]
    pooled_payload = sum(row['image_payload_bytes']+row['target_payload_bytes'] for row in rows)
    # 两个阶段各写图像缓存，定位器阶段另写监督缓存；组件映射仅需同时容纳一个A病例。
    payloads = len(rows)+sum(row['stage']=='localizer' for row in rows)
    cache = 2*pooled_payload+payloads*8*2**20
    components = max((row['source_voxels']*8+64*2**20 for row in rows if row['stage']=='localizer'),default=0)
    metadata = 16*2**20
    code = Path(plan['code'])
    record = read_json(code/'.snapshot.json')
    if record.get('modified') is not False:
        raise ValueError('CPU准备执行需要已审定且无修改的真实源码快照')
    files = [code/name for name in record['files']]
    check = identity(config)
    return dict(protocol=PROTOCOL,job=check['job'],operation='prepare',scope=PREPARE_SCOPE,
        q3_check=check,model_initializations=0,voxel_reads=0,gpus_requested=0,files_written=0,
        preparation_stages=stages,
        budget=dict(memory_group_bytes=plan['memory_bytes'],grant_limit_bytes=plan['memory_bytes']*9//10,
            cpus=plan['cpus'],training_gpu_count=0,prediction_gpu_count=0,training_shares=[],
            preprocessed_image_cases=len(rows),preprocessed_label_cases=sum(row['stage']=='localizer' for row in rows),
            preprocessed_image_voxels=sum(row['source_voxels'] for row in rows),
            preprocessed_label_voxels=sum(row['source_voxels'] for row in rows if row['stage']=='localizer'),
            attempts_total=0,attempt_limits={},global_updates=0,accumulated_case_fields=0,
            checkpoint_commits=0,checkpoint_names=0,l1_training_forwards=0,l1_training_backwards=0,
            frozen_locator_forwards_max=0,local_training_forwards=0,local_training_backwards=0,
            prediction_local_forwards_max=0,coarse_window_batch=0,coarse_volume_passes_max=0,
            coarse_window_forwards_max=0,model_initializations=0,model_forwards=0,oom_retries=0,
            pending_checkpoints_max=0,work_files_estimate_max=256,
            work_disk_estimate_bytes=cache+components+metadata,checkpoint_file_bound_bytes=0,
            checkpoint_peak_bytes=0,cache_bound_bytes=cache,component_bound_bytes=components,
            prediction_bound_bytes=0,metadata_and_receipt_allowance_bytes=metadata,application_text_log_bytes=0),
        source=dict(sha=record['sha'],digest=record['digest'],files=len(files),bytes=sum(path.stat().st_size for path in files)),
        storage=dict(root=prepared['storage']['root'],operational_files=['.run.lock','references.json','references.json.pending']),
        weights_loaded=0,independent_effect=False,training_complete=False,
        uncertainty='估计只包括两例CPU图像池化、监督缓存及临时组件映射；不包括源码或Git峰值，实际压缩与文件数量仍需本批记录')


def require_previous(config,stage):
    previous = dict(localizer='prepare',local='localizer',resume='local',predict='resume',evaluate='predict').get(stage)
    if previous is None:
        return None
    value = read_json(_receipt_path(config,previous))
    if any(value.get(key)!=expected for key,expected in stage_receipt(identity(config),previous).items()) or value.get('complete') is not True:
        raise ValueError('诊断前置阶段缺少同job完整成功凭据')
    if value.get('checkpoint') is not None and file_digest(value['checkpoint'])!=value['checkpoint_sha256']:
        raise ValueError('诊断前置阶段已提交的latest发生变化')
    if previous=='predict' and file_digest(Path(config['q3_check']['root'])/'work/prediction/predictions.json')!=value['predictions_sha256']:
        raise ValueError('诊断预测收据发生变化')
    return value


def verify_latest(config,path,stage,update):
    from ..workflow import load_state
    from .memory import AGuard
    handle,value = _remote(config)
    with AGuard(handle) as guard:
        guard.config = value['common']
        with guard.client.reserve(4*path.stat().st_size+64*2**20,purpose='q3_diagnostic_checkpoint_verification'):
            state = load_state(path,identity(config))
            if state['stage']!=stage or state['update']!=update:
                raise ValueError('诊断实际检查点阶段或已提交更新不符')
            del state


def run(plan_path,prepared_path,stage):
    began = perf_counter()
    plan = read_json(plan_path)
    config,prepared = configuration(plan,prepared_path,stage)
    check = identity(config)
    if Path(plan_path).resolve()!=Path(check['root'])/'plan.json':
        raise ValueError('诊断必须使用本job的已批准计划文件')
    os.environ['CHD_Q3_CHECK_STAGE'] = stage
    os.environ['CHD_Q3_CHECK_SOCKET'] = str(Path(check['root'])/'ipc'/stage/'rpc.sock')
    _remote(config,stage)
    preceding = require_previous(config,stage)
    if stage=='resume' and psutil.Process().create_time()<=preceding['launcher_birth']:
        raise ValueError('诊断恢复必须从局部首次训练结束后的新进程启动')
    destination = _receipt_path(config,stage)
    if destination.exists():
        raise FileExistsError('诊断阶段已登记，禁止重设尝试或重复计算')
    root = Path(check['root'])/'work'
    if stage=='prepare':
        ledger = AttemptLedger(config)
        if ledger.path.exists():
            raise FileExistsError('诊断台账已经存在，禁止重置')
        write_json(ledger.path,dict(q3_check=check,limits=ledger.limits(),attempts=[]))
        from .prepare import prepare
        result = prepare(config,prepared_path,'all')
        if result['models_loaded']!=0 or result['gpus_requested']!=0 or len(result['stages'])!=2:
            raise ValueError('CPU准备实际调用范围不同')
        for current in result['stages']:
            expected = check['case_a'] if current['stage']=='localizer' else check['case_b']
            if current['selected_case_ids']!=[expected] or len(current['cases'])!=1:
                raise ValueError('CPU准备未按原A/B单例完成')
        facts = dict(models_loaded=0,gpus_requested=0,prepared_stages=result['stages'])
        if check.get('operation')=='prepare':
            facts.update(operation='prepare',device='cpu',model_forwards=0,optimizer_updates=0,
                checkpoint_commits=0,training_complete=False)
    elif stage in ('localizer','local','resume'):
        from ..workflow import train
        current = 'local' if stage=='resume' else stage
        if stage in ('local','resume'):
            locator = read_json(_receipt_path(config,'localizer'))
            if locator['update']!=1 or locator['checkpoint_sha256']!=file_digest(Path(config['run_dir'])/'localizer/latest.pt'):
                raise ValueError('诊断局部训练需要定位器唯一更新的latest')
        checkpoint = Path(config['run_dir'])/current/'latest.pt'
        before = file_digest(checkpoint) if stage=='resume' else None
        summary = train(config,prepared_path,current,resume=stage=='resume',stop_after=1 if stage=='local' else None)
        target = 2 if stage=='resume' else 1
        verify_latest(config,checkpoint,current,target)
        if (summary['update']!=target or summary['reason'] is not None or
                summary['world_size']!=2 or summary['batch_layout']!=[2,2] or summary['replicas_equal'] is not True or
                any((Path(config['run_dir'])/s/'best.pt').exists() for s in ('localizer','local'))):
            raise ValueError('诊断训练更新、份额、退出原因或latest约定未满足')
        if stage=='resume' and (summary.get('restored_exact') is not True or summary.get('new_updates')!=1 or file_digest(checkpoint)==before):
            raise ValueError('新进程恢复未证明模型、优化器、随机状态、游标及新更新')
        rows = AttemptLedger(config).read()['attempts']
        expected_count = dict(localizer=1,local=2,resume=3)[stage]
        if len(rows)!=expected_count or any(row['outcome']!='successful' for row in rows):
            raise ValueError('诊断存在失败、空监督或多余尝试')
        facts = dict(update=target,checkpoint=str(checkpoint),checkpoint_sha256=file_digest(checkpoint),
            previous_checkpoint_sha256=before,attempts=rows,summary=summary,
            launcher_namespace_pid=os.getpid(),launcher_birth=psutil.Process().create_time())
    elif stage=='predict':
        from ..prediction import predict
        checkpoint = Path(config['run_dir'])/'local/latest.pt'
        result = predict(config,prepared_path,checkpoint,root/'prediction',case_ids=[check['case_b']])
        if len(result['cases'])!=1 or result['scope']!=SCOPE or result['model_compute_cases']!=1:
            raise ValueError('诊断必须完成原B单例一次真实原图预测')
        facts = dict(summary=result,predictions_sha256=file_digest(root/'prediction/predictions.json'))
    else:
        facts = evaluate(config,prepared,root/'prediction')
    files = [path for path in root.rglob('*') if path.is_file()]
    receipt = stage_receipt(check,stage,complete=True,seconds=perf_counter()-began,
        work_files_before_receipt=len(files),work_bytes_before_receipt=sum(path.stat().st_size for path in files),**facts)
    write_json(destination,receipt)
    return receipt


def evaluate(config,prepared,directory):
    from ...prediction.evaluation_blocks import count_labels
    from .memory import AGuard
    from .check_protocol import selected
    from ..workflow import validated_q_groups
    name = selected(config,prepared,validated_q_groups(config,prepared),'evaluation')[0]
    records = read_json(directory/'predictions.json')['cases']
    if set(records)!={name} or records[name].get('q3_check')!=identity(config) or records[name]['scope']!=SCOPE:
        raise ValueError('诊断评价只允许同job原B预测及诊断身份')
    row = next(row for row in prepared['manifest']['cases'] if row['case_id']==name)
    record = records[name]
    handle,_ = _remote(config,'evaluate')
    common = dict(config,run_dir=str(directory/'evaluation'),resources=handle.resources,
        prediction=dict(max_block_bytes=16*2**20),model='q_route1',
        training=dict(patch=[128]*3),technical=prepared['technical'])
    import nibabel as nib
    shape = nib.load(row['label']).shape
    if record['roi_xyz'] not in (None,[[0,int(n)] for n in shape]):
        raise ValueError('诊断Dice必须使用B病例原图完整范围')
    with AGuard(handle) as guard:
        guard.config = common
        dice = count_labels(directory/record['file'],row['label'],tuple(slice(0,n) for n in shape),
            len(prepared['dataset_json']['labels']),row['unknown_classes'],row.get('ignore_label_ids',[]),
            common,guard=guard,source=row)
    result = dict(scope=SCOPE,q3_check=identity(config),independent_effect=False,
        interpretation='原B训练病例原网格Dice，仅验证训练、恢复、预测及评价流程',
        case_id=name,classes=dice,original_shape_xyz=list(shape),source_checkpoint=record['checkpoint'])
    write_json(directory/'diagnostic-dice.json',result)
    return result
