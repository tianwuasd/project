# 2026-12-02，模型未提供，代码助手3：公共资源准入与独立VoxTell环境调用。
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
import json
import math
import os
from pathlib import Path
import subprocess
import signal
from time import monotonic, sleep
from uuid import uuid4

import psutil

from ...acceleration import ResourceDemand, ResourceSession, RuntimeRequest
from ...acceleration.client import ResourceClient
from ...acceleration.registry import close_members
from ...artifacts.store import operation_lock, read_json, require_output, write_json
from ..worker_lifecycle import children
from .config import check, load_config
from .export import freeze_prediction


@contextmanager
def parent_signals():
    # 2026-12-03，模型未提供，代码助手3：普通取消需进入本批子进程finally收尾。
    watched = (signal.SIGINT, signal.SIGTERM)
    previous = {number: signal.getsignal(number) for number in watched}

    def stop(number, frame):
        for item in watched:
            signal.signal(item, signal.SIG_IGN)
        raise SystemExit(128+number)

    try:
        for number in watched:
            signal.signal(number, stop)
        yield
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


@contextmanager
def output_session(request, root, resume):
    # 2026-12-09，N1：等待资源仅写实验日志，成功准入后才创建训练输出。
    with operation_lock(root.parent), ExitStack() as locks:
        if root.exists():
            if not resume:
                raise FileExistsError('本批输出目录已存在，不覆盖现有运行')
            locks.enter_context(operation_lock(root))
        with ResourceSession(request) as session:
            root.mkdir(parents=True,exist_ok=resume)
            if not resume:
                locks.enter_context(operation_lock(root))
            yield session


def run(config_path, action, output, *, names=None, save_weights=False, resume=False, stop_after=None, checkpoint=None, role=None,
        execution_seconds=None,supervisor=None):
    started = monotonic()
    if action not in ('train', 'predict') or action == 'predict' and save_weights:
        raise ValueError('运行阶段或权重导出选项无效')
    if action == 'train' and names is not None:
        raise ValueError('有限训练必须消费本批完整病例清单，不能指定names子集')
    from ...acceleration import register_process

    config = load_config(config_path)
    formal = 'experiment' in config
    if not formal and (resume or stop_after is not None or checkpoint is not None or role is not None):
        raise ValueError('旧有限诊断协议不支持正式实验恢复、检查点选择或绝对更新限制')
    if not formal and action == 'predict' and not names:
        raise ValueError('有限预测必须显式指定本批病例')
    if resume and action != 'train' or stop_after is not None and action != 'train' or checkpoint is not None and action != 'predict':
        raise ValueError('恢复/更新上限仅用于训练，检查点选择仅用于预测')
    if formal and save_weights:
        raise ValueError('正式训练自动保存完整恢复状态，无需有限诊断权重选项')
    if formal and stop_after is not None and (type(stop_after) is not int or not 0 <= stop_after <= config['experiment']['updates']):
        raise ValueError('stop_after必须为正式合同以内的绝对更新数')
    checked = check(config, action=action, names=names, role=role)
    native = checked['native']
    if checkpoint is not None:
        from ...artifacts.store import digest, file_digest
        from .experiment import checkpoint_pointer
        selected = checkpoint_pointer(checkpoint, checked['contract'], kind='best')
        native['assets']['checkpoint'] = dict(path=selected['path'], sha256=selected['sha256'])
        checked['identity'] = digest([checked['identity'], native['assets']['checkpoint']])
    protected = [*checked['data_roots'], config['backend_root'],
                 config['manifest'], config['cohort'], config['native_manifest'], Path(__file__).parents[4]]
    root = require_output(output, config['work_root'], protected)
    if root.exists() and not resume:
        raise FileExistsError('本批输出目录已存在，不覆盖现有运行')
    if resume and not (root/'checkpoints.json').is_file():
        raise FileNotFoundError('恢复需要当前输出目录的原子checkpoints.json登记')
    if action == 'train' and not formal:
        report = Path(native['report_path'])
        if not report.is_absolute() or report.resolve().parent != root:
            raise ValueError('原生训练报告必须为本批输出根目录内的绝对路径')
        if report.name in ('worker.log', 'result.json', 'summary.json', 'native_weights.pth', '.run.lock', 'worker-ready.json'):
            raise ValueError('原生训练报告与其他本批产物重名')
    timeout = native['training']['time_limit_seconds']
    if not formal and not 0 < timeout <= 1200:
        raise ValueError('当前原生短流程需显式设置最多1200秒运行时限')
    if formal and timeout is not None and (type(timeout) not in (int, float) or timeout <= 0):
        raise ValueError('正式实验时限必须为正秒数或null')
    if execution_seconds is not None:
        if type(execution_seconds) not in (int,float) or not math.isfinite(execution_seconds) or execution_seconds <= 0:
            raise ValueError('本次执行剩余时限必须为有限正秒数')
        timeout = min(timeout,execution_seconds) if timeout is not None else execution_seconds
    deadline = started+timeout if timeout is not None else float('inf')
    remaining = deadline-monotonic()
    if remaining <= 0:
        raise TimeoutError('来源核对已达到本批时限')
    resources = deepcopy(config['resources'])
    if timeout is not None:
        resources['max_wait'] = remaining
        resources['host_max_wait'] = remaining
    cuda = resources['device'] == 'cuda'
    world = config.get('experiment',{}).get('distributed',{}).get('world_size',1) if action == 'train' else 1
    if config.get('experiment',{}).get('distributed'):
        resources.update(gpu_count=world,min_gpus=world,batch_layout=[1]*world)
    resources['precision'] = native['training']['precision'] if action == 'train' else ('fp16' if cuda else 'fp32')
    # 冷启动VoxTell没有容量实测，估计工作集与原安全余量一起参与公共准入。
    if cuda:
        resources['vram_reserve_bytes'] += config['estimated_vram_bytes']
    resources['gpu_spec'] = dict(resource_model='voxtell-native', stage=action, patch=[192]*3,
        queries=len(config['targets']), precision=resources['precision'],
        estimated_vram_bytes=config['estimated_vram_bytes'], parameter_precision='fp32')
    demand = ResourceDemand(fixed_bytes=config['fixed_ram_bytes'], workspace_bytes=config['workspace_bytes'],
                             cpu_slots=resources['cpu_threads'], gpu_count=world if cuda else 0,
                             gpu_ids=resources['gpu_ids'] if cuda else None, local_batches=[1]*world)
    request = RuntimeRequest(str(root), 'voxtell_'+action, Path(config['work_root'])/'resources',
        root.parent/'logs'/('resources-'+root.name), resources, demand)
    with parent_signals(), output_session(request,root,resume) as session:
        remaining = deadline-monotonic()
        if remaining <= 0:
            raise TimeoutError('资源准入已达到本批时限，未启动模型')
        client = ResourceClient(session.handle)
        payload = dict(config=config, native=native, cases=checked['cases'], output=str(root), action=action,
            identity=checked['identity'], backend_commit=checked['backend']['backend_commit'],
            save_weights=save_weights, timeout_seconds=remaining if timeout is not None else None,
            cpu_threads=max(1,session.allocation.cpu_threads//world))
        if formal:
            payload.update(experiment_contract=checked['contract'], resume=resume, stop_after=stop_after,
                           validation_cases=checked['validation_cases'], capacity_bytes=session.capacity)
            if resume:
                from .experiment import checkpoint_pointer
                payload['checkpoint_pointer'] = checkpoint_pointer(root/'checkpoints.json', checked['contract'],kind='latest')
            elif checkpoint is not None:
                payload['checkpoint_pointer'] = selected
        source = str(Path(__file__).parents[3])
        gpu_uuid = session.allocation.gpus[0]['uuid'] if cuda else None
        ready_path = root/('worker-ready-'+uuid4().hex+'.json' if formal else 'worker-ready.json')
        completed_path = root/('worker-completed-'+uuid4().hex+'.json')
        payload['completion_ready'] = str(completed_path)
        rank_workers = None
        if world == 2:
            payload.update(ranks_ready=str(root/('ranks-ready-'+uuid4().hex+'.json')),
                           ranks_admitted=str(root/('ranks-admitted-'+uuid4().hex+'.json')))
        environment = dict(os.environ, PYTHONPATH=os.pathsep.join([source, config['backend_root']]),
            PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8', PYTHONUTF8='1',
            HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
            CUDA_CACHE_DISABLE='1', nnUNet_compile='false',
            CUDA_VISIBLE_DEVICES=','.join(gpu['uuid'] for gpu in session.allocation.gpus[:world]) if cuda else '',
            OMP_NUM_THREADS=str(payload['cpu_threads']), MKL_NUM_THREADS=str(payload['cpu_threads']),
            OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
            ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=str(payload['cpu_threads']),
            CHD_VOXTELL_READY=str(ready_path))
        command = [config['python'], '-B', '-m', 'chd_segmentation.models.voxtell.worker']
        with (root/'worker.log').open('a' if resume else 'x', encoding='utf-8') as log, ThreadPoolExecutor(max_workers=1) as communication:
            previous_children = set(children())
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                                       text=True, encoding='utf-8', env=environment, cwd=config['backend_root'])
            delivery = None
            worker_identity = None
            sampled_peak_rss = 0
            sampled_peak_accounted = 0
            try:
                launcher = register_process(session.handle, psutil.Process(process.pid))
                while not ready_path.is_file():
                    if supervisor is not None:
                        supervisor(session.handle)
                    if process.poll() is not None:
                        raise subprocess.CalledProcessError(process.returncode, command)
                    if monotonic() >= deadline:
                        raise TimeoutError('真实worker身份握手达到本批时限')
                    snapshot = client.snapshot()
                    if snapshot.cancelled or snapshot.paused:
                        raise InterruptedError('真实worker登记前资源已停止或暂停')
                    sleep(.05)
                claimed = read_json(ready_path)
                worker_process = psutil.Process(claimed['pid'])
                belongs = worker_process.pid == launcher['pid'] or any(
                    p.pid == launcher['pid'] and p.create_time() == launcher['birth'] for p in worker_process.parents())
                if worker_process.create_time() != claimed['birth'] or not belongs:
                    raise ValueError('真实worker出生身份或本批后代归属不符')
                worker_identity = register_process(session.handle, worker_process)
                initial = client.snapshot()
                if initial.cancelled or initial.paused:
                    raise InterruptedError('模型载荷发送前资源已停止或暂停')
                process.stdin.write(json.dumps(payload,ensure_ascii=True,allow_nan=False)+'\n')
                process.stdin.flush()
                delivery = communication.submit(process.wait)
                while not delivery.done():
                    if supervisor is not None:
                        supervisor(session.handle)
                    if world == 2 and rank_workers is None and Path(payload['ranks_ready']).is_file():
                        admitted = read_json(payload['ranks_ready'])
                        identities = admitted.get('rank_workers',[])
                        if (admitted.get('worker_identity') != {key:worker_identity[key] for key in ('pid','birth')} or
                                admitted.get('identity') != checked['identity'] or len(identities) != 2 or
                                {row.get('rank') for row in identities} != {0,1} or
                                len({row['pid'] for row in identities}) != 2):
                            raise ValueError('双rank登记列表/协调进程身份不同')
                        for row in identities:
                            member = psutil.Process(row['pid'])
                            if member.create_time() != row['birth'] or not any(
                                    p.pid == worker_identity['pid'] and p.create_time() == worker_identity['birth']
                                    for p in member.parents()):
                                raise ValueError('双rank不是已登记协调进程的真实后代')
                            register_process(session.handle,member)
                        rank_workers = identities
                        write_json(payload['ranks_admitted'],admitted)
                    if completed_path.exists():
                        expected = dict(worker_identity={key:worker_identity[key] for key in ('pid','birth')},
                                        action=action,identity=checked['identity'])
                        if read_json(completed_path)!=expected:
                            raise ValueError('已完成worker握手与真实出生身份/阶段不同')
                        # 模型计算与写出结束后先停止并核监控，再允许该真实进程退出。
                        session.stopping.set()
                        session.executor.shutdown(wait=True)
                        session.future.result()
                        process.stdin.write(json.dumps(dict(action='release_completed_worker'))+'\n')
                        process.stdin.flush()
                        process.stdin.close()
                        process.wait(timeout=60 if world == 2 else 10)
                        break
                    snapshot = client.snapshot()
                    with session.handle.condition:
                        observed = dict(session.handle.state)
                    sampled_peak_rss = max(sampled_peak_rss, observed.get('peak_task_rss', 0))
                    sampled_peak_accounted = max(sampled_peak_accounted, observed.get('task_accounted_bytes', 0))
                    if snapshot.cancelled:
                        raise InterruptedError('公共资源会话停止，正在终止本批模型进程')
                    if snapshot.paused:
                        raise MemoryError('公共资源会话报告压力，停止本批模型并保留日志')
                    if monotonic() >= deadline:
                        raise TimeoutError('原生VoxTell工作进程达到本批时限')
                    sleep(.2)
                delivery.result()
                if process.returncode != 0:
                    raise subprocess.CalledProcessError(process.returncode, command)
                if not completed_path.is_file():
                    raise RuntimeError('worker退出前未提交真实完成握手')
            finally:
                owned = [dict(pid=pid, birth=birth) for pid, birth in children(exclude=previous_children)]
                if worker_identity is not None:
                    owned.append(worker_identity)
                close_members(config, session.owner, only_members=owned)
                process.wait(timeout=10)
                if not process.stdin.closed:
                    process.stdin.close()
        result = read_json(root/'result.json')
        if result['identity'] != checked['identity'] or result['action'] != action:
            raise ValueError('模型进程结果与本批来源或阶段不同')
        if action == 'predict':
            by_name = {case['case_id']: case for case in checked['cases']}
            for case in result['cases']:
                binding = by_name[case['case_id']]
                source_case = next(item for item in native['cases'] if item['case_id'] == case['case_id'])
                expected = source_case['targets']
                if case['prediction']['input_sha256'] != source_case['image_sha256']:
                    raise ValueError('预测写出后CT内容摘要与冻结输入不同')
                if case['label_ids'] != [item['label_id'] for item in expected]:
                    raise ValueError('实际预测目标与本病例签审目标不同')
                targets = {item['class_id']: item for item in binding['targets']}
                binding = dict(binding, targets=[targets[index] for index in case['label_ids']])
                recipe = dict(cht_identity=checked['identity'], targets=binding['targets'],
                              tile_step_size=.5, inference_precision='author_predictor_policy')
                if formal:
                    recipe['experiment_contract'] = checked['contract']
                    recipe['checkpoint_update'] = selected['updates'] if checkpoint is not None else None
                    recipe['technical'] = 'technical' in config['experiment']
                    recipe['cohort_scope'] = 'selected_technical_cases' if recipe['technical'] else 'formal_frozen_cohort'
                    recipe['role_selection'] = 'full' if names is None else 'subset'
                    recipe['source_role'] = binding['role']
                    recipe['input_extent'] = result['input_extent']
                freeze_prediction(case['prediction'], binding, output=root/case['case_id'],
                    work_root=config['work_root'], protected=protected,
                    model_identity=dict(backend=checked['backend']['api_files'], assets=native['assets']),
                    recipe=recipe)
        if result['worker_identity'] != {key:worker_identity[key] for key in ('pid', 'birth')}:
            raise ValueError('模型结果未由已登记真实worker生成')
        result['allocation'] = dict(gpu_uuid=gpu_uuid, launcher_identity=launcher, worker_identity=worker_identity,
            worker_completed_before_monitor_stop=True,
            cpu_threads=session.allocation.cpu_threads, capacity_bytes=session.capacity,
            sampled_peak_rss_bytes=sampled_peak_rss, sampled_peak_accounted_bytes=sampled_peak_accounted,
            memory_policy=resources.get('memory_policy'), ram_fraction=resources['ram_fraction'],
            reserve_ram_bytes=resources['reserve_ram_bytes'])
        if world == 2:
            if result.get('rank_workers') != rank_workers:
                raise ValueError('双卡结果未由实际准入的两个rank生成')
            result['allocation'].update(gpu_uuids=[gpu['uuid'] for gpu in session.allocation.gpus],
                                       rank_workers=rank_workers,world_size=2)
        write_json(root/'summary.json', result)
        return result
