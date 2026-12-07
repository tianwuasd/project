# 2026-12-07，N1：两rank连续采样、真实七类验证与完整恢复。
from copy import deepcopy
from datetime import timedelta
import json
from pathlib import Path
import random
import shutil
import sys
from time import monotonic, time
import traceback
from uuid import uuid4

import numpy as np
import psutil
import torch
import torch.distributed as dist

from ...artifacts.store import digest, file_digest, read_json, write_json
from .backend import configure_torch, inspect_backend
from .experiment import PROTOCOL, checkpoint_pointer, sampling_order
from .experiment_evaluation import aggregate, case_counts
from .experiment_training import predict_case
from .export import freeze_prediction
from .training_supply import PreparedSupply


def broadcast(value):
    values = [value]
    dist.broadcast_object_list(values,src=0)
    return values[0]


def execute_rank(payload, worker_identity):
    from hc06.native import load_native_model, load_prompt_embeddings
    from hc06.native_experiment import capture_rng, read_experiment_checkpoint
    from hc06.native_predict import predict_native_nifti
    from .distributed_session import DistributedSession

    rank,root = payload['rank'],Path(payload['output'])
    config,native = deepcopy(payload['config']),payload['native']
    spec,contract = config['experiment'],payload['experiment_contract']
    if spec['distributed']['world_size'] != 2 or not dist.is_nccl_available() or torch.cuda.device_count() != 2:
        raise RuntimeError('正式ddp2要求两个已准入可见CUDA设备及真实NCCL后端')
    device = torch.device('cuda',rank)
    torch.cuda.set_device(device)
    torch.set_num_threads(payload['cpu_threads'])
    seed = (config['seed']+rank) % 2**32
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    configure_torch(torch,device,native['training']['precision'],spec['execution'])
    torch.cuda.reset_peak_memory_stats(device)
    config['workspace_bytes'] //= 2
    started = monotonic()

    def boundary(*progress):
        memory = psutil.virtual_memory()
        if memory.available < memory.total*.05:
            raise MemoryError('ddp2整机主存余量低于5%')
        if payload['deadline_epoch'] is not None and time() >= payload['deadline_epoch']:
            raise TimeoutError('ddp2已达到同一次执行的真实截止时间')
        if progress and (progress[0] == 1 or progress[0] == progress[1] or progress[0] % 16 == 0):
            print(json.dumps(dict(event='voxtell_ddp_windows',rank=rank,completed=progress[0],total=progress[1])),flush=True)
        return True

    boundary()
    timeout = min(600.,max(1.,payload['deadline_epoch']-time())) if payload['deadline_epoch'] is not None else 600.
    dist.init_process_group('nccl',init_method=payload['rendezvous'],rank=rank,world_size=2,
                            timeout=timedelta(seconds=timeout))
    session,supply = None,None
    try:
        inspect_backend(config['backend_root'],native['model_dir'],native['assets']['bank']['path'],
                        checkpoint_path=native['assets']['checkpoint']['path'])
        for asset in native['assets'].values():
            if file_digest(asset['path'],boundary=boundary) != asset['sha256']:
                raise ValueError('ddp2实际模型材料内容摘要不同')
        native_contract = dict(protocol=PROTOCOL,scientific_sha256=contract)
        restored = None
        if payload['resume']:
            pointer = payload['checkpoint_pointer']
            restored = read_experiment_checkpoint(pointer['path'],expected_sha256=pointer['sha256'],contract=native_contract)
            if any(pointer[key] != restored[key] or type(restored[key]) is not int for key in ('updates','attempts')):
                raise ValueError('ddp2指针进度与真实状态不同')
            if restored['training_spec'].get('distributed',{}).get('world_size') != 2:
                raise ValueError('旧single checkpoint不能作为双卡恢复点')
        print(json.dumps(dict(event='native_model_loading',rank=rank,worker_identity=worker_identity)),flush=True)
        model = load_native_model(native['model_dir'],device=device,trainable=native['training']['trainable'],
            **(dict(network_weights=restored['network_weights']) if restored is not None else
               dict(checkpoint_path=native['assets']['checkpoint']['path'])))
        embeddings = load_prompt_embeddings(native['assets']['bank']['path'],
            [item['prompt'] for item in config['targets']],device=device)
        session = DistributedSession(model,learning_rate=native['training']['learning_rate'],
            precision=native['training']['precision'],max_updates=spec['updates'],max_attempts=spec['max_attempts'])
        sources = {case['case_id']:case for case in native['cases']}
        pairs = [(case['case_id'],target['label_id']) for case in native['cases'] if case['role'] == 'train'
                 for target in case['targets'] if target['known']]
        if not pairs:
            raise ValueError('ddp2没有真实已知训练case/query')
        state = dict(epoch=0,cursor=0,sampling_checksum=digest(pairs),pending_validation=None,
            best_score=None,best_update=None,completed_validation=None,validation_metric=None)
        verified,last_save,last_committed = {},monotonic(),None
        restore_verification = None

        def save(*,best=False):
            nonlocal last_save,last_committed
            boundary()
            relative = broadcast('checkpoint-'+str(session.updates).zfill(8)+'-'+uuid4().hex+'.pt' if rank == 0 else None)
            directory = root/'checkpoints'
            if rank == 0:
                directory.mkdir(exist_ok=True)
            dist.barrier()
            saved = session.save_checkpoint(directory/relative,contract=native_contract,
                sampler_state={key:state[key] for key in ('epoch','cursor','sampling_checksum')},
                extra_state={key:value for key,value in state.items() if key not in ('epoch','cursor','sampling_checksum')})
            if rank == 0:
                catalog_path = root/'checkpoints.json'
                previous = read_json(catalog_path) if catalog_path.exists() else dict(latest=None,best=None)
                old = [checkpoint_pointer(catalog_path,contract,kind=kind) for kind in ('latest','best')
                       if previous[kind] is not None]
                pointer = dict(file='checkpoints/'+relative,sha256=saved['sha256'],bytes=saved['bytes'],
                               updates=saved['updates'],attempts=saved['attempts'])
                catalog = dict(protocol=PROTOCOL,contract=contract,latest=pointer,
                               best=pointer if best else previous['best'])
                write_json(catalog_path,catalog)
                protected = {item['file'] for item in (catalog['latest'],catalog['best']) if item is not None}
                for item in old:
                    path = Path(item['path'])
                    if item['file'] not in protected and path.exists():
                        if path.is_symlink() or path.parent != directory.resolve():
                            raise ValueError('ddp2旧检查点不属于本次目录')
                        path.unlink()
            dist.barrier()
            last_save,last_committed = monotonic(),(session.updates,session.attempts,digest(state))

        def check_source(case, *, label):
            for key in ('image','label') if label else ('image',):
                path = Path(case[key])
                stamp = (path.stat().st_size,path.stat().st_mtime_ns)
                identity = (case['case_id'],key)
                if identity not in verified:
                    if file_digest(path,boundary=boundary) != case[key+'_sha256']:
                        raise ValueError('ddp2实际输入摘要不同')
                    verified[identity] = stamp
                elif verified[identity] != stamp:
                    raise ValueError('ddp2训练期间原件发生改变')

        def validate():
            nonlocal state
            if supply is not None:
                supply.clear()
            if state['pending_validation'] != session.updates:
                raise ValueError('ddp2待验证进度不同')
            mark = monotonic()
            token = broadcast('update-'+str(session.updates)+'-'+uuid4().hex if rank == 0 else None)
            folder = root/'validation-cache'/token/('rank-'+str(rank))
            modes = [(module,module.training) for module in model.modules()]
            model.eval()
            local = []
            try:
                for binding in payload['validation_cases'][rank::2]:
                    predicted = predict_case(model,embeddings,binding,directory=folder/binding['case_id'],
                        device=device,boundary=boundary,predict=predict_native_nifti,
                        inference_precision=spec['execution']['inference_precision'],
                        accumulation_policy=spec['execution']['accumulation_policy'],
                        vram_budget_bytes=config['estimated_vram_bytes'])
                    receipt = freeze_prediction(predicted,binding,output=folder/binding['case_id'],
                        work_root=config['work_root'],protected=[config['manifest'],config['cohort']],
                        model_identity=dict(contract=contract,update=session.updates),
                        recipe=dict(experiment_contract=contract,stage='validation',tile_step_size=.5,
                            technical='technical' in spec,cohort_scope='selected_technical_cases' if 'technical' in spec else 'formal_frozen_cohort',
                            role_selection='full',source_role='validation',distributed=spec['distributed']))
                    counts = case_counts(binding,receipt,folder/binding['case_id'],max_bytes=config['workspace_bytes'],boundary=boundary)
                    local.append(dict(case_id=binding['case_id'],classes=counts,skipped_unknown_classes=binding['unknown_classes']))
                gathered = [None,None]
                dist.all_gather_object(gathered,local)
                records = [item for group in gathered for item in group]
                index = {item['case_id']:item for item in records}
                names = [case['case_id'] for case in payload['validation_cases']]
                if len(index) != len(records) or set(index) != set(names):
                    raise ValueError('ddp2验证分片重复/缺少原冻结病例')
                records = [index[name] for name in names]
                by_class,score = aggregate(records)
                if score is None or any(item['cases'] == 0 for item in by_class.values()):
                    raise ValueError('ddp2完整val七类有效监督分母不足')
                improved = state['best_score'] is None or score > state['best_score']
                metric_path = root/'validation'/(token+'.json')
                if rank == 0:
                    write_json(metric_path,dict(update=session.updates,experiment_contract=contract,classes=by_class,
                        macro_mean_dice=score,cases=records,seconds=monotonic()-mark,source_role='validation',
                        split_unit='case',patient_level_verified=False,metric=spec['validation'],distributed=spec['distributed'],
                        scope='technical' if 'technical' in spec else 'formal',
                        input_extent='source_array_roi' if 'roi' in spec.get('technical',{}) else 'source_full_volume'))
                metric_sha = broadcast(file_digest(metric_path) if rank == 0 else None)
                state.update(pending_validation=None,completed_validation=session.updates,
                    validation_metric=dict(file=metric_path.relative_to(root).as_posix(),sha256=metric_sha))
                if improved:
                    state.update(best_score=score,best_update=session.updates)
                save(best=improved)
            finally:
                for module,mode in modes:
                    module.training = mode
            if folder.exists() and 'technical' not in spec:
                if folder.resolve().parent != (root/'validation-cache'/token).resolve() or any(
                        p.is_symlink() for p in [folder,*folder.rglob('*')]):
                    raise ValueError('ddp2验证缓存路径异常')
                shutil.rmtree(folder)
            dist.barrier()

        if payload['resume']:
            saved_rng = restored['extra_state']['distributed_state']['ranks'][rank]['rng']
            values = session.restore_state(restored,contract=native_contract)
            current = capture_rng(device)
            rng_equal = dict(python=current['python'] == saved_rng['python'],
                numpy=current['numpy'][0] == saved_rng['numpy'][0] and np.array_equal(current['numpy'][1],saved_rng['numpy'][1]) and current['numpy'][2:] == saved_rng['numpy'][2:],
                torch_cpu=torch.equal(current['torch_cpu'],saved_rng['torch_cpu']),
                torch_cuda=torch.equal(current['torch_cuda'],saved_rng['torch_cuda']))
            probes = [(name,p) for name,p in model.named_parameters() if p.requires_grad][:4]
            equal = all(torch.equal(p.detach().reshape(-1)[:256].cpu(),restored['network_weights'][name].reshape(-1)[:256])
                        for name,p in probes)
            if not all(rng_equal.values()) or not equal:
                raise ValueError('ddp2真实恢复随机状态或原参数探针不同')
            state = dict(values['sampler_state'],**values['extra_state'])
            if (state['sampling_checksum'] != digest(pairs) or type(state['epoch']) is not int or
                    type(state['cursor']) is not int or state['epoch'] < 0 or not 0 <= state['cursor'] < len(pairs) or
                    state['epoch']*len(pairs)+state['cursor'] != 2*session.attempts):
                raise ValueError('ddp2全局采样流游标与已消费真实样本数不同')
            catalog = read_json(root/'checkpoints.json')
            if state['best_update'] != (catalog['best']['updates'] if catalog['best'] is not None else None):
                raise ValueError('ddp2恢复best状态与原子指针不同')
            if state['validation_metric'] is not None:
                metric_path = (root/state['validation_metric']['file']).resolve(strict=True)
                if metric_path.parent != (root/'validation').resolve() or file_digest(metric_path) != state['validation_metric']['sha256']:
                    raise ValueError('ddp2恢复引用的验证指标丢失或不同')
            restore_verification = dict(rank=rank,rng_equal=rng_equal,sampled_weights_equal=equal,
                sampled_weight_elements=sum(min(256,p.numel()) for _,p in probes),pending_validation=state['pending_validation'])
            restored.clear()
            del restored
        else:
            save()
        stop = spec['updates'] if payload['stop_after'] is None else payload['stop_after']
        if stop < session.updates:
            raise ValueError('ddp2停止点小于已提交进度')
        if state['pending_validation'] is not None:
            validate()
        supply = PreparedSupply(config,sources,pairs,device=device,check_source=check_source,boundary=boundary,stride=2)
        with (root/('training-events-rank'+str(rank)+'.jsonl')).open('a' if payload['resume'] else 'x',encoding='utf-8') as log:
            while session.updates < stop:
                boundary()
                global_index = 2*session.attempts+rank
                prepared = supply.take(global_index,2*spec['max_attempts'])
                epoch,cursor = divmod(global_index,len(pairs))
                name,label_id = sampling_order(pairs,config['seed'],epoch)[cursor]
                if (prepared['epoch'],prepared['cursor'],prepared['name'],prepared['label_id']) != (epoch,cursor,name,label_id):
                    raise ValueError('ddp2预取样本与绝对全局位置不同')
                batch = {key:value.to(device,non_blocking=True) for key,value in prepared['batch'].items()}
                step = session.step(**batch,text_embeddings=embeddings[:,label_id-1:label_id])
                state['epoch'],state['cursor'] = divmod(2*session.attempts,len(pairs))
                log.write(json.dumps(dict(case_id=name,label_id=label_id,global_sample_index=global_index,
                    crop_seed=prepared['crop_seed'],patch_start=list(prepared['geometry']['patch_start']),**step),allow_nan=False)+'\n')
                log.flush()
                del batch,prepared
                due = session.updates % spec['validate_every'] == 0 or session.updates == spec['updates']
                if due and state['completed_validation'] != session.updates:
                    state['pending_validation'] = session.updates
                    save()
                    if session.updates == stop and stop < spec['updates']:
                        break
                    validate()
                else:
                    timed_save = broadcast(monotonic()-last_save >= spec['checkpoint_seconds'] if rank == 0 else None)
                    if session.updates % spec['checkpoint_every'] == 0 or timed_save:
                        save()
            if last_committed != (session.updates,session.attempts,digest(state)):
                save()
        result = dict(action='train',identity=payload['identity'],worker_identity=worker_identity,
            native_model_loaded=True,backend_commit=payload['backend_commit'],precision=native['training']['precision'],
            training_scope=native['training']['trainable'],trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
            rank=rank,world_size=2,local_batch=1,global_batch=2,distributed=spec['distributed'],
            updates=session.updates,attempts=session.attempts,consumed_global_pairs=2*session.attempts,
            validation_cases=len(payload['validation_cases']) if state['completed_validation'] is not None else 0,
            validation_cases_planned=len(payload['validation_cases']),restore_verification=restore_verification,
            checkpoint=dict(path=str(root/'checkpoints.json'),optimizer_rng_saved=True),
            best_update=state['best_update'],best_score=state['best_score'],sampling_state=state,
            technical_stop='technical' in spec or session.updates < spec['updates'],cases=[],
            input_patch_size=[192]*3,experiment_contract=contract,split_unit='case',patient_level_verified=False,
            scope='technical' if 'technical' in spec else 'formal',
            input_extent='source_array_roi' if 'roi' in spec.get('technical',{}) else 'source_full_volume',
            seconds=monotonic()-started,torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
            torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
        write_json(root/('result-rank'+str(rank)+'.json'),result)
        return result
    finally:
        primary = sys.exc_info()[1]
        if primary is not None:
            write_json(payload['rank_failed'],dict(rank=rank,worker_identity=worker_identity,
                identity=payload['identity'],error_type=type(primary).__name__,
                traceback=''.join(traceback.format_exception(type(primary),primary,primary.__traceback__))))
        try:
            if supply is not None:
                supply.close()
        finally:
            try:
                if session is not None:
                    session.close()
            finally:
                dist.destroy_process_group()
