# 2026-12-04，模型未提供，代码助手3：原生实验编排；网络、前处理与完整状态均调用N4接口。
import json
import os
from pathlib import Path
import random
import shutil
import sys
from time import monotonic
from uuid import uuid4

import psutil

from ...artifacts.store import digest, file_digest, read_json, write_json
from .backend import configure_torch, inspect_backend
from .experiment import PROTOCOL, checkpoint_pointer, sampling_order
from .export import freeze_prediction


def predict_case(model, embeddings, case, *, directory, device, boundary, predict,
                 inference_precision='author', accumulation_policy='auto', vram_budget_bytes=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    boundary()
    combined = predict(model, image_path=case['image'], text_embeddings=embeddings,
            output_paths=[str(directory/f'class-{target["class_id"]:02d}.nii.gz') for target in case['targets']],
            device=device, tile_step_size=.5, progress_callback=boundary,
            geometry_policy=case['native_geometry_policy'],dataset='imagechd',spacing_xyz=case['spacing_xyz'],
            spacing_source=json.dumps(case['spacing_evidence'],sort_keys=True,ensure_ascii=False,separators=(',',':')),
            source_contract=case['source_contract'],expected_input_sha256=case['sha256']['image'],
            inference_precision=inference_precision,accumulation_policy=accumulation_policy,
            vram_budget_bytes=vram_budget_bytes)
    combined['inference_policy']['query_execution'] = 'joint-multi-query-single-pass'
    if combined['input_sha256'] != case['sha256']['image']:
        raise ValueError('完整预测的实际CT摘要与冻结来源不同')
    return combined


def execute(payload, worker_identity):
    config, native, root = payload['config'], payload['native'], Path(payload['output'])
    inspect_backend(config['backend_root'], native['model_dir'], native['assets']['bank']['path'],
                    checkpoint_path=native['assets']['checkpoint']['path'])
    sys.path.insert(0, config['backend_root'])
    import numpy as np
    import torch
    from packaging.specifiers import SpecifierSet
    if not SpecifierSet('>=2.1.2,!=2.9.*').contains(str(torch.__version__)):
        raise RuntimeError('VoxTell作者要求torch>=2.1.2且排除2.9.*；请使用实际兼容的模型环境')
    from hc06.native import load_native_model, load_prompt_embeddings
    from hc06.native_predict import predict_native_nifti

    started = monotonic()

    def boundary(*progress):
        memory = psutil.virtual_memory()
        if memory.available < memory.total*.05:
            raise MemoryError('整机共同主存余量低于5%')
        limit = payload['timeout_seconds']
        if limit is not None and monotonic()-started >= limit:
            raise TimeoutError('正式实验达到显式运行时限')
        if progress and (progress[0] == 1 or progress[0] == progress[1] or progress[0] % 16 == 0):
            print(json.dumps(dict(event='voxtell_experiment_windows', completed=progress[0], total=progress[1])), flush=True)
        return True

    for asset in native['assets'].values():
        if file_digest(asset['path'], boundary=boundary) != asset['sha256']:
            raise ValueError('实际模型材料摘要与实验合同不同')
    torch.manual_seed(config['seed'])
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.set_num_threads(payload['cpu_threads'])
    embeddings = load_prompt_embeddings(native['assets']['bank']['path'],
                                         [item['prompt'] for item in config['targets']], device='cpu')
    device = torch.device(native['training']['device'])
    if device.type == 'cuda':
        configure_torch(torch, device, native['training']['precision'], config['experiment'].get('execution',
            dict(matmul_tf32=False,cudnn_tf32=True,cudnn_benchmark=False)))
        torch.cuda.reset_peak_memory_stats(device)
    print(json.dumps(dict(event='native_model_loading', worker_identity=worker_identity, device=str(device))), flush=True)
    restored = None
    if 'checkpoint_pointer' in payload:
        from hc06.native_experiment import read_experiment_checkpoint
        pointer = payload['checkpoint_pointer']
        restored = read_experiment_checkpoint(pointer['path'], expected_sha256=pointer['sha256'],
            contract=dict(protocol=PROTOCOL, scientific_sha256=payload['experiment_contract']))
        if any(type(pointer[key]) is not int or type(restored[key]) is not int or
               pointer[key] != restored[key] for key in ('updates','attempts')):
            raise ValueError('检查点指针进度与真实状态不同，未加载模型')
        model = load_native_model(native['model_dir'], device=device, trainable=native['training']['trainable'],
                                  network_weights=restored['network_weights'])
    else:
        model = load_native_model(native['model_dir'], device=device, trainable=native['training']['trainable'],
                                  checkpoint_path=native['assets']['checkpoint']['path'])
    print(json.dumps(dict(event='native_model_loaded', seconds=monotonic()-started)), flush=True)
    embeddings = embeddings.to(device)
    result = dict(action=payload['action'], identity=payload['identity'], worker_identity=worker_identity,
        native_model_loaded=True, backend_commit=payload['backend_commit'], precision=native['training']['precision'],
        input_patch_size=[192]*3, cases=[], updates=0, validation_cases=0, checkpoint=None,
        split_unit='case',scope='technical' if 'technical' in config['experiment'] else 'formal',
        input_extent='source_array_roi' if 'roi' in config['experiment'].get('technical',{}) else 'source_full_volume',
        patient_level_verified=False, experiment_contract=payload['experiment_contract'])
    inference = config['experiment'].get('execution',dict(inference_precision='author',accumulation_policy='cpu'))
    if payload['action'] == 'train':
        result.update(train(model, embeddings, payload, boundary, predict_native_nifti, restored))
    else:
        del restored
        model.requires_grad_(False)
        model.eval()
        result.update(training_scope='inference_only', trainable_parameters=0)
        for case in payload['cases']:
            prediction = predict_case(model, embeddings, case, directory=root/case['case_id'],
                device=device,boundary=boundary,predict=predict_native_nifti,
                inference_precision=inference['inference_precision'],accumulation_policy=inference['accumulation_policy'],
                vram_budget_bytes=config['estimated_vram_bytes'])
            result['cases'].append(dict(case_id=case['case_id'], label_ids=[item['class_id'] for item in case['targets']],
                                       prediction=prediction, sliding_windows=prediction['sliding_windows']))
    memory = psutil.Process().memory_info()
    result.update(seconds=monotonic()-started, sampled_rss_bytes=memory.rss,
        process_peak_working_set_bytes=getattr(memory,'peak_wset',None),
        torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
        torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type == 'cuda' else None,
        runtime_environment=dict(python=sys.version.split()[0], torch=torch.__version__, numpy=np.__version__, device=str(device),
            cpu_threads=torch.get_num_threads(),matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_tf32=torch.backends.cudnn.allow_tf32,cudnn_benchmark=torch.backends.cudnn.benchmark,
            thread_environment={key:os.environ.get(key) for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS',
                'OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS')}))
    write_json(root/'result.json', result)


def train(model, embeddings, payload, boundary, predict, restored):
    import torch
    from hc06.native_experiment import NativeExperimentSession
    from .experiment_evaluation import aggregate, case_counts
    from .training_supply import PreparedSupply

    config, native, root = payload['config'], payload['native'], Path(payload['output'])
    spec, contract = config['experiment'], payload['experiment_contract']
    native_contract = dict(protocol=PROTOCOL, scientific_sha256=contract)
    training = native['training']
    inference = spec.get('execution',dict(inference_precision='author',accumulation_policy='cpu'))
    device = next(model.parameters()).device
    sources = {case['case_id']:case for case in native['cases']}
    pairs = [(case['case_id'], target['label_id']) for case in native['cases'] if case['role'] == 'train'
             for target in case['targets'] if target['known']]
    state = dict(epoch=0, cursor=0, sampling_checksum=digest(pairs), pending_validation=None,
                 best_score=None, best_update=None, completed_validation=None,validation_metric=None)
    session = NativeExperimentSession(model, learning_rate=training['learning_rate'], precision=training['precision'],
        max_updates=spec['updates'], max_attempts=spec['max_attempts'])
    last_save = monotonic()
    verified = {}
    invocation = uuid4().hex
    restore_verification = None
    last_committed = None
    supply = None

    def save(*, best=False):
        nonlocal last_save,last_committed
        boundary()
        catalog_path = root/'checkpoints.json'
        previous_catalog = read_json(catalog_path) if catalog_path.exists() else dict(protocol=PROTOCOL,contract=contract,latest=None,best=None)
        old = [checkpoint_pointer(catalog_path,contract,kind=kind) for kind in ('latest','best') if previous_catalog[kind] is not None]
        directory = root/'checkpoints'
        directory.mkdir(exist_ok=True)
        path = directory/f'checkpoint-{session.updates:08d}-{uuid4().hex}.pt'
        saved = session.save_checkpoint(path, contract=native_contract,
            sampler_state={key:state[key] for key in ('epoch','cursor','sampling_checksum')},
            extra_state={key:value for key,value in state.items() if key not in ('epoch','cursor','sampling_checksum')})
        pointer = dict(file=path.relative_to(root).as_posix(),
            sha256=saved['sha256'],bytes=saved['bytes'],updates=saved['updates'],attempts=saved['attempts'])
        catalog = dict(protocol=PROTOCOL,contract=contract,latest=pointer,best=pointer if best else previous_catalog['best'])
        write_json(catalog_path,catalog)
        protected = {checkpoint_pointer(catalog_path,contract,kind=kind)['path'] for kind in ('latest','best') if catalog[kind] is not None}
        for previous in old:
            previous_path = Path(previous['path'])
            if str(previous_path) not in protected and previous_path.exists():
                if previous_path.is_symlink() or previous_path.parent != directory.resolve():
                    raise ValueError('旧检查点路径异常，保留文件')
                previous_path.unlink()
        last_save = monotonic()
        last_committed = (session.updates,session.attempts,digest(state))

    def check_source(case, *, label):
        for key in ('image','label') if label else ('image',):
            path = Path(case[key])
            stamp = (path.stat().st_size, path.stat().st_mtime_ns)
            identity = (case['case_id'],key)
            if identity not in verified:
                if file_digest(path, boundary=boundary) != case[key+'_sha256']:
                    raise ValueError('训练实际CT/GT摘要与冻结来源不同')
                verified[identity] = stamp
            elif verified[identity] != stamp:
                raise ValueError('训练期间实际输入文件发生变化')

    def validate():
        if supply is not None:
            supply.clear()
        pending = state['pending_validation']
        if pending != session.updates:
            raise ValueError('待验证阶段与实际恢复更新数不同')
        mark = monotonic()
        folder = root/'validation-cache'/('update-'+str(pending)+'-'+uuid4().hex)
        modes = [(module,module.training) for module in model.modules()]
        model.eval()
        records = []
        try:
            for binding in payload['validation_cases']:
                predicted = predict_case(model, embeddings, binding, directory=folder/binding['case_id'],
                    device=device,boundary=boundary,predict=predict,
                    inference_precision=inference['inference_precision'],accumulation_policy=inference['accumulation_policy'],
                    vram_budget_bytes=config['estimated_vram_bytes'])
                receipt = freeze_prediction(predicted, binding, output=folder/binding['case_id'],
                    work_root=config['work_root'], protected=[config['manifest'],config['cohort'],*payload['config'].get('protected',[])],
                    model_identity=dict(contract=contract, update=session.updates),
                    recipe=dict(experiment_contract=contract, stage='validation', tile_step_size=.5,
                        technical='technical' in spec,
                        cohort_scope='selected_technical_cases' if 'technical' in spec else 'formal_frozen_cohort',
                        role_selection='full',source_role='validation'))
                counts = case_counts(binding, receipt, folder/binding['case_id'],
                                     max_bytes=config['workspace_bytes'], boundary=boundary)
                records.append(dict(case_id=binding['case_id'], classes=counts,
                                    skipped_unknown_classes=binding['unknown_classes']))
            by_class, score = aggregate(records)
            if score is None or any(item['cases'] == 0 for item in by_class.values()):
                raise ValueError('完整val的七类有效监督分母不足，不能选择best')
            metric = dict(update=session.updates, experiment_contract=contract,classes=by_class, macro_mean_dice=score,
                          cases=records, seconds=monotonic()-mark, source_role='validation', split_unit='case',
                          metric=spec['validation'],scope='technical' if 'technical' in spec else 'formal',
                          input_extent='source_array_roi' if 'roi' in spec.get('technical',{}) else 'source_full_volume',
                          patient_level_verified=False)
            metric_path = root/'validation'/(folder.name+'.json')
            write_json(metric_path, metric)
            improved = state['best_score'] is None or score > state['best_score']
            state.update(pending_validation=None, completed_validation=session.updates,
                         validation_metric=dict(file=metric_path.relative_to(root).as_posix(),sha256=file_digest(metric_path)))
            if improved:
                state.update(best_score=score, best_update=session.updates)
            save(best=improved)
            print(json.dumps(dict(event='voxtell_validation_completed', update=session.updates,
                                  score=score, best=improved, seconds=metric['seconds'])), flush=True)
        finally:
            for module, mode in modes:
                module.training = mode
        # 本函数创建且不再使用的验证预测仅在完整指标和检查点提交后清理。
        if folder.exists() and 'technical' not in spec:
            if not folder.resolve().is_relative_to((root/'validation-cache').resolve()) or any(
                    path.is_symlink() for path in [folder,*folder.rglob('*')]):
                raise ValueError('验证缓存路径异常，保留现场')
            shutil.rmtree(folder)

    try:
        if payload['resume']:
            import numpy as np
            from hc06.native_experiment import capture_rng
            values = session.restore_state(restored, contract=native_contract)
            state = dict(values['sampler_state'], **values['extra_state'])
            current_rng, saved_rng = capture_rng(device),restored['rng']
            numpy_current,numpy_saved = current_rng['numpy'],saved_rng['numpy']
            rng_equal = dict(python=current_rng['python'] == saved_rng['python'],
                numpy=numpy_current[0] == numpy_saved[0] and np.array_equal(numpy_current[1],numpy_saved[1]) and numpy_current[2:] == numpy_saved[2:],
                torch_cpu=torch.equal(current_rng['torch_cpu'],saved_rng['torch_cpu']),
                torch_cuda=torch.equal(current_rng['torch_cuda'],saved_rng['torch_cuda']) if device.type == 'cuda' else None)
            probes = [(name,parameter) for name,parameter in model.named_parameters() if parameter.requires_grad][:4]
            weights_equal = all(torch.equal(parameter.detach().reshape(-1)[:256].cpu(),
                restored['network_weights'][name].reshape(-1)[:256].cpu()) for name,parameter in probes)
            if not all(value for value in rng_equal.values() if value is not None) or not weights_equal:
                raise ValueError('真实恢复后的RNG或小型参数探针与检查点不同')
            restore_verification = dict(rng_equal=rng_equal,sampled_weights_equal=weights_equal,
                sampled_weight_tensors=len(probes),sampled_weight_elements=sum(min(256,p.numel()) for _,p in probes),
                pending_validation=state['pending_validation'])
            restored.clear()
            restored = None
            if state['sampling_checksum'] != digest(pairs):
                raise ValueError('恢复的训练case-query集合不同')
            if (type(state['epoch']) is not int or state['epoch'] < 0 or type(state['cursor']) is not int or
                    not 0 <= state['cursor'] < len(pairs) or state['epoch']*len(pairs)+state['cursor'] != session.attempts):
                raise ValueError('恢复的采样游标与实际累计attempts不符')
            catalog = read_json(root/'checkpoints.json')
            best_update = catalog['best']['updates'] if catalog['best'] is not None else None
            if state['best_update'] != best_update:
                raise ValueError('原子登记与完整恢复状态的best进度不同，保留现场')
            if state['validation_metric'] is not None:
                metric = (root/state['validation_metric']['file']).resolve(strict=True)
                if metric.parent != (root/'validation').resolve() or file_digest(metric) != state['validation_metric']['sha256']:
                    raise ValueError('恢复状态引用的完整验证指标缺失或内容不同')
            print(json.dumps(dict(event='voxtell_experiment_restored',updates=session.updates,
                attempts=session.attempts,pending_validation=state['pending_validation'],invocation=invocation,
                verification=restore_verification)),flush=True)
        else:
            save()
        stop = spec['updates'] if payload['stop_after'] is None else payload['stop_after']
        if stop < session.updates:
            raise ValueError('绝对更新停止点小于当前检查点进度')
        if state['pending_validation'] is not None:
            validate()
        supply = PreparedSupply(config,sources,pairs,device=device,check_source=check_source,boundary=boundary)
        with (root/'training-events.jsonl').open('a' if payload['resume'] else 'x', encoding='utf-8') as log:
            while session.updates < stop:
                boundary()
                order = sampling_order(pairs, config['seed'], state['epoch'])
                if not 0 <= state['cursor'] < len(order):
                    raise ValueError('训练采样游标越界')
                name, label_id = order[state['cursor']]
                prepared = supply.take(session.attempts,spec['max_attempts'])
                if (prepared['epoch'],prepared['cursor'],prepared['name'],prepared['label_id']) != (
                        state['epoch'],state['cursor'],name,label_id):
                    raise ValueError('预取的确定性采样位置与已提交游标不同')
                batch,geometry,crop_seed = prepared['batch'],prepared['geometry'],prepared['crop_seed']
                del prepared
                batch = {key:value.to(device,non_blocking=True) for key,value in batch.items()}
                biases = {name:parameter for name,parameter in model.named_parameters() if 'technical' in spec and
                    parameter.requires_grad and name.startswith('project_to_decoder_channels.0.') and name.endswith('.bias')}
                bias_before = {name:parameter.detach().clone() for name,parameter in biases.items()}
                step = session.step(**batch,text_embeddings=embeddings[:,label_id-1:label_id])
                if biases:
                    step['projection_bias_max_abs_delta'] = {
                        name:float((parameter.detach()-bias_before[name]).abs().max()) for name,parameter in biases.items()}
                state['cursor'] += 1
                if state['cursor'] == len(order):
                    state['epoch'] += 1
                    state['cursor'] = 0
                record = dict(invocation=invocation,case_id=name,label_id=label_id,crop_seed=crop_seed,
                              patch_start=list(geometry['patch_start']),epoch=state['epoch'],cursor=state['cursor'],**step)
                log.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
                log.flush()
                print(json.dumps(dict(event='voxtell_training_update',updates=session.updates,
                                      attempts=session.attempts,loss=step['loss'])),flush=True)
                del batch
                due = session.updates % spec['validate_every'] == 0 or session.updates == spec['updates']
                if due and state['completed_validation'] != session.updates:
                    state['pending_validation'] = session.updates
                    save()
                    print(json.dumps(dict(event='voxtell_validation_pending_committed',update=session.updates)),flush=True)
                    if session.updates == stop and stop < spec['updates']:
                        break
                    validate()
                elif session.updates % spec['checkpoint_every'] == 0 or monotonic()-last_save >= spec['checkpoint_seconds']:
                    save()
            if last_committed != (session.updates,session.attempts,digest(state)):
                save()
        return dict(training_scope=training['trainable'],trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
            updates=session.updates,attempts=session.attempts,
            validation_cases=len(payload['validation_cases']) if state['completed_validation'] is not None else 0,
            validation_cases_planned=len(payload['validation_cases']),restore_verification=restore_verification,
            checkpoint=dict(path=str(root/'checkpoints.json'),optimizer_rng_saved=True),
            best_update=state['best_update'],best_score=state['best_score'],sampling_state=state,
            supply=dict(cache_hits=supply.hits,volume_loads=supply.loads,evictions=supply.evictions,
                        max_resident_bytes=supply.max_bytes,peak_resident_bytes=supply.peak_resident_bytes,
                        peak_cached_cases=supply.peak_cached_cases,load_seconds=supply.load_seconds,
                        patch_bytes=supply.patch_bytes,patch_reservation_bytes=supply.patch_reservation_bytes,
                        sample_seconds=supply.sample_seconds,sample_threads=sorted(supply.sample_threads),prefetch_workers=2),
            technical_stop='technical' in spec or session.updates < spec['updates'],cases=[])
    finally:
        try:
            if supply is not None:
                supply.close()
        finally:
            session.close()
