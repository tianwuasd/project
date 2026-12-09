# 2026-12-02，模型未提供，代码助手3：隔离模型环境，只编排N4原生API。
import json
import os
from pathlib import Path
import random
import sys
from time import monotonic

from .backend import configure_torch, inspect_backend


def await_completion_release(payload, worker_identity):
    from ...artifacts.store import write_json
    if 'completion_ready' not in payload:
        return
    path = Path(payload['completion_ready'])
    if path.parent.resolve()!=Path(payload['output']).resolve() or path.exists():
        raise ValueError('完成握手文件必须属于本次输出且尚不存在')
    write_json(path,dict(worker_identity=worker_identity,action=payload['action'],identity=payload['identity']))
    if json.loads(sys.stdin.readline()) != dict(action='release_completed_worker'):
        raise ValueError('已完成worker退出握手不同')


def main():
    import psutil
    from ...artifacts.store import write_json

    worker_identity = dict(pid=os.getpid(), birth=psutil.Process().create_time())
    write_json(Path(os.environ['CHD_VOXTELL_READY']), worker_identity)
    payload = json.loads(sys.stdin.readline())
    from .native_check import inspect_environment
    config = payload['config']
    world = config.get('experiment',{}).get('distributed',{}).get('world_size',1) if payload['action'] == 'train' else 1
    environment = inspect_environment(dict(backend_root=config['backend_root'],python=config['python'],
        device=config['resources']['device'],precision=payload['native']['training']['precision'],
        world_size=world,allocated=True))
    print(json.dumps(dict(event='native_allocated_environment',**environment)),flush=True)
    if payload['action'] == 'train' and payload['config'].get('experiment',{}).get('distributed'):
        from .distributed_worker import coordinate
        coordinate(payload,worker_identity)
        return
    if 'experiment' in payload['config']:
        from .experiment_training import execute
        execute(payload, worker_identity)
        await_completion_release(payload,worker_identity)
        return
    native, config = payload['native'], payload['config']
    inspect_backend(config['backend_root'], native['model_dir'], native['assets']['bank']['path'],
                     checkpoint_path=native['assets']['checkpoint']['path'])
    sys.path.insert(0, config['backend_root'])
    import numpy as np
    import torch
    from hc06.native import load_native_model, load_prompt_embeddings, save_native_checkpoint
    from hc06.native_io import prepare_native_patch
    from hc06.native_predict import file_sha256, predict_native_nifti
    from hc06.native_smoke import audit_manifest
    from hc06.native_training import NativeTrainingSession

    for name in ('hc06.native', 'voxtell.model.voxtell_model'):
        if not Path(sys.modules[name].__file__).resolve().is_relative_to(Path(config['backend_root']).resolve()):
            raise ValueError('实际原生模块不属于固定后端目录')
    root = Path(payload['output'])
    started = monotonic()
    prediction_progress = dict(completed=0, total=None)

    def boundary(*_):
        memory = psutil.virtual_memory()
        if memory.available < memory.total*.05:
            raise MemoryError('整机主存空闲低于用户指定5%')
        if monotonic()-started > payload['timeout_seconds']:
            raise TimeoutError('本批原生VoxTell达到实际运行时限')
        if _:
            completed, total = _
            prediction_progress.update(completed=completed, total=total)
            if completed == 1 or completed == total or completed % 16 == 0:
                print(json.dumps(dict(event='native_prediction_windows', **prediction_progress)), flush=True)
        return True

    boundary()
    if payload['action'] == 'train':
        audit_manifest(native)
    else:
        for asset in native['assets'].values():
            if file_sha256(asset['path']) != asset['sha256']:
                raise ValueError('预测模型材料摘要不同')
        for case in payload['cases']:
            source = next(item for item in native['cases'] if item['case_id'] == case['case_id'])
            if file_sha256(case['image']) != source['image_sha256']:
                raise ValueError('预测CT摘要不同')
    torch.manual_seed(config['seed'])
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    device = torch.device(native['training']['device'])
    torch.set_num_threads(payload['cpu_threads'])
    training = native['training']
    if device.type == 'cuda':
        configure_torch(torch,device,training['precision'],
                        dict(matmul_tf32=True,cudnn_tf32=True,cudnn_benchmark=True))
        torch.cuda.reset_peak_memory_stats(device)
    print(json.dumps(dict(event='native_model_loading', device=str(device), worker_identity=worker_identity)), flush=True)
    model = load_native_model(native['model_dir'], device=device, trainable=training['trainable'],
                              checkpoint_path=native['assets']['checkpoint']['path'])
    if payload['action'] == 'predict':
        model.requires_grad_(False)
        model.eval()
    print(json.dumps(dict(event='native_model_loaded', seconds=monotonic()-started,
                         trainable=training['trainable'])), flush=True)
    used = {case['case_id'] for case in payload['cases']}
    requested = {target['label_id'] for case in native['cases'] if case['case_id'] in used
                 for target in case['targets'] if payload['action'] == 'predict' or target['known']}
    prompts = [item['prompt'] for item in config['targets'] if item['class_id'] in requested]
    embeddings = load_prompt_embeddings(native['assets']['bank']['path'], prompts, device=device)
    result = dict(action=payload['action'], identity=payload['identity'], backend_commit=payload['backend_commit'],
                  native_model_loaded=True, worker_identity=worker_identity,
                  training_scope=training['trainable'] if payload['action'] == 'train' else 'inference_only', precision=training['precision'],
                  trainable_parameters=sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
                  updates=0, validation_cases=0, cases=[], checkpoint=None)
    if payload['action'] == 'train':
        session = NativeTrainingSession(model, learning_rate=training['learning_rate'], precision=training['precision'],
                    max_updates=training['max_updates'], max_attempts=training['max_attempts'])
        sampled = set()
        prepared_name, prepared_batch, prepared_geometry = None, None, None
        try:
            with Path(native['report_path']).open('x', encoding='utf-8') as log:
                for index in range(training['max_attempts']):
                    if session.updates >= training['max_updates']:
                        break
                    boundary()
                    case = native['cases'][index % len(native['cases'])]
                    selected = [item for item in case['targets'] if item['known']]
                    data_started = monotonic()
                    reused = prepared_name == case['case_id']
                    if not reused:
                        prepared_batch, prepared_geometry = None, None
                        prepared_batch, prepared_geometry = prepare_native_patch(case['image'], case['label'],
                            label_ids=[item['label_id'] for item in selected], known=[True]*len(selected),
                            annotation_coverage=case['annotation_coverage'], crop_start=case.get('crop_start'),
                            annotated_voxels=case.get('annotated_voxels'),
                            geometry_policy=case['geometry_policy'], dataset=case['dataset'],
                            spacing_xyz=case['spacing_xyz'], spacing_source=case['spacing_source'])
                        prepared_name = case['case_id']
                    geometry = prepared_geometry
                    batch = {key: value.to(device, non_blocking=True) for key, value in prepared_batch.items()}
                    data_seconds = monotonic()-data_started
                    ids = torch.tensor([prompts.index(item['prompt'].lower()) for item in selected], device=device)
                    print(json.dumps(dict(event='native_update_started', attempt=session.attempts+1,
                                         completed_updates=session.updates)), flush=True)
                    bias_parameters = {name:parameter for name,parameter in model.named_parameters()
                        if parameter.requires_grad and name.startswith('project_to_decoder_channels.0.') and name.endswith('.bias')}
                    bias_before = {name:parameter.detach().clone() for name,parameter in bias_parameters.items()}
                    step = session.step(text_embeddings=embeddings.index_select(1, ids), **batch)
                    step['projection_bias_max_abs_delta'] = {
                        name:float((parameter.detach()-bias_before[name]).abs().max()) for name,parameter in bias_parameters.items()}
                    sampled.add(case['case_id'])
                    record = dict(case_id=case['case_id'], prompts=[item['prompt'] for item in selected],
                        label_ids=[item['label_id'] for item in selected],
                        supervision_sources=[item['supervision_source'] for item in selected],
                        patch_start=list(geometry['patch_start']), patch_shape=list(geometry['patch_shape']),
                        annotation_coverage=geometry['annotation_coverage'], supervision=geometry['supervision'],
                        geometry_policy=geometry['geometry_policy'], source_geometry=geometry['source_geometry'],
                        prepared_reused=reused, data_seconds=data_seconds, **step)
                    log.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n')
                    log.flush()
                    result['cases'].append(record)
                    print(json.dumps(dict(event='native_update_completed', attempt=session.attempts,
                                         completed_updates=session.updates, seconds=step['seconds'])), flush=True)
                    del batch
                    boundary()
            if session.updates != training['max_updates'] or sampled != {case['case_id'] for case in native['cases']}:
                raise RuntimeError('原生训练实际更新或病例覆盖不足，不增加尝试补足')
            result.update(updates=session.updates, attempts=session.attempts)
            if payload['save_weights']:
                path = save_native_checkpoint(model, root/'native_weights.pth',
                    metadata=dict(cht_identity=payload['identity'], updates=session.updates, seed=config['seed'],
                                  assets=native['assets'], backend_commit=payload['backend_commit']))
                result['checkpoint'] = dict(path=str(path), bytes=path.stat().st_size, sha256=file_sha256(path),
                                            optimizer_rng_saved=False)
        finally:
            session.close()
    else:
        for case in payload['cases']:
            boundary()
            directory = root/case['case_id']
            directory.mkdir(exist_ok=False)
            selected = next(item for item in native['cases'] if item['case_id'] == case['case_id'])['targets']
            ids = torch.tensor([prompts.index(item['prompt'].lower()) for item in selected], device=device)
            paths = [str(directory/f'class-{item["label_id"]:02d}.nii.gz') for item in selected]
            prediction = predict_native_nifti(model, image_path=case['image'], text_embeddings=embeddings.index_select(1, ids),
                output_paths=paths, device=device, tile_step_size=.5, progress_callback=boundary)
            result['cases'].append(dict(case_id=case['case_id'], label_ids=[item['label_id'] for item in selected],
                                        prediction=prediction, sliding_windows=dict(prediction_progress)))
    memory_info = psutil.Process().memory_info()
    result.update(seconds=monotonic()-started, sampled_rss_bytes=memory_info.rss,
                  process_peak_working_set_bytes=getattr(memory_info, 'peak_wset', None),
                  runtime_environment=dict(python=sys.version.split()[0], torch=torch.__version__, numpy=np.__version__,
                      device=str(device), matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                      cudnn_tf32=torch.backends.cudnn.allow_tf32),
                  torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
                  torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type == 'cuda' else None,
                  input_patch_size=[192, 192, 192], inference_precision='author_predictor_policy')
    with (root/'result.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    await_completion_release(payload,worker_identity)


if __name__ == '__main__':
    main()
