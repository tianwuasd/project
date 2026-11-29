import argparse
from dataclasses import replace
import os
from pathlib import Path
import sys
from time import time,perf_counter

import yaml

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from chd_segmentation.artifacts.store import read_json,write_json,file_digest


def cache_environment(root):
    for key,name in dict(TMP='temporary',TEMP='temporary',TMPDIR='temporary',
        TRITON_CACHE_DIR='triton',TORCHINDUCTOR_CACHE_DIR='inductor',TORCH_HOME='torch',
        HF_HOME='huggingface',MPLCONFIGDIR='matplotlib',CUDA_CACHE_PATH='cuda',XDG_CACHE_HOME='xdg').items():
        path = root/name
        path.mkdir(parents=True,exist_ok=True)
        os.environ[key] = str(path)
    os.environ.update(PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        CUBLAS_WORKSPACE_CONFIG=':4096:8')


def worker(config,environment,handle,gpus,root,mode,deadline,rank,world,coordinator,port):
    root = Path(root)
    stream = (root/(mode+'-worker.log')).open('w',encoding='utf-8')
    sys.stdout = sys.stderr = stream
    cache_environment(root/'cache')
    os.environ['CUDA_VISIBLE_DEVICES'] = gpus[rank]['uuid']
    import random
    import numpy as np
    import psutil
    import torch
    from chd_segmentation.acceleration.runtime import attach
    from chd_segmentation.models.medsam3.environment import verify_worker_environment
    from chd_segmentation.models.medsam3.adapter import MedSAM3Adapter
    from chd_segmentation.models.medsam3.training_worker import official_criterion,official_loss
    from chd_segmentation.models.medsam3.distributed import rng_state,restore_rng
    from chd_segmentation.models.medsam3.input import selected_cases
    from chd_segmentation.models.medsam3.training_data import read_slice
    from chd_segmentation.preprocessing.validation import SourceReader
    from chd_segmentation.training.checkpoint import tensors_equal

    verify_worker_environment(environment)
    coordinator.register(rank)
    client = attach(handle)
    torch.set_num_threads(3)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(mode=='strict')
    actual = str(torch.cuda.get_device_properties(0).uuid)
    actual = actual if actual.startswith('GPU-') else 'GPU-'+actual
    if actual.lower() != gpus[rank]['uuid'].lower():
        raise ValueError('诊断实际GPU与获准UUID不同')
    free,total = torch.cuda.mem_get_info()
    cap = min(13*2**29,free-2**30)
    if cap <= 0 or not torch.cuda.is_bf16_supported():
        raise MemoryError('零更新诊断的显存余量不足或BF16不可用')
    torch.cuda.set_per_process_memory_fraction(cap/total)
    torch.cuda.reset_peak_memory_stats()
    result = dict(mode=mode,state='running',optimizer_created=False,optimizer_updates=0,
        training_checkpoints=0,forward_backward_attempts=0,passes=[],
        torch=torch.__version__,cpu=psutil.cpu_count(),gpu=torch.cuda.get_device_name(0),
        gpu_count=1,precision=config['precision'],resolution=1008,
        determinism_enabled=torch.are_deterministic_algorithms_enabled(),cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'])
    began = perf_counter()
    report = root/(mode+'-report.json')

    def boundary():
        snapshot = client.snapshot()
        if time() >= deadline or snapshot.cancelled or snapshot.paused or snapshot.sample_age_seconds > 30:
            raise InterruptedError('零更新诊断达到截止、资源暂停或采样过期')
        if torch.cuda.mem_get_info()[0] < 2**30:
            raise MemoryError('诊断显存空闲低于1GiB预留')
        files = [p for p in root.rglob('*') if p.is_file()]
        if len(files)>600 or sum(p.stat().st_size for p in files)>2*2**30:
            raise RuntimeError('诊断产物超过获准范围')

    try:
        client.wait_active()
        mark = perf_counter()
        case = next(iter(config['slices']))
        source = read_json(config['manifest'])['cases'][0]
        row = selected_cases(config,[case])[0]
        if row['role'] != 'train' or 5 in row['unknown_classes']:
            raise ValueError('诊断必须使用原训练病例的已知主动脉类别')
        row.update(label=str((Path(config['data_root'])/source['label']).resolve(strict=True)),
            geometry_policy=source['geometry_policy'])
        image,label,spacing,_ = SourceReader({'technical':{'roi_xyz':None}},4*2**30).read_metadata(row)
        row['source_stamp'] = {key:[Path(row[key]).stat().st_size,Path(row[key]).stat().st_mtime_ns]
            for key in ('image','label')}
        item = dict(row=row,slice=config['slices'][case][0],classes=[5],shape_xy=list(image.shape[:2]),
            image_affine=image.affine.tolist(),label_affine=label.affine.tolist(),spacing_xyz=spacing.tolist(),role='train')
        sample = read_slice(item,config)
        result['input'] = dict(case_id=case,slice=item['slice'],volume_shape=list(image.shape),
            rgb_shape=list(sample[1].shape),prompt='aorta',source_stamps=row['source_stamp'])
        result['input_seconds'] = perf_counter()-mark
        mark = perf_counter()
        engine = MedSAM3Adapter(config,training=True)
        criterion = official_criterion(engine.model)
        parameters = {key:value for key,value in engine.model.named_parameters() if value.requires_grad}
        if not parameters or any(not key.endswith(('.lora_A','.lora_B')) for key in parameters):
            raise ValueError('诊断仅允许真实医学LoRA梯度')
        initial = {key:value.detach().cpu() for key,value in parameters.items()}
        buffers = {key:value.detach().cpu().clone() for key,value in engine.model.named_buffers()}
        result['model_load_seconds'] = perf_counter()-mark
        states = rng_state()
        first_gradients,first_rng = None,None
        for index in range(1 if mode=='strict' else 2):
            boundary()
            engine.model.zero_grad(set_to_none=True)
            restore_rng(states)
            engine.model.train()
            result['forward_backward_attempts'] += 1
            result['active_stage'] = 'forward'
            write_json(report,result)
            torch.cuda.synchronize()
            mark = perf_counter()
            value = official_loss(config,engine,criterion,sample)
            torch.cuda.synchronize()
            forward_seconds = perf_counter()-mark
            result['active_stage'] = 'backward'
            result['last_forward_loss'] = value.item()
            write_json(report,result)
            mark = perf_counter()
            value.backward()
            torch.cuda.synchronize()
            backward_seconds = perf_counter()-mark
            gradients = {key:value.grad.detach().cpu() for key,value in parameters.items() if value.grad is not None}
            if not gradients or any(not torch.isfinite(value).all() for value in gradients.values()):
                raise ValueError('诊断梯度为空或非有限')
            current_rng = rng_state()
            result['passes'].append(dict(index=index+1,loss=value.item(),forward_seconds=forward_seconds,
                backward_seconds=backward_seconds,gradient_tensors=len(gradients),
                gradient_norm=sum(value.double().square().sum().item() for value in gradients.values())**.5))
            if first_gradients is None:
                first_gradients,first_rng = gradients,current_rng
            else:
                if gradients.keys() != first_gradients.keys():
                    raise ValueError('重复反向梯度键集合不同')
                changed = [key for key,value in gradients.items() if not torch.equal(value,first_gradients[key])]
                result['repeat_comparison'] = dict(gradients_exact=not changed,changed_tensors=len(changed),
                    gradient_max_abs=max([(gradients[key]-first_gradients[key]).abs().max().item() for key in changed],default=0),
                    rng_exact=tensors_equal(first_rng,current_rng))
            del value
        result['parameters_unchanged'] = all(torch.equal(value.detach().cpu(),initial[key]) for key,value in parameters.items())
        result['buffers_unchanged'] = all(torch.equal(value.detach().cpu(),buffers[key]) for key,value in engine.model.named_buffers())
        if not result['parameters_unchanged']:
            raise ValueError('无优化器诊断期间参数发生变化')
        result.update(state='completed',active_stage='completed')
    finally:
        if result['state'] != 'completed':
            result.update(state='failed',error=str(sys.exc_info()[1]))
        result.update(seconds=perf_counter()-began,rss_bytes=psutil.Process().memory_info().rss,
            cuda_peak_allocated=torch.cuda.max_memory_allocated(),cuda_peak_reserved=torch.cuda.max_memory_reserved())
        write_json(report,result)
        stream.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode',choices=('repeat','strict'),required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--retry-admission',action='store_true')
    for key in ('manifest','cohort','data-root','case','official-root','weights'):
        parser.add_argument('--'+key)
    parser.add_argument('--slice',type=int)
    args = parser.parse_args()
    root = Path(args.output).resolve()
    if args.retry_admission:
        if args.mode!='repeat' or not (root/'scope.json').is_file():
            raise ValueError('准入重试需要原零更新诊断目录')
        if (root/'repeat-report.json').exists() or (root/'repeat-worker.log').exists():
            raise ValueError('模型进程已启动过，禁止准入重试重复计算')
    if args.mode=='repeat' and not args.retry_admission:
        if root.exists():
            raise FileExistsError('诊断目录已存在，禁止覆盖')
        root.mkdir(parents=True)
        deadline = time()+1200
        write_json(root/'scope.json',dict(deadline=deadline,cases=1,slices=1,forward_backward_max=3,
            optimizer_updates=0,artifact_files_max=600,artifact_bytes_max=2*2**30))
        manifest = read_json(args.manifest)
        source = next(row for row in manifest['cases'] if row['case_id']==args.case)
        for key in ('image','label'):
            source[key] = source['preferred_files'][key]
            path = (Path(args.data_root)/source[key]).resolve(strict=True)
            if not path.is_relative_to(Path(args.data_root).resolve()) or path.stat().st_size != source['source_bytes'][key]:
                raise ValueError('诊断原始输入登记不同')
        manifest.update(cases=[source],binding_required=False,data_root=args.data_root)
        write_json(root/'bound_manifest.json',manifest)
        project = Path(__file__).resolve().parents[1]
        base = yaml.safe_load((project/'configs/models/medsam3.yaml').read_text(encoding='utf-8'))
        official,weights = Path(args.official_root).resolve(),Path(args.weights).resolve()
        base.update(manifest=str(root/'bound_manifest.json'),cohort=str(Path(args.cohort).resolve()),
            data_root=str(Path(args.data_root).resolve()),work_root=str(root/'work'),registry_root=str(root/'resources'),
            python=sys.executable,official_root=str(official),official_config=str(official/'configs/full_lora_config.yaml'),
            base_weights=str(weights/'sam3.pt'),lora_weights=str(weights/'best_lora_weights.pt'),
            bpe_path=str(official/'sam3/assets/bpe_simple_vocab_16e6.txt.gz'),precision='bf16',
            orientation_evidence='沿用既有CHD1282共享数组索引与RAS研究约定，保留原始affine',
            intensity_evidence='沿用冻结迁移清单的HU项目假设，未认证扫描校准',
            coverage='selected',slices={args.case:[args.slice]},fixed_ram_bytes=2*2**30,
            workspace_bytes=512*2**20,estimated_vram_bytes=6*2**30,capacity_probe_bytes=13*2**29,
            worker_timeout_seconds=1200)
        base['resources'].update(cpu_threads=4,wait_seconds=90,reserve_ram_bytes=4*2**30,
            vram_reserve_bytes=2**30,memory_limit_bytes=16*2**30,share=True,gpu_count=1,batch_layout=None)
        (root/'base.yaml').write_text(yaml.safe_dump(base,allow_unicode=True),encoding='utf-8')
    scope = read_json(root/'scope.json')
    if not time() < scope['deadline']:
        raise TimeoutError('诊断固定截止已过')
    if args.mode=='strict' and (root/'strict-report.json').exists():
        raise FileExistsError('严格检查仅允许一次，禁止覆盖')
    cache_environment(root/'cache')
    from chd_segmentation.models.medsam3.config import load_config
    from chd_segmentation.models.medsam3.weights import dependencies
    from chd_segmentation.models.medsam3.environment import inspect_environment
    from chd_segmentation.models.medsam3.runtime import request
    from chd_segmentation.models.medsam3.launcher import launch
    from chd_segmentation.acceleration import ResourceSession
    config = load_config(root/'base.yaml')
    config['training'] = dict(classes=[5],batch=1,ram_limit_bytes=16*2**30)
    materials = dependencies(config)
    environment = inspect_environment(config['python'])
    write_json(root/'implementation.json',dict(worker_sha256=file_digest(Path(__file__).parents[1]/
        'src/chd_segmentation/models/medsam3/training_worker.py'),script_sha256=file_digest(__file__),
        dependencies=materials,environment=environment))
    run = root/'work'/args.mode
    config['resources']['max_wait'] = min(90,scope['deadline']-time())
    req = replace(request(config,run),stage='medsam3_numerics_'+args.mode)
    with ResourceSession(req) as session:
        launch(config,environment,session,worker,
            (config,environment,session.handle,session.allocation.gpus,str(root),args.mode,scope['deadline']),1,scope['deadline'])


if __name__ == '__main__':
    main()
