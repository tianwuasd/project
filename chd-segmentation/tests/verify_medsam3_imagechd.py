# 2026-11-29，模型未提供，代码助手3：真实ImageCHD两例的有界接口及运行验收。
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from time import time,monotonic

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from chd_segmentation.artifacts.store import read_json,write_json,file_digest
from verify_medsam3_throughput import environment,run_command


def prepare(args):
    import nibabel as nib
    import yaml
    from chd_segmentation.models.medsam3.configure import generate
    from chd_segmentation.models.medsam3.finetune import settings
    root = Path(args.root).resolve()
    root.mkdir(parents=True,exist_ok=False)
    environment(root/'cache')
    began = time()
    write_json(root/'scope.json',dict(date='2026-11-29',model='模型未提供',identity='代码助手3',
        started=began,deadline=began+1800,max_files=1000,max_bytes=6*2**30,cases=[args.train_case,args.val_case],
        max_updates=2,max_prediction_slices=1))
    source = read_json(args.manifest)
    source['cases'] = [r for r in source['cases'] if r['case_id'] in (args.train_case,args.val_case)]
    assert len(source['cases'])==2
    data = Path(args.data_root).resolve(strict=True)
    stamps,slices = {},{}
    for row in source['cases']:
        for name in ('image','label'):
            path = (data/row['preferred_files'][name]).resolve(strict=True)
            assert path.is_relative_to(data) and file_digest(path)==row['sha256'][name]
            row[name] = path.relative_to(data).as_posix()
            stamps[str(path)] = [path.stat().st_size,path.stat().st_mtime_ns]
        image = nib.load(data/row['image'])
        k = image.shape[2]//2
        slices[row['case_id']] = [k,k+1]
    source.update(data_root=str(data),binding_required=False)
    inputs = root/'inputs'
    write_json(inputs/'manifest.json',source)
    write_json(root/'source-stamps.json',stamps)
    host = root/'host'
    host.mkdir()
    arguments = dict(manifest=str(inputs/'manifest.json'),cohort=args.cohort,python=sys.executable,
        official_root=args.official_root,weights_dir=args.weights,dataset='imagechd',fold=0)
    generated = generate(host,**arguments)
    assert generated['cases']==dict(train=1,val=1) and len(generated['created'])==2
    assert not generate(host,**arguments)['created']
    original_base,original_train = map(Path,generated['files'])
    base = yaml.safe_load(original_base.read_text(encoding='utf-8'))
    training = yaml.safe_load(original_train.read_text(encoding='utf-8'))
    assert base['dataset']=='imagechd' and base['geometry_policy']=='matching_affine_author_spacing'
    assert training['classes']==list(range(1,8))
    base.update(work_root=str(root/'work'),registry_root=str(root/'resources'),precision='bf16',
        coverage='selected',slices=slices,fixed_ram_bytes=2*2**30,workspace_bytes=128*2**20,
        estimated_vram_bytes=6*2**30,prompt_batch_size=2)
    base['resources'].update(cpu_threads=4,gpu_count=1,batch_layout=None,share=True,wait_seconds=20,
        memory_limit_bytes=16*2**30,reserve_ram_bytes=4*2**30,vram_reserve_bytes=2**30)
    training.update(base_config='base.yaml',run_dir=str(root/'work/train'),classes=[6],batch=1,updates=2,
        warmup_steps=0,workers=1,prefetch=2,max_seconds=None,ram_limit_bytes=16*2**30,vram_limit_bytes=7*2**30)
    (root/'base.yaml').write_text(yaml.safe_dump(base,allow_unicode=True),encoding='utf-8')
    (root/'training.yaml').write_text(yaml.safe_dump(training,allow_unicode=True),encoding='utf-8')
    config = settings(root/'training.yaml')
    assert config['prompts'][5]=='myocardium' and config['prompts'][6]=='aorta' and config['prompts'][7]=='pulmonary artery'
    write_json(root/'configuration.json',dict(state='passed',dataset='imagechd',fold=0,
        generated=generated,slices=slices,training_classes=[6],prediction_classes=list(config['prompts'])))
    print(json.dumps(dict(state='prepared',seconds=time()-began)))


def preprocessing(args):
    import numpy as np
    from chd_segmentation.models.medsam3.finetune import settings
    from chd_segmentation.models.medsam3.datasets import inputs,prompts
    from chd_segmentation.models.medsam3.training_data import entries,read_slice,CaseCache
    from chd_segmentation.models.medsam3.input import selected_cases,open_image,source_record
    from chd_segmentation.models.medsam3.resume import science,SCIENCE_FIELDS
    from chd_segmentation.datasets.splits import apply_split
    from chd_segmentation.acceleration import ResourceSession,ResourceDemand,RuntimeRequest
    from chd_segmentation.acceleration.legacy import SessionGuard
    from chd_segmentation.config import DEFAULTS
    root = Path(args.root).resolve(strict=True)
    environment(root/'cache')
    config = settings(root/'training.yaml')
    manifest = inputs(config)
    assert [r['roles'] for r in manifest['cases'] if r['case_id']==args.train_case]==[['train']]
    assert [r['roles'] for r in manifest['cases'] if r['case_id']==args.val_case]==[['validation']]
    sources = entries(config,dict(config['training'],classes=list(range(1,8))))
    assert all(len(items)==2 for items in sources.values())
    record = science(config)
    assert record['labels'][5:]==['Myo','AO','PA'] and record['split']['fold']==0
    chd = dict(config,dataset='chd1282',prompts=prompts('chd1282'),geometry_policy='shared_index_excel')
    assert science(chd)=={key:chd[key] for key in SCIENCE_FIELDS}
    assert prompts('chd1282')[5]=='aorta' and prompts('chd1282')[7]=='myocardium'
    resources = dict(DEFAULTS['resources'],device='cpu',cpu_threads=1,cpu_processes=1,max_wait=20,
        memory_limit_bytes=16*2**30,ram_fraction=.8,reserve_ram_bytes=4*2**30)
    output = root/'preprocessing'
    request = RuntimeRequest(str(output),'medsam3_imagechd_input',root/'cpu-resources',output,
        resources,ResourceDemand(fixed_bytes=256*2**20,cpu_slots=1))
    results = []
    with ResourceSession(request) as session:
        cache = CaseCache(output/'input-cache',config,SessionGuard(session.handle),output)
        try:
            for role,items in sources.items():
                for item in items:
                    start = monotonic()
                    old = read_slice(item,config)
                    new = read_slice(item,config,cache)
                    assert np.array_equal(old[1],new[1]) and np.array_equal(old[2],new[2])
                    assert old[1].dtype==np.uint8 and set(np.unique(old[2]))<=set(range(8))
                    results.append(dict(role=role,case_id=item['row']['case_id'],slice=item['slice'],
                        rgb_shape=list(old[1].shape),label_values=np.unique(old[2]).tolist(),
                        exact_cached_arrays=True,seconds=monotonic()-start,
                        label_pixels={str(k):int((old[2]==k).sum()) for k in range(1,8)}))
                    del old,new
        finally:
            cache.close()
        peak = session.state['peak_task_rss']
    row = selected_cases(config,[args.val_case])[0]
    source = source_record(row,open_image(row),config)
    assert source['geometry_policy']=='matching_affine_author_spacing' and source['research_affine'] is None
    assert source['orientation']=='source_array_axes_unverified'
    write_json(root/'preprocessing.json',dict(state='passed',samples=results,split=manifest['split_source'],
        scientific_dataset=record['dataset'],chd_legacy_science_fields_preserved=True,
        geometry=source,peak_sampled_rss_bytes=peak,model_updates=0,model_loaded=False))
    print(json.dumps(dict(state='passed',slices=len(results),model_updates=0)))


def model(args):
    import psutil
    from chd_segmentation.models.medsam3.finetune import settings,run
    from chd_segmentation.models.medsam3.runtime import predict
    from chd_segmentation.models.medsam3.evaluation import evaluate
    from chd_segmentation.acceleration.host import host_capacity
    from chd_segmentation.acceleration.memory import system_headroom
    root = Path(args.root).resolve(strict=True)
    environment(root/'cache')
    config = settings(root/'training.yaml')
    free,_ = system_headroom(host_capacity(),.8,4*2**30)
    if free<4*2**30:
        write_json(root/'model.json',dict(state='not_tested_resource_headroom',headroom_bytes=free,
            minimum_headroom_bytes=4*2**30,training_updates=0,prediction_slices=0))
        print(json.dumps(read_json(root/'model.json')))
        return
    deadline = read_json(root/'scope.json')['deadline']
    first = run(config,'train',stop_after=1,deadline=deadline)
    assert first['step']==1
    write_json(root/'model.json',dict(state='first_update_completed',training_updates=1,prediction_slices=0))
    second = run(config,'train',resume=True,stop_after=1,deadline=deadline)
    assert second['step']==2
    write_json(root/'model.json',dict(state='training_completed',training_updates=2,prediction_slices=0))
    config = deepcopy(config)
    config.pop('training')
    config['lora_weights'] = str(root/'work/train/best_lora_weights.pt')
    config['slices'][args.val_case] = config['slices'][args.val_case][:1]
    output = root/'work/prediction'
    predicted = predict(config,[args.val_case],output,stop_after=1)
    evaluated = evaluate(config,[args.val_case],output)
    assert predicted['new_slices']==1
    write_json(root/'model.json',dict(state='passed',training_updates=2,prediction_slices=1,
        training=second,prediction=predicted,evaluation=evaluated))
    print(json.dumps(dict(state='passed',training_updates=2,prediction_slices=1)))


def reject(args):
    import yaml
    from chd_segmentation.models.medsam3.config import load_config,PROMPTS
    from chd_segmentation.models.medsam3.finetune import settings
    from chd_segmentation.models.medsam3.datasets import inputs
    from chd_segmentation.datasets.splits import apply_split
    root = Path(args.root)
    environment(root/'cache')
    if args.invalid=='subset':
        config = settings(root/'training.yaml')
        manifest = inputs(config)
        apply_split(manifest,dict(fold=0,split=dict(path=config['cohort'],format='auto',id_field='case_id',unit='auto')))
    else:
        name = 'training.yaml' if args.invalid=='class' else 'base.yaml'
        value = yaml.safe_load((root/name).read_text(encoding='utf-8'))
        if args.invalid=='class':
            value['classes'] = [8]
        elif args.invalid=='prompt':
            value['prompts'] = PROMPTS
        else:
            value['geometry_policy'] = 'shared_index_excel'
        path = root/('invalid-'+args.invalid+'.yaml')
        path.write_text(yaml.safe_dump(value),encoding='utf-8')
        (settings if args.invalid=='class' else load_config)(path)
    raise AssertionError('无效配置未被拒绝')


def negatives(args):
    root = Path(args.root).resolve(strict=True)
    environment(root/'cache')
    checks = []
    for kind in ('subset','class','prompt','geometry'):
        result = subprocess.run([sys.executable,'-B',__file__,'reject','--root',str(root),'--invalid',kind],
            capture_output=True,text=True,encoding='utf-8',timeout=20)
        (root/('reject-'+kind+'.log')).write_text(result.stdout+result.stderr,encoding='utf-8')
        assert result.returncode!=0 and 'ValueError' in result.stderr and '无效配置未被拒绝' not in result.stderr
        checks.append(kind)
    write_json(root/'negatives.json',dict(state='passed',rejected=checks,training_updates=0))
    print(json.dumps(dict(state='passed',rejected=checks)))


def contract_check(args):
    from chd_segmentation.models.medsam3.finetune import settings
    from chd_segmentation.models.medsam3.training_data import entries
    from chd_segmentation.models.medsam3.resume import scientific_contract
    from chd_segmentation.models.medsam3.weights import dependencies
    from chd_segmentation.models.medsam3.checkpoints import static_contract,hydrate
    root = Path(args.root)
    environment(root/'cache')
    config = settings(root/'training.yaml')
    contract = scientific_contract(config,dict(sources=entries(config,config['training']),dependencies=dependencies(config)))
    reference = static_contract(root/'contract-check',contract)
    assert hydrate(dict(contract_ref=reference),root/'contract-check')['contract']==contract
    write_json(root/'contract.json',dict(state='passed',dataset=contract['science']['dataset'],
        split=contract['science']['split'],labels=contract['science']['labels'],training_updates=0,model_loaded=False))
    print(json.dumps(dict(state='passed',static_contract_roundtrip=True)))


def finalize(args):
    import psutil
    import shutil
    root = Path(args.root).resolve(strict=True)
    if root.name!='medsam3-imagechd-20261129' or root.parent.name!='t17':
        raise ValueError('清理目录不属于已授权批次')
    scope = read_json(root/'scope.json')
    stages = [read_json(p) for p in root.glob('*-stage.json')]
    members = {int(pid):birth for stage in stages for pid,birth in stage['members'].items()}
    alive = [p.pid for p in psutil.process_iter(['pid','create_time']) if members.get(p.pid)==p.info['create_time']]
    if alive:
        raise RuntimeError('本轮测试进程尚未退出')
    stamps = read_json(root/'source-stamps.json')
    assert all([Path(p).stat().st_size,Path(p).stat().st_mtime_ns]==stamp for p,stamp in stamps.items())
    event_path = root/'preprocessing/events.jsonl'
    if event_path.is_file():
        shutil.copyfile(event_path,root/'preprocessing-events.jsonl')
    paths = list(root.rglob('*'))
    if any(p.is_symlink() or not p.resolve().is_relative_to(root) for p in paths):
        raise ValueError('测试产物存在链接或越界路径')
    files = [p for p in paths if p.is_file()]
    keep = {p for p in root.iterdir() if p.is_file() and p.suffix in ('.json','.jsonl','.log')}
    disposable = [p for p in files if p not in keep]
    removed_bytes = sum(p.stat().st_size for p in disposable)
    result = dict(date='2026-11-29',model='模型未提供',identity='代码助手3',state='partial_passed',
        scope=scope,seconds=time()-scope['started'],stages=stages,
        configuration=read_json(root/'configuration.json'),inputs=read_json(root/'preprocessing.json'),
        negative_checks=read_json(root/'negatives.json'),contract=read_json(root/'contract.json'),
        model_result=read_json(root/'model.json'),training_updates=0,prediction_slices=0,
        untested=['official_collator','model_training_resume','model_prediction_evaluation','missing_myo_training',
            'all_folds','server_fp32_nccl','long_term_throughput'],
        model_vram_peak=None,source_files_unchanged=len(stamps),processes_exited=True,
        peak_artifact_bytes=max(s['peak_bytes'] for s in stages),peak_artifact_files=max(s['peak_files'] for s in stages),
        final_cleanup_files=len(disposable),final_cleanup_bytes=removed_bytes,
        mapping_cache_cleanup='CaseCache.close已自动清理；该阶段删除字节未单独测量')
    write_json(root/'report.json',result)
    write_json(root/'cleanup-plan.json',dict(files=[dict(path=str(p),bytes=p.stat().st_size) for p in disposable]))
    for path in disposable:
        path.unlink()
    for directory in sorted((p for p in paths if p.is_dir()),key=lambda p:len(p.parts),reverse=True):
        directory.rmdir()
    retained = [p for p in root.iterdir() if p.is_file()]
    size = sum(p.stat().st_size for p in retained)
    if size>20*2**20:
        raise RuntimeError('保留记录超过授权上限')
    write_json(root/'cleanup.json',dict(state='completed',processes_exited=True,removed_files=len(disposable),
        freed_bytes=removed_bytes,retained_files_before_receipt=len(retained),retained_bytes_before_receipt=size,
        retention='仅日志报告，保留至用户主动删除'))
    print(json.dumps(read_json(root/'cleanup.json')))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=('prepare','preprocessing','model','run','reject','negatives','contract','finalize'))
    parser.add_argument('--root',required=True)
    for field in ('manifest','cohort','data-root','official-root','weights','train-case','val-case','stage-name'):
        parser.add_argument('--'+field)
    parser.add_argument('--command',nargs=argparse.REMAINDER)
    parser.add_argument('--invalid',choices=('subset','class','prompt','geometry'))
    args = parser.parse_args()
    dict(prepare=prepare,preprocessing=preprocessing,model=model,run=run_command,reject=reject,negatives=negatives,contract=contract_check,finalize=finalize)[args.mode](args)
