# 2026-11-29，模型未提供，代码助手3：真实输入的有界吞吐与恢复验收。
import argparse
from copy import deepcopy
from dataclasses import fields,is_dataclass
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from time import time,monotonic

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from chd_segmentation.artifacts.store import read_json,write_json,file_digest


def environment(root):
    for key,name in dict(TEMP='temporary',TMP='temporary',TMPDIR='temporary',
            TRITON_CACHE_DIR='triton',TORCHINDUCTOR_CACHE_DIR='inductor',TORCH_HOME='torch',
            HF_HOME='huggingface',MPLCONFIGDIR='matplotlib',CUDA_CACHE_PATH='cuda',XDG_CACHE_HOME='xdg').items():
        path = Path(root)/name
        path.mkdir(parents=True,exist_ok=True)
        os.environ[key] = str(path)
    os.environ.update(PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',USE_LIBUV='0',
        PYTHONIOENCODING='utf-8',PYTHONUTF8='1')


def compare(a,b):
    import torch
    import numpy as np
    if torch.is_tensor(a):
        assert torch.equal(a,b)
    elif isinstance(a,np.ndarray):
        assert np.array_equal(a,b)
    elif is_dataclass(a):
        for field in fields(a):
            compare(getattr(a,field.name),getattr(b,field.name))
    elif isinstance(a,dict):
        assert a.keys() == b.keys()
        for key in a:
            compare(a[key],b[key])
    elif isinstance(a,(list,tuple)):
        assert len(a) == len(b)
        for x,y in zip(a,b,strict=True):
            compare(x,y)
    else:
        assert a == b


def prepare(args):
    import nibabel as nib
    import numpy as np
    import torch
    import yaml
    root,project = Path(args.root),Path(__file__).resolve().parents[1]
    root.mkdir(parents=True,exist_ok=False)
    environment(root/'cache')
    write_json(root/'scope.json',dict(date='2026-11-29',model='模型未提供',identity='代码助手3',
        started=time(),deadline=time()+1800,max_files=1000,max_bytes=6*2**30,
        successful_updates_limit=2,prediction_passes_limit=3,cases=[args.train_case,args.val_case]))
    manifest = read_json(args.manifest)
    selected = [deepcopy(r) for r in manifest['cases'] if r['case_id'] in (args.train_case,args.val_case)]
    assert len(selected) == 2
    slices,stamps = {},{}
    for row in selected:
        for key in ('image','label'):
            path = (Path(args.data_root)/row['preferred_files'][key]).resolve(strict=True)
            assert path.is_relative_to(Path(args.data_root).resolve())
            assert file_digest(path) == row['sha256'][key]
            row[key] = path.relative_to(args.data_root).as_posix()
            stamps[str(path)] = [path.stat().st_size,path.stat().st_mtime_ns]
        image = nib.load(Path(args.data_root)/row['image'])
        middle = image.shape[2]//2
        slices[row['case_id']] = [middle,middle+1]
    manifest.update(cases=selected,data_root=args.data_root,binding_required=False)
    write_json(root/'bound_manifest.json',manifest)
    write_json(root/'source-stamps.json',stamps)
    base = yaml.safe_load((project/'configs/models/medsam3.yaml').read_text(encoding='utf-8'))
    official,weights = Path(args.official_root),Path(args.weights)
    base.update(manifest=str(root/'bound_manifest.json'),cohort=args.cohort,data_root=args.data_root,
        work_root=str(root/'work'),registry_root=str(root/'resources'),python=sys.executable,
        official_root=str(official),official_config=str(official/'configs/full_lora_config.yaml'),
        base_weights=str(weights/'sam3.pt'),lora_weights=str(weights/'best_lora_weights.pt'),
        bpe_path=str(official/'sam3/assets/bpe_simple_vocab_16e6.txt.gz'),precision='bf16',
        coverage='selected',slices=slices,fixed_ram_bytes=2*2**30,workspace_bytes=64*2**20,
        estimated_vram_bytes=6*2**30,worker_timeout_seconds=None)
    base['resources'].update(cpu_threads=4,gpu_count=1,batch_layout=None,wait_seconds=90,
        reserve_ram_bytes=4*2**30,vram_reserve_bytes=2**30,memory_limit_bytes=16*2**30,share=True)
    (root/'base.yaml').write_text(yaml.safe_dump(base,allow_unicode=True),encoding='utf-8')
    training = dict(base_config='base.yaml',run_dir=str(root/'work/train'),train_cases=[args.train_case],
        val_cases=[args.val_case],classes=[5],updates=2,batch=1,validate_every=20,warmup_steps=0,
        learning_rate=.00005,seed=42,workers=1,prefetch=2,prepared=None,max_seconds=None,
        ram_limit_bytes=16*2**30,vram_limit_bytes=7*2**30,cache_cases=2,save_every=100,
        save_seconds=300,log_every=20,validation_check_every=32)
    (root/'training.yaml').write_text(yaml.safe_dump(training),encoding='utf-8')
    from chd_segmentation.models.medsam3.finetune import settings,check
    from chd_segmentation.models.medsam3.training_data import read_slice,datapoint,CaseCache,PreparedSupply
    from chd_segmentation.models.medsam3.weights import import_official
    from chd_segmentation.models.medsam3.adapter import input_transform
    from chd_segmentation.acceleration import ResourceSession
    from chd_segmentation.acceleration.legacy import SessionGuard
    from chd_segmentation.models.medsam3.runtime import request
    config = settings(root/'training.yaml')
    checked = check(config)
    official_api,_,_ = import_official(config)
    torch.set_num_threads(3)
    rows = []
    with ResourceSession(request(config,root/'preprocessing')) as session:
        cache = CaseCache(root/'preprocessing/input-cache',config,SessionGuard(session.handle),root/'preprocessing')
        supply = PreparedSupply(config,official_api,cache)
        try:
            for role in ('train','val'):
                items = checked['sources'][role]
                for item in items:
                    start = monotonic()
                    sample = read_slice(item,config)
                    random.seed(42)
                    old = official_api.collate_fn_api([datapoint(config,input_transform(official_api),sample)],
                        dict_key='input',with_seg_masks=True)['input']
                    expected_rng = random.getstate()
                    random.seed(42)
                    with supply.stream([item],read_json(root/'scope.json')['deadline']) as stream:
                        new = next(iter(stream))
                    assert random.getstate() == random.Random(42).getstate()
                    random.choice((1008,))
                    assert random.getstate() == expected_rng
                    compare(old,new)
                    compare(sample,read_slice(item,config,cache))
                    rows.append(dict(role=role,slice=item['slice'],seconds=monotonic()-start,
                        input_shape=list(new.img_batch.shape),exact_cpu_batch=True,exact_rng=True))
                    del old,new,sample
        finally:
            supply.close()
    write_json(root/'preprocessing.json',dict(state='passed',samples=rows,model_loaded=False,updates=0))
    print(json.dumps(dict(state='prepared',root=str(root))))


def prediction_worker(config,handle,gpus,output,rank,world,coordinator,port):
    from chd_segmentation.acceleration.runtime import attach
    from chd_segmentation.models.medsam3.adapter import MedSAM3Adapter
    from chd_segmentation.models.medsam3.input import selected_cases,open_image,rgb_slice
    from chd_segmentation.models.medsam3.storage import mapped_image,VolumeStore,export_case
    from chd_segmentation.acceleration.legacy import SessionGuard
    import torch
    import numpy as np
    import psutil
    environment(Path(output)/'cache')
    os.environ['CUDA_VISIBLE_DEVICES'] = gpus[rank]['uuid']
    coordinator.register(rank)
    client = attach(handle)
    torch.set_num_threads(3)
    engine = MedSAM3Adapter(config)
    row = selected_cases(config,[config['test_case']])[0]
    original = open_image(row)
    guard = SessionGuard(handle)
    image = mapped_image(original,row['image'],Path(output)/'input-cache',dict(path=row['image']),guard,output)
    index = config['slices'][row['case_id']][0]
    rgb = rgb_slice(image,index,config)
    values,timings = [],[]
    for method in (engine.predict_reference,engine.predict):
        client.wait_active()
        started = monotonic()
        values.append(method(rgb,client.wait_active))
        torch.cuda.synchronize()
        timings.append(monotonic()-started)
        import numpy as np
        np.save(Path(output)/(method.__name__+'.npy'),values[-1][0],allow_pickle=False)
        write_json(Path(output)/(method.__name__+'.json'),dict(counts=values[-1][1],seconds=timings[-1]))
    a,b = values
    equal = bool(np.array_equal(a[0],b[0]))
    state = dict(requested_slices=[index],completed_slices={})
    store = VolumeStore(Path(output),original.shape,state)
    store.put(index,b[0],dict(detections=b[1]))
    store.commit()
    store.close()
    store = VolumeStore(Path(output),original.shape,read_json(Path(output)/'case.json'))
    assert np.array_equal(store.values[:,:,index],b[0])
    store.close()
    export_case(Path(output),original,state)
    write_json(Path(output)/'comparison.json',dict(state='passed' if equal and a[1]==b[1] else 'different',
        label_exact=equal,pixel_agreement=float((a[0]==b[0]).mean()),counts_reference=a[1],counts_cached=b[1],
        seconds_reference=timings[0],seconds_cached=timings[1],updates=0,prediction_passes=2,
        gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),rss_bytes=psutil.Process().memory_info().rss))


def prediction(args):
    from chd_segmentation.models.medsam3.config import load_config
    from chd_segmentation.models.medsam3.environment import inspect_environment
    from chd_segmentation.models.medsam3.launcher import launch
    from chd_segmentation.models.medsam3.runtime import request
    from chd_segmentation.acceleration import ResourceSession
    root = Path(args.root)
    environment(root/'cache')
    config = load_config(root/'base.yaml')
    config['test_case'] = args.val_case
    output = root/('prediction-comparison'+args.attempt)
    output.mkdir(exist_ok=False)
    env = inspect_environment(config['python'])
    with ResourceSession(request(config,output)) as session:
        launch(config,env,session,prediction_worker,(config,session.handle,session.allocation.gpus,str(output)),
            1,read_json(root/'scope.json')['deadline'])
    print(json.dumps(read_json(output/'comparison.json')))


def run_command(args):
    import psutil
    root = Path(args.root).resolve(strict=True)
    scope = read_json(root/'scope.json')
    environment(root/'supervisor-cache')
    began,peak,files,amount = monotonic(),0,0,0
    with (root/(args.stage_name+'.log')).open('w',encoding='utf-8') as log:
        process = subprocess.Popen(args.command,stdout=log,stderr=subprocess.STDOUT)
        owner = psutil.Process(process.pid)
        members = {owner.pid:owner.create_time()}
        try:
            while process.poll() is None:
                for child in owner.children(recursive=True):
                    members[child.pid] = child.create_time()
                active = [p for p in psutil.process_iter(['pid','create_time','memory_info'])
                    if members.get(p.pid) == p.info['create_time']]
                peak = max(peak,sum(p.info['memory_info'].rss for p in active))
                paths = list(root.rglob('*'))
                if any(p.is_symlink() for p in paths):
                    raise ValueError('测试目录出现链接')
                rows = [p for p in paths if p.is_file()]
                files,amount = max(files,len(rows)),max(amount,sum(p.stat().st_size for p in rows))
                if time() >= scope['deadline'] or amount > scope['max_bytes'] or files > scope['max_files'] or peak > 16*2**30:
                    raise RuntimeError('达到批准的测试资源边界')
                from time import sleep
                sleep(.5)
        finally:
            if process.poll() is None:
                subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],check=True,
                    stdout=subprocess.DEVNULL,stderr=subprocess.STDOUT)
                process.wait(timeout=10)
            remaining = [p for p in psutil.process_iter(['pid','create_time']) if members.get(p.pid) == p.info['create_time']]
            _,alive = psutil.wait_procs(remaining,timeout=10)
            if alive:
                raise RuntimeError('测试进程尚未退出')
            record = dict(stage=args.stage_name,seconds=monotonic()-began,exit_code=process.returncode,
                sampled_peak_group_rss_bytes=peak,peak_files=files,peak_bytes=amount,members=members)
            write_json(root/(args.stage_name+'-stage.json'),record)
    print(json.dumps(record))
    if process.returncode:
        raise RuntimeError(args.stage_name+'失败，见对应日志')


def light(args):
    import numpy as np
    import yaml
    from filelock import FileLock
    from time import sleep
    from chd_segmentation.config import DEFAULTS
    from chd_segmentation.acceleration import ResourceSession,RuntimeRequest,ResourceDemand,attach
    from chd_segmentation.models.medsam3.config import load_config
    from chd_segmentation.models.medsam3.training_data import CaseCache
    from chd_segmentation.models.medsam3.evaluation import slice_windows
    from chd_segmentation.models.medsam3.checkpoints import static_contract,hydrate
    root = Path(args.root).resolve(strict=True)
    environment(root/'light-cache')
    config = load_config(root/'base.yaml')
    config['training'] = yaml.safe_load((root/'training.yaml').read_text(encoding='utf-8'))
    cache_root = root/'preprocessing/input-cache'
    old = [p for p in cache_root.rglob('*') if p.is_file()]
    cache_bytes = sum(p.stat().st_size for p in old)
    cache = CaseCache(cache_root,config,None,root/'preprocessing')
    cache.close()
    assert not cache_root.exists()
    resources = dict(DEFAULTS['resources'],device='cpu',cpu_threads=1,cpu_processes=1,
        memory_limit_bytes=16*2**30,ram_fraction=.8,max_wait=10,reserve_ram_bytes=4*2**30)
    output = root/'resource-check'
    request = RuntimeRequest(str(output),'medsam3_lock_check',output/'registry',output,resources,
        ResourceDemand(fixed_bytes=256*2**20,cpu_slots=1))
    with ResourceSession(request) as session:
        assert session.rows
        before = session.state['sampled_monotonic']
        session.last_registry = 0
        with FileLock(str(output/'registry/.resource.lock')):
            session._sample()
            sleep(1.2)
            snapshot = attach(session.handle).snapshot()
            assert session.state['registry_delayed'] and not session.state['monitor_failed']
            assert snapshot.sampled_monotonic > before and snapshot.sample_age_seconds < 3
        session._sample()
        assert not session.state['registry_delayed']
        session.cancel.set()
        assert attach(session.handle).boundary().action == 'stop'
        sampled = session.state['peak_task_rss']
    saved = read_json(root/'work/train/contract.json')['contract']
    saved['science']['prompts'] = {int(k):v for k,v in saved['science']['prompts'].items()}
    ref = static_contract(root/'resource-check/contract',saved)
    assert hydrate(dict(contract_ref=ref),root/'resource-check/contract')['contract'] == saved
    assert [i for window in slice_windows(config['slices'][args.val_case]) for i in window] == config['slices'][args.val_case]
    write_json(root/'light.json',dict(state='passed',real_lock_contention=True,fresh_sampling=True,
        deferred_registration_retried=True,cancellation=True,static_contract_roundtrip=True,
        cache_files_removed=len(old),cache_bytes_removed=cache_bytes,peak_sampled_rss_bytes=sampled,
        whole_model_loaded=False,updates=0,first_initialization_lock_race_tested=False))
    print(json.dumps(read_json(root/'light.json')))


def finalize(args):
    import psutil
    import shutil
    root = Path(args.root).resolve(strict=True)
    scope = read_json(root/'scope.json')
    if root.name != 'medsam3-throughput-20261129' or root.parent.name != 't17':
        raise ValueError('清理范围不是获准的本轮目录')
    stages = [read_json(p) for p in root.glob('*-stage.json')]
    members = {int(pid):born for stage in stages for pid,born in stage['members'].items()}
    alive = [p.pid for p in psutil.process_iter(['pid','create_time']) if members.get(p.pid) == p.info['create_time']]
    if alive:
        raise RuntimeError('本轮测试进程尚未退出：'+str(alive))
    stamps = read_json(root/'source-stamps.json')
    assert all([Path(p).stat().st_size,Path(p).stat().st_mtime_ns] == stamp for p,stamp in stamps.items())
    copies = {'configure-check/report.json':'configure-result.json',
        'work/train/events.jsonl':'train-events.jsonl','work/train/training.log':'train-worker.log',
        'preprocessing/events.jsonl':'preprocessing-events.jsonl'}
    for source,target in copies.items():
        if (root/source).is_file():
            shutil.copyfile(root/source,root/target)
    paths = list(root.rglob('*'))
    if any(p.is_symlink() or not p.resolve().is_relative_to(root) for p in paths):
        raise ValueError('产物包含链接或越界路径')
    files = [p for p in paths if p.is_file()]
    keep = {p for p in root.iterdir() if p.is_file() and (p.suffix=='.log' or p.name.endswith('-stage.json'))}
    keep.update(root/name for name in ('scope.json','preprocessing.json','light.json','source-stamps.json',
        'configure-result.json','train-events.jsonl','preprocessing-events.jsonl'))
    disposable = [p for p in files if p not in keep]
    removed_bytes = sum(p.stat().st_size for p in disposable)
    light_result = read_json(root/'light.json')
    report = dict(date='2026-11-29',model='模型未提供',identity='代码助手3',
        state='partial_verified_candidate',scope=scope,seconds=time()-scope['started'],stages=stages,
        preprocessing=read_json(root/'preprocessing.json'),resources=light_result,
        configuration=read_json(root/'configure-result.json'),successful_model_updates=0,
        model_checkpoints=0,completed_reference_predictions=1,failed_cached_prediction_attempts=1,
        extra_reference_prediction_permission_used=False,
        untested=['training_update','cross_process_resume','pending_validation','corrected_cached_prediction',
            'volume_recovery_and_evaluation','two_process_gloo_and_queue','linux_fp32_nccl'],
        sampled_peak_group_rss_bytes=max(s['sampled_peak_group_rss_bytes'] for s in stages),
        preprocessing_rss_peak=None,gpu_peak=None,memory_measurement='阶段进程组定时采样，非OS硬限制；预处理与显存峰值未测量',
        peak_artifact_files=max([len(files)]+[s['peak_files'] for s in stages]),
        peak_artifact_bytes=max([sum(p.stat().st_size for p in files)]+[s['peak_bytes'] for s in stages]),
        source_stamps_unchanged=len(stamps),processes_exited=True)
    report['cleanup'] = dict(final_files=len(disposable),final_bytes=removed_bytes,
        cache_files=light_result['cache_files_removed'],cache_bytes=light_result['cache_bytes_removed'],
        configuration_generated_files_removed=6,configuration_final_pair_bytes=report['configuration']['freed_bytes'],
        configuration_earlier_pair_bytes=None)
    write_json(root/'report.json',report)
    write_json(root/'cleanup-plan.json',dict(files=[dict(path=str(p),bytes=p.stat().st_size) for p in disposable]))
    for path in disposable:
        path.unlink()
    for directory in sorted((p for p in paths if p.is_dir()),key=lambda p:len(p.parts),reverse=True):
        directory.rmdir()
    retained = [p for p in root.iterdir() if p.is_file()]
    size = sum(p.stat().st_size for p in retained)
    if size > 20*2**20:
        raise RuntimeError('保留记录超过批准范围')
    write_json(root/'cleanup.json',dict(state='completed',processes_exited=True,
        final_removed_files=len(disposable),final_freed_bytes=removed_bytes,
        cache_removed_files=light_result['cache_files_removed'],cache_freed_bytes=light_result['cache_bytes_removed'],
        retained_files_before_cleanup_receipt=len(retained),retained_bytes_before_cleanup_receipt=size,
        retention='日志与报告保留至用户主动删除'))
    print(json.dumps(read_json(root/'cleanup.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=('prepare','prediction','run','light','finalize'))
    parser.add_argument('--root',required=True)
    parser.add_argument('--manifest')
    parser.add_argument('--cohort')
    parser.add_argument('--data-root')
    parser.add_argument('--official-root')
    parser.add_argument('--weights')
    parser.add_argument('--train-case')
    parser.add_argument('--val-case')
    parser.add_argument('--stage-name')
    parser.add_argument('--attempt',default='')
    parser.add_argument('--command',nargs=argparse.REMAINDER)
    args = parser.parse_args()
    {'prepare':prepare,'prediction':prediction,'run':run_command,'light':light,'finalize':finalize}[args.mode](args)
