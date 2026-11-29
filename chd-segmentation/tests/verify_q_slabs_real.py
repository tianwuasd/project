import argparse
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from time import perf_counter
from unittest import TestCase

ROOT = Path('D:/projects/back/t17/chd-q-slab-20261129')
NAMES = ['ct_1126','ct_1161']
os.environ.update(CHD_Q_MEMORY_TEST_ROOT=str(ROOT),PYTHONDONTWRITEBYTECODE='1',
    CHD_RUNTIME_DIR=str(ROOT/'runtime'),TEMP=str(ROOT/'system-temp'),TMP=str(ROOT/'system-temp'),
    MPLCONFIGDIR=str(ROOT/'system-temp/matplotlib'),USE_LIBUV='0')


def dependencies():
    global np,psutil,torch,bundles,prepare,CaseDataset,read_json,write_json,DEFAULTS
    global ResourceSession,RuntimeRequest,ResourceDemand,SessionGuard,Preparation
    global LocalWorkspace,frozen_plan,ValidationWorkspace,window_probabilities,slab_probabilities
    global validity,localizer_forward,LayerInference,bounded_candidates,preparation_options
    from verify_q_local_memory_real import bundles,prepare
    import numpy as np
    import psutil
    import torch
    from chd_segmentation.data.dataset import CaseDataset
    from chd_segmentation.artifacts.store import read_json,write_json
    from chd_segmentation.config import DEFAULTS
    from chd_segmentation.acceleration import ResourceSession,RuntimeRequest,ResourceDemand
    from chd_segmentation.acceleration.legacy import SessionGuard
    from chd_segmentation.models.q_route1.preparation import Preparation,preparation_options
    from chd_segmentation.models.q_route1.local_inputs import LocalWorkspace,frozen_plan
    from chd_segmentation.models.q_route1.validation_store import ValidationWorkspace
    from chd_segmentation.prediction.blocks import window_probabilities
    from chd_segmentation.prediction.slabs import slab_probabilities
    from chd_segmentation.models.q_route1.validation import validity
    from chd_segmentation.models.q_route1.validation_network import localizer_forward,LayerInference
    from chd_segmentation.models.q_route1.validation_candidates import bounded_candidates


@contextmanager
def measured(result):
    process,stopped = psutil.Process(),threading.Event()
    result['baseline_rss_bytes'] = process.memory_info().rss
    result['peak_rss_bytes'] = result['baseline_rss_bytes']
    began = perf_counter()
    io = process.io_counters()
    def sample():
        while not stopped.wait(.025):
            result['peak_rss_bytes'] = max(result['peak_rss_bytes'],process.memory_info().rss)
    monitor = threading.Thread(target=sample)
    monitor.start()
    try:
        yield
    finally:
        stopped.set()
        monitor.join()
        result['seconds'] = perf_counter()-began
        result['incremental_peak_bytes'] = result['peak_rss_bytes']-result['baseline_rss_bytes']
        result['process_write_bytes'] = process.io_counters().write_bytes-io.write_bytes


def common():
    return dict(resources=dict(DEFAULTS['resources'],device='cpu',cpu_threads=4,cpu_processes=1,
        workers=0,max_workers=1,max_readers=1,memory_limit_bytes=8*2**30,reserve_ram_bytes=256*2**20,
        ram_fraction=.8,max_wait=60,poll_seconds=.1))


def request(root):
    return RuntimeRequest(str(root),'slab-test',root/'resources',root/'resource-log',common()['resources'],
        ResourceDemand(fixed_bytes=2*2**30,cpu_slots=1,local_batches=[1]))


def outputs(bundle,entry,workspace,probability):
    if 'counts' in workspace.maps:
        workspace.drop(workspace.maps['counts'])
    valid = validity(entry,workspace,False)
    logits,features = localizer_forward(bundle.locator,entry['image'],valid,bundle.device,workspace)
    workspace.drop(valid)
    heat = LayerInference(workspace,bundle.device).unary(logits,torch.sigmoid)
    workspace.drop(logits)
    candidates = bounded_candidates(heat,entry['label'].shape,workspace,(4,4,8),.2,.8)
    return np.array(probability,copy=True),np.array(features,copy=True),[asdict(c) for c in candidates]


def compare(args):
    root = ROOT/'compare'
    root.mkdir(exist_ok=True)
    prepared = read_json(ROOT/'prepared.json')
    bundle,_ = bundles(root,prepared,args.pretrained,NAMES)
    bundle.config['cpu_preparation'] = dict(enabled=True,max_threads=4,block_bytes=16*2**20,max_block_bytes=64*2**20)
    dataset = CaseDataset(prepared,dict(cache_bytes=0))
    result = dict(cases=[],optimizer_updates=0,cuda_available=torch.cuda.is_available(),linux_advice_tested=False)
    with ResourceSession(request(root)) as session,SessionGuard(session.handle) as guard:
        guard.config = common()
        bundle.training_guard = guard
        for name in NAMES:
            torch.set_num_threads(1)
            entry = dataset.get(name)
            config = dict(bundle.config,work_root=str(root),run_dir=str(root/'log'))
            identity = dict(case=name,case_id=name)
            row = dict(case_id=name,shape=list(entry['label'].shape))
            with guard.admit(512*2**20,label='reference'),measured(row.setdefault('reference',{})), \
                    ValidationWorkspace(config,identity,16*2**20,guard,storage='disk') as work:
                p = window_probabilities(entry['image'],bundle.base,bundle.spec['patch'],11,
                    dict(overlap=.5,blend='gaussian',window_batch=1),bundle.device,work)
                expected = outputs(bundle,entry,work,p)
                del p
            plan = frozen_plan(entry['image'].shape[1:],bundle.spec['patch'],
                               preparation_options(bundle.config['cpu_preparation']),0)
            directory = root/name
            directory.mkdir(exist_ok=True)
            with guard.admit(plan['fixed_bytes'],label='slab-test'),measured(row.setdefault('slabs',{})), \
                    LocalWorkspace(config,identity,16*2**20,guard,directory=directory,storage='disk',
                                   array_budget_bytes=plan['array_bytes']) as work:
                runtime = Preparation(bundle.config,guard,entry,stage='local')
                try:
                    torch.set_num_threads(1)
                    assert runtime.executor.cpu.request(4)>=3
                    runtime.executor.companion_threads = 2
                    p = slab_probabilities(entry['image'],bundle.base,bundle.spec['patch'],11,
                        dict(overlap=.5,blend='gaussian',window_batch=1),bundle.device,work,runtime,
                        plan['slab_bytes'],prefetch=True,asynchronous=True)
                    reopened = np.load(work.path/'logits.npy',allow_pickle=False)
                    np.testing.assert_array_equal(reopened,work.maps['logits'])
                    del reopened
                    work.computing(runtime,4)
                    actual = outputs(bundle,entry,work,p)
                    row['slabs']['peak_layer_array_bytes'] = work.peak_array_bytes
                    assert work.peak_array_bytes<=plan['array_bytes']
                    del p
                    row['slabs']['cpu_blocks'] = runtime.executor.metrics()
                finally:
                    runtime.executor.close()
            for key,a,b in zip(('probability','features'),expected[:2],actual[:2]):
                np.testing.assert_allclose(a,b,atol=5e-5,rtol=5e-4)
                row[key+'_max_error'] = float(np.abs(a-b).max())
            assert expected[2]==actual[2]
            if name==NAMES[1]:
                from chd_segmentation.acceleration.host import host_capacity
                low = root/'low-cpu'
                low.mkdir(exist_ok=True)
                with guard.admit(plan['fixed_bytes'],label='low-cpu-slab'), \
                        LocalWorkspace(config,identity,16*2**20,guard,directory=low,storage='disk',
                                       array_budget_bytes=plan['array_bytes']) as work:
                    runtime = Preparation(bundle.config,guard,entry,stage='local')
                    try:
                        assert runtime.executor.cpu.request(4)>=3
                        runtime.executor.companion_threads = 2
                        runtime.config['resources'] = dict(runtime.config['resources'],
                            cpu_fraction=min(.8,2.5/host_capacity()['cores']))
                        p = slab_probabilities(entry['image'],bundle.base,bundle.spec['patch'],11,
                            dict(overlap=.5,blend='gaussian',window_batch=1),bundle.device,work,runtime,
                            plan['slab_bytes'],prefetch=True,asynchronous=True)
                        np.testing.assert_allclose(p,expected[0],atol=5e-5,rtol=5e-4)
                        row['low_cpu_completion'] = runtime.executor.metrics()
                        del p
                    finally:
                        runtime.executor.close()
            with measured(row.setdefault('public_cache',{})):
                p,f,c = bundle.frozen(entry)
                np.testing.assert_allclose(np.asarray(p)[0],expected[0],atol=5e-5,rtol=5e-4)
                np.testing.assert_allclose(np.asarray(f)[0],expected[1],atol=5e-5,rtol=5e-4)
                np.testing.assert_allclose(np.asarray(p)[0],expected[0],atol=5e-5,rtol=5e-4)
                np.testing.assert_allclose(np.asarray(f)[0],expected[1],atol=5e-5,rtol=5e-4)
                assert [asdict(x) for x in c]==expected[2]
                bundle.clear_frozen()
                p,f,c = bundle.frozen(entry)
                assert [asdict(x) for x in c]==expected[2]
                bundle.clear_frozen()
                del p,f,c
            row['slabs']['voxels_per_second'] = int(np.prod(entry['label'].shape))/row['slabs']['seconds']
            row['expected_probability_write_bytes'] = int(np.prod(np.maximum(entry['label'].shape,bundle.spec['patch'])))*44
            result['cases'].append(row)
        session.cancel.set()
        with TestCase().assertRaises(InterruptedError):
            with guard.admit(1,label='cancelled-slab'):
                raise AssertionError('取消后不能进入计算')
        session.cancel.clear()
        result['cancellation_checked'] = True
    write_json(ROOT/'compare.json',result)


def cuda_check(args):
    from chd_segmentation.prediction.frozen_windows import select_window_batch
    from chd_segmentation.acceleration.registry import inventory
    root = ROOT/'cuda'
    root.mkdir(exist_ok=True)
    prepared = read_json(ROOT/'prepared.json')
    bundle,_ = bundles(root,prepared,args.pretrained,NAMES)
    cfg = common()
    cfg['resources']['device'] = 'cuda'
    cfg['resources']['precision'] = 'fp32'
    gpus = inventory(owned_pids=[os.getpid()],resources=cfg['resources'])
    if not any(not g['busy'] and g['free']>=cfg['resources']['vram_reserve_bytes'] for g in gpus):
        write_json(ROOT/'cuda.json',dict(state='not_run',reason='没有满足预留且空闲的本地显卡',inventory=gpus,
                                      optimizer_updates=0,oom_triggered=False))
        return
    demand = ResourceDemand(fixed_bytes=2*2**30,cpu_slots=4,gpu_count=1,local_batches=[1])
    req = RuntimeRequest(str(root),'slab-cuda-test',root/'resources',root/'resource-log',cfg['resources'],demand)
    result = dict(optimizer_updates=0,cases=[],oom_triggered=False)
    with ResourceSession(req) as session,SessionGuard(session.handle) as guard:
        guard.config = cfg
        device = torch.device('cuda',int(session.gpus[0]['index']))
        bundle.base.to(device)
        torch.cuda.reset_peak_memory_stats(device)
        dataset = CaseDataset(prepared,dict(cache_bytes=0))
        entry = dataset.get(NAMES[0])
        config = dict(bundle.config,work_root=str(root),run_dir=str(root/'log'))
        identity = dict(case=NAMES[0],case_id=NAMES[0])
        batch = select_window_batch(device,bundle.spec['patch'],11,2**30)
        plan = frozen_plan(entry['image'].shape[1:],bundle.spec['patch'],preparation_options({}),0,batch)
        values = []
        for mode in ('reference','slabs'):
            torch.cuda.reset_peak_memory_stats(device)
            row = dict(mode=mode,window_batch=1 if mode=='reference' else batch)
            directory = root/mode
            directory.mkdir(exist_ok=True)
            workspace = LocalWorkspace(config,identity,16*2**20,guard,directory=directory,storage='disk',array_budget_bytes=plan['array_bytes'])
            with guard.admit(plan['fixed_bytes']+32*2**20,label='cuda-test'),measured(row),workspace as work:
                if mode=='reference':
                    p = window_probabilities(entry['image'],bundle.base,bundle.spec['patch'],11,
                        dict(overlap=.5,blend='gaussian',window_batch=1),device,work)
                else:
                    p = slab_probabilities(entry['image'],bundle.base,bundle.spec['patch'],11,
                        dict(overlap=.5,blend='gaussian',window_batch=batch),device,work,None,
                        plan['slab_bytes'],prefetch=True,asynchronous=True)
                values.append(np.array(p,copy=True))
                del p
            result['cases'].append(row)
            row['peak_allocated_vram_bytes'] = torch.cuda.max_memory_allocated(device)
            row['peak_reserved_vram_bytes'] = torch.cuda.max_memory_reserved(device)
        result.update(state='evaluated',case_id=NAMES[0],device=torch.cuda.get_device_name(device),
            max_error=float(np.abs(values[0]-values[1]).max()),
            peak_allocated_vram_bytes=torch.cuda.max_memory_allocated(device),
            peak_reserved_vram_bytes=torch.cuda.max_memory_reserved(device))
        write_json(ROOT/'cuda.json',result)
        np.testing.assert_allclose(*values,atol=5e-5,rtol=5e-4)
        result['state'] = 'passed'
        del values
        from monai.data.utils import dense_patch_slices,compute_importance_map
        from chd_segmentation.prediction.blocks import window_inputs
        from chd_segmentation.prediction.frozen_windows import weighted_windows
        patch = tuple(bundle.spec['patch'])
        shape = tuple(entry['image'].shape[1:])
        windows = dense_patch_slices(shape,patch,tuple(n//2 for n in patch))[:8]
        array = window_inputs(entry['image'],windows,(0,0,0),shape)
        weight = compute_importance_map(patch,mode='gaussian',device=device,dtype=torch.float32)
        with guard.admit(plan['pipeline_bytes'],label='real-cuda-oom'):
            single = result['cases'][0]['peak_allocated_vram_bytes']
            multiple = result['cases'][1]['peak_allocated_vram_bytes']
            limit = single+max(8*2**20,(multiple-single)//2)
            total = torch.cuda.get_device_properties(device).total_memory
            torch.cuda.empty_cache()
            torch.cuda.set_per_process_memory_fraction(limit/total,device)
            try:
                pieces,batches = [],[]
                for _,value,applied in weighted_windows(array,bundle.base,weight,device,11,patch,8):
                    pieces.append(value)
                    batches.append(applied)
                actual = np.concatenate(pieces,axis=0)
                expected = np.concatenate([value for _,value,_ in weighted_windows(
                    array,bundle.base,weight,device,11,patch,1)],axis=0)
                result['oom_check'] = dict(allocator_limit_bytes=limit,applied_batches=batches,
                    max_error=float(np.abs(actual-expected).max()),recovered=min(batches)<8)
                write_json(ROOT/'cuda.json',result)
                np.testing.assert_allclose(actual,expected,atol=5e-5,rtol=5e-4)
                assert result['oom_check']['recovered']
                result['oom_triggered'] = True
            finally:
                torch.cuda.set_per_process_memory_fraction(1.,device)
                torch.cuda.empty_cache()
    write_json(ROOT/'cuda.json',result)


def edge_check(args):
    settings = preparation_options(dict(block_bytes=16*2**20,max_block_bytes=64*2**20))
    tiny = frozen_plan((1,1,1),(256,256,256),settings,8*2**30)
    assert tiny['array_bytes']>=256**3*48
    root = ROOT/'edges'
    root.mkdir(exist_ok=True)
    prepared = read_json(ROOT/'prepared.json')
    bundle,_ = bundles(root,prepared,args.pretrained,NAMES)
    bundle.config['cpu_preparation'] = dict(enabled=True,max_threads=2,block_bytes=16*2**20,max_block_bytes=64*2**20)
    entry = CaseDataset(prepared,dict(cache_bytes=0)).get(NAMES[1])
    plan = frozen_plan(entry['image'].shape[1:],bundle.spec['patch'],settings,0)
    config = dict(bundle.config,work_root=str(root),run_dir=str(root/'log'))
    identity = dict(case=NAMES[1],case_id=NAMES[1])
    result = dict(optimizer_updates=0,paths=[])
    values = []
    with ResourceSession(request(root)) as session,SessionGuard(session.handle) as guard:
        guard.config = common()
        for asynchronous in (False,True):
            directory = root/str(asynchronous)
            directory.mkdir(exist_ok=True)
            row = dict(asynchronous=asynchronous)
            with guard.admit(plan['fixed_bytes'],label='slab-edges'),measured(row), \
                    LocalWorkspace(config,identity,16*2**20,guard,directory=directory,storage='disk',
                                   array_budget_bytes=plan['array_bytes']) as work:
                runtime = Preparation(bundle.config,guard,entry,stage='local')
                try:
                    assert runtime.executor.cpu.request(2)==2
                    runtime.executor.companion_threads = 2 if asynchronous else 0
                    p = slab_probabilities(entry['image'],bundle.base,bundle.spec['patch'],11,
                        dict(overlap=.5,blend='gaussian',window_batch=4),bundle.device,work,runtime,
                        plan['slab_bytes'],prefetch=True,asynchronous=asynchronous)
                    values.append(np.array(p,copy=True))
                    del p
                    row['cpu_blocks'] = runtime.executor.metrics()
                finally:
                    runtime.executor.close()
            result['paths'].append(row)
        np.testing.assert_allclose(*values,atol=5e-5,rtol=5e-4)
        result['serial_async_max_error'] = float(np.abs(values[0]-values[1]).max())
        from chd_segmentation.acceleration.accounting import available
        from chd_segmentation.models.q_route1.local_inputs import local_resources
        with session.handle.condition:
            free = available(session.handle.state,protect_pool=True)
        before_capacity = session.handle.state['capacity']
        with guard.admit(max(0,free-2**20),label='budget-competition'):
            with local_resources(bundle,entry,guard) as (dynamic,runtime):
                assert dynamic['storage']=='memory','共享余量足够时应扩展已准入容量'
                assert not session.handle.state.get('waiting',{}),'已获得的申请不能继续计为等待'
                result['elastic_memory'] = dict(storage=dynamic['storage'],before_capacity=before_capacity,
                    after_capacity=session.handle.state['capacity'])
        directory = root/'cancelled'
        directory.mkdir(exist_ok=True)
        began = perf_counter()
        with TestCase().assertRaises(InterruptedError):
            with guard.admit(plan['fixed_bytes'],label='cancel-slab'), \
                    LocalWorkspace(config,identity,16*2**20,guard,directory=directory,storage='disk',
                                   array_budget_bytes=plan['array_bytes']) as work:
                timer = threading.Timer(.25,session.cancel.set)
                timer.start()
                try:
                    slab_probabilities(entry['image'],bundle.base,bundle.spec['patch'],11,
                        dict(overlap=.5,blend='gaussian',window_batch=1),bundle.device,work,None,
                        plan['slab_bytes'],prefetch=True,asynchronous=True)
                finally:
                    timer.cancel()
                    timer.join()
        session.cancel.clear()
        assert not (directory/'work').exists()
        result['cancel_cleanup_seconds'] = perf_counter()-began
        result['cancelled_workspace_removed'] = True
    write_json(ROOT/'edges.json',result)


def queue_check():
    from concurrent.futures import ThreadPoolExecutor
    from chd_segmentation.acceleration.model_supply import CpuReady,OrderedSupply
    from chd_segmentation.models.supply import AdmittedCases
    from chd_segmentation.models.q_route1.local_cache import disk_plan
    prepared = read_json(ROOT/'prepared.json')
    context = torch.multiprocessing.get_context('spawn')
    root = ROOT/'queue'
    ready = CpuReady(context,2,root)
    gate = OrderedSupply(context,[1,1],2,ready,root,capacity_bytes=4*2**20,
        estimates=[dict(case_id=n,workspace_bytes=2*2**20) for n in NAMES])
    order = sorted(NAMES,key=lambda n:-disk_plan(prepared['storage']['cases'][n]['shape_czyx'][1:],64)['peak_bytes'])
    def rank_run(rank):
        data = AdmittedCases(prepared,dict(cache_bytes=0),rank=rank,gate=gate)
        data.mode = 'candidate_shard'
        gate.start(rank,'q-candidates',[0,0])
        seen = []
        while (i:=gate.claim_case(rank,len(order))) is not None:
            entry = data.get(order[i])
            assert entry['case_id']==order[i]
            seen.append(dict(index=i,case_id=entry['case_id'],shape=list(entry['label'].shape)))
        gate.finish(rank,'q-candidates')
        return seen
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(rank_run,i) for i in range(2)]
        rows = [f.result(timeout=90) for f in futures]
    assert sorted(x['case_id'] for part in rows for x in part)==sorted(NAMES)
    assert gate.next_case.value==len(NAMES) and sum(gate.quotas)==len(NAMES)
    write_json(ROOT/'queue.json',dict(order=order,ranks=rows,quotas=list(gate.quotas),exactly_once=True,
        scope='真实共享门控和病例读取；双线程；未运行双进程模型或CUDA'))


def main():
    parser = argparse.ArgumentParser()
    for name in ('manifest','data-root','pretrained','report'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--mode',choices=('all','prepare','compare','queue','edges','cuda','collect'),default='all')
    args = parser.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/'system-temp').mkdir(exist_ok=True)
    if args.mode in ('all','collect'):
        began = perf_counter()
        original = [Path(args.pretrained),*[Path(args.data_root)/(name+suffix) for name in NAMES for suffix in ('_image.nii.gz','_label.nii.gz')]]
        def checksum(path):
            with path.open('rb') as stream:
                return hashlib.file_digest(stream,'sha256').hexdigest()
        hashes = {str(p):checksum(p) for p in original}
        if args.mode=='collect':
            hashes = json.loads((Path(args.report).parent/'first-pass.json').read_text(encoding='utf-8'))['original_hashes']
        peak_files,peak_bytes = 0,0
        for mode in (('prepare','compare','queue','edges','cuda') if args.mode=='all' else ()):
            subprocess.run([sys.executable,'-B',str(Path(__file__)),'--mode',mode,
                '--manifest',args.manifest,'--data-root',args.data_root,'--pretrained',args.pretrained,'--report',args.report],check=True)
            files = [p for p in ROOT.rglob('*') if p.is_file()]
            peak_files = max(peak_files,len(files))
            peak_bytes = max(peak_bytes,sum(p.stat().st_size for p in files))
            assert peak_files<=650 and peak_bytes<=4*2**30
        assert all(checksum(Path(p))==sha for p,sha in hashes.items())
        files = [p for p in ROOT.rglob('*') if p.is_file()]
        peak_files = max(peak_files,len(files))
        peak_bytes = max(peak_bytes,sum(p.stat().st_size for p in files))
        assert peak_files<=650 and peak_bytes<=4*2**30
        result = dict(state='cpu_passed',seconds=perf_counter()-began,original_hashes=hashes,original_unchanged=True,
            artifact_peak_files=peak_files,artifact_peak_bytes=peak_bytes,inventory_method='子流程退出后清点',
            scope='两例原始≤128³区域；CPU及单卡CUDA；零训练更新',
            results={m:json.loads((ROOT/(m+'.json')).read_text(encoding='utf-8')) for m in ('compare','queue','edges','cuda')})
        result['cuda_state'] = result['results']['cuda']['state']
        if result['cuda_state']=='passed':
            result['state'] = 'passed'
        Path(args.report).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps({k:v for k,v in result.items() if k not in ('results','original_hashes')}))
        return
    dependencies()
    torch.set_num_threads(1)
    if args.mode=='prepare':
        args.case_names = NAMES
        args.roi_xyz = [[192,320],[192,320],[200,328]]
        args.target_spacing_xyz = [.91797,.91797,1.5]
        write_json(ROOT/'prepared.json',prepare(ROOT,args))
    elif args.mode=='compare':
        compare(args)
    elif args.mode=='cuda':
        cuda_check(args)
    elif args.mode=='edges':
        edge_check(args)
    else:
        queue_check()


if __name__=='__main__':
    main()
