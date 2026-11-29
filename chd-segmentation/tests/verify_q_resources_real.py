# 2026-11-29，模型未提供，先心代码助手1-2：两例真实区域、最多两次全局更新的资源优化验证。
import argparse
from copy import deepcopy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import threading
from time import perf_counter
import types

ROOT = Path('D:/projects/back/t17/chd-q-resources-20261129')
REPORT = Path('D:/projects/back/sync-reports/chd-q-resources-20261129')
PROJECT = Path(__file__).resolve().parents[1]
NAMES = ['ct_1126','ct_1161']
ROOT.mkdir(parents=True,exist_ok=True)
(ROOT/'system-temp').mkdir(exist_ok=True)
os.environ.update(CHD_Q_MEMORY_TEST_ROOT=str(ROOT),PYTHONDONTWRITEBYTECODE='1',USE_LIBUV='0',
                  CHD_RUNTIME_DIR=str(ROOT/'runtime'),TEMP=str(ROOT/'system-temp'),TMP=str(ROOT/'system-temp'),
                  MPLCONFIGDIR=str(ROOT/'system-temp/matplotlib'))
sys.path.insert(0,str(PROJECT/'src'))
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

def dependencies():
    global np,psutil,torch,dist,read_json,write_json,ResourceSession,RuntimeRequest,ResourceDemand,SessionGuard,available
    global CpuReady,OrderedSupply,DEFAULTS,CaseDataset,AdmittedCases,QAdapter,LocalWorkspace,frozen_plan
    global Preparation,preparation_options,accumulate,random_state,restore_random,backward_sample
    global validity,localizer_forward,LayerInference,bounded_candidates,save_state,load_state,slab_probabilities
    global tensors_equal,bundles,prepare
    import numpy as np
    import psutil
    import torch
    import torch.distributed as dist
    from chd_segmentation.artifacts.store import read_json,write_json
    from chd_segmentation.acceleration import ResourceSession,RuntimeRequest,ResourceDemand
    from chd_segmentation.acceleration.legacy import SessionGuard
    from chd_segmentation.acceleration.accounting import available
    from chd_segmentation.acceleration.model_supply import CpuReady,OrderedSupply
    from chd_segmentation.config import DEFAULTS
    from chd_segmentation.data.dataset import CaseDataset
    from chd_segmentation.models.supply import AdmittedCases
    from chd_segmentation.models.q_route1.adapter import QAdapter
    from chd_segmentation.models.q_route1.local_inputs import LocalWorkspace,frozen_plan
    from chd_segmentation.models.q_route1.preparation import Preparation,preparation_options
    from chd_segmentation.models.q_route1.training_retry import accumulate,random_state,restore_random,backward_sample
    from chd_segmentation.models.q_route1.validation import validity
    from chd_segmentation.models.q_route1.validation_network import localizer_forward,LayerInference
    from chd_segmentation.models.q_route1.validation_candidates import bounded_candidates
    from chd_segmentation.models.workflow import save_state,load_state
    from chd_segmentation.prediction.slabs import slab_probabilities
    from chd_segmentation.training.checkpoint import tensors_equal
    from verify_q_local_memory_real import bundles,prepare


def request(root):
    return RuntimeRequest(str(root),'q-resources-real',root/'resources',root/'resource-log',
        dict(DEFAULTS['resources'],device='cpu',cpu_processes=2,cpu_threads=4,workers=0,max_workers=1,max_readers=2,
             memory_limit_bytes=8*2**30,reserve_ram_bytes=256*2**20,ram_fraction=.8,max_wait=120,poll_seconds=.1),
        ResourceDemand(fixed_bytes=2*2**30,cpu_slots=2,reader_slots=2,workspace_bytes=32*2**20,local_batches=[2,2]))


def serial_check(args):
    root = ROOT/'serial'
    root.mkdir(exist_ok=True)
    prepared = read_json(ROOT/'prepared.json')
    bundle,cfg = bundles(root,prepared,args.pretrained,NAMES)
    entry = CaseDataset(prepared,dict(cache_bytes=0)).get(NAMES[1])
    settings = preparation_options(dict(block_bytes=16*2**20,max_block_bytes=64*2**20))
    plan = frozen_plan(entry['label'].shape,bundle.spec['patch'],settings,0)
    config = dict(cfg,work_root=str(root),run_dir=str(root/'log'))
    began = perf_counter()
    with ResourceSession(request(root)) as session,SessionGuard(session.handle) as guard:
        with guard.admit(plan['fixed_bytes'],label='serial-real'),LocalWorkspace(config,dict(case=NAMES[1]),
                16*2**20,guard,directory=root,storage='disk',array_budget_bytes=plan['array_bytes']) as work:
            actual = slab_probabilities(entry['image'],bundle.base,bundle.spec['patch'],11,
                dict(overlap=.5,blend='gaussian',window_batch=1),bundle.device,work,None,plan['slab_bytes'])
            reference = np.load(ROOT/'comparison'/f'{NAMES[1]}-before/probability.npy',allow_pickle=False)
            np.testing.assert_allclose(actual,reference,atol=5e-5,rtol=5e-4)
            difference = float(np.abs(actual-reference).max())
            del actual,reference
        assert not session.handle.state['claims']
    write_json(ROOT/'serial.json',dict(case_id=NAMES[1],seconds=perf_counter()-began,
        max_error=difference,claims_released=True,optimizer_updates=0))


def prior_module(path,name):
    source = subprocess.run(['git','show','ea7d5a0225837e75edda81eb82e65dccaacccdd3:'+path],
                            cwd=PROJECT,capture_output=True,text=True,encoding='utf-8',check=True).stdout
    value = types.ModuleType(name)
    value.__package__ = name.rsplit('.',1)[0]
    sys.modules[name] = value
    exec(compile(source,path,'exec'),value.__dict__)
    return value


def measure(function):
    stopped = threading.Event()
    row = dict(baseline_rss_bytes=psutil.Process().memory_info().rss,peak_rss_bytes=0)
    def sample():
        process = psutil.Process()
        while not stopped.wait(.02):
            row['peak_rss_bytes'] = max(row['peak_rss_bytes'],process.memory_info().rss)
    sampler = threading.Thread(target=sample)
    sampler.start()
    began = perf_counter()
    try:
        value = function()
    finally:
        stopped.set()
        sampler.join()
    row['seconds'] = perf_counter()-began
    row['peak_rss_bytes'] = max(row['peak_rss_bytes'],psutil.Process().memory_info().rss)
    return value,row


def compare(args):
    root = ROOT/'comparison'
    root.mkdir(exist_ok=True)
    prepared = read_json(ROOT/'prepared.json')
    bundle,cfg = bundles(root,prepared,args.pretrained,NAMES)
    old_work = prior_module('src/chd_segmentation/models/q_route1/local_inputs.py',
                            'chd_segmentation.models.q_route1._prior_local_inputs')
    old_slabs = prior_module('src/chd_segmentation/prediction/slabs.py','chd_segmentation.prediction._prior_slabs')
    from dataclasses import asdict
    def outputs(bundle,entry,work,probability):
        valid = validity(entry,work,False)
        logits,features = localizer_forward(bundle.locator,entry['image'],valid,bundle.device,work)
        work.drop(valid)
        heat = LayerInference(work,bundle.device).unary(logits,torch.sigmoid)
        work.drop(logits)
        candidates = bounded_candidates(heat,entry['label'].shape,work,(4,4,8),.2,.8)
        work.drop(heat)
        return np.array(probability,copy=True),np.array(features,copy=True),[asdict(c) for c in candidates]
    results = []
    data = CaseDataset(prepared,dict(cache_bytes=0))
    with ResourceSession(request(root)) as session,SessionGuard(session.handle) as guard:
        guard.config = dict(resources=dict(session.request.resources),work_root=str(root))
        bundle.training_guard = guard
        for name in NAMES:
            entry = data.get(name)
            row = dict(case_id=name,shape=list(entry['label'].shape))
            arrays = []
            for kind,work_class,predict in [('before',old_work.LocalWorkspace,old_slabs.slab_probabilities),
                                           ('after',LocalWorkspace,slab_probabilities)]:
                directory = root/(name+'-'+kind)
                directory.mkdir(exist_ok=True)
                settings = preparation_options(dict(block_bytes=16*2**20,max_block_bytes=256*2**20))
                plan = frozen_plan(entry['label'].shape,bundle.spec['patch'],settings,0)
                config = dict(cfg,work_root=str(root),run_dir=str(root/'log'))
                bundle.config['cpu_preparation'] = dict(max_threads=4,block_bytes=16*2**20,max_block_bytes=256*2**20)
                def run():
                    with guard.admit(plan['fixed_bytes'],label='real-probability'),work_class(config,dict(case=name),
                            plan['block_bytes'],guard,directory=directory,storage='disk',array_budget_bytes=plan['array_bytes']) as work:
                        runtime = Preparation(bundle.config,guard,entry,stage='local') if kind=='after' else None
                        try:
                            torch.set_num_threads(1)
                            if runtime is not None:
                                assert runtime.executor.cpu.request(4)>=3
                                runtime.executor.companion_threads = 2
                            value = predict(entry['image'],bundle.base,bundle.spec['patch'],11,
                                dict(overlap=.5,blend='gaussian',window_batch=1),bundle.device,work,runtime,
                                plan['slab_bytes'],prefetch=True,asynchronous=True)
                            expected = outputs(bundle,entry,work,value)
                            del value
                            work.take(work.maps['logits'],directory/'probability.npy')
                            reopened = np.load(directory/'probability.npy',mmap_mode='r',allow_pickle=False)
                            np.testing.assert_array_equal(reopened,expected[0])
                            reopened._mmap.close()
                            row[kind+'_io'] = dict(flush_seconds=work.flush_seconds,
                                pressure_flushes=getattr(work,'flush_count',None),probability_bytes=expected[0].nbytes,
                                blocks=runtime.executor.metrics() if runtime is not None else None)
                            return expected
                        finally:
                            if runtime is not None:
                                runtime.executor.close()
                actual,timing = measure(run)
                arrays.append(actual)
                row[kind] = timing
                row[kind]['voxels_per_second'] = entry['label'].size/timing['seconds']
            for i,key in enumerate(('probability','features')):
                np.testing.assert_allclose(arrays[0][i],arrays[1][i],atol=5e-5,rtol=5e-4)
                row[key+'_max_error'] = float(np.abs(arrays[0][i]-arrays[1][i]).max())
            assert arrays[0][2]==arrays[1][2]
            row['candidates_equal'] = True
            events_file = root/'log/events.jsonl'
            flushes = [json.loads(line) for line in events_file.read_text(encoding='utf-8').splitlines()
                       if '"event": "q_probability_pressure_flush"' in line]
            relevant = [record for record in flushes if record['case_id']==name and record['pid']==os.getpid()]
            assert len(relevant)==row['after_io']['pressure_flushes']
            assert all(record['paused'] or record['available_bytes']<record['required_bytes'] for record in relevant)
            began = perf_counter()
            p,f,c = bundle.frozen(entry)
            np.testing.assert_allclose(p[0].numpy(),arrays[0][0],atol=5e-5,rtol=5e-4)
            np.testing.assert_allclose(f[0].numpy(),arrays[0][1],atol=5e-5,rtol=5e-4)
            assert [asdict(candidate) for candidate in c]==arrays[0][2]
            row['public_memory_path_seconds'] = perf_counter()-began
            del p,f,c
            bundle.clear_frozen()
            results.append(row)
            write_json(ROOT/'comparison-partial.json',dict(cases=results,optimizer_updates=0))
            del arrays,actual
            gc.collect()
        entry = data.get(NAMES[1])
        runtime = Preparation(bundle.config,guard,entry,stage='local')
        try:
            with session.handle.condition:
                free = available(session.handle.state,protect_pool=True)
            before = session.handle.state['capacity']
            with guard.admit(max(0,free-2*2**20),label='concurrent-reservation'):
                copied = []
                source = np.asarray(entry['image']).reshape(-1)
                runtime.executor.linear((source.size,),128,lambda part:np.array(source[slice(*part)],copy=True),
                                        'real_growth',consume=lambda part,value:copied.append((part,value)))
                for (first,last),value in copied:
                    np.testing.assert_array_equal(value,source[first:last])
                growth = dict(before_bytes=before,after_bytes=session.handle.state['capacity'],**runtime.executor.metrics())
                growth['capacity_increased'] = growth['after_bytes']>before
                growth['initial_headroom_bytes'] = 2*2**20
                assert growth['peak_job_bytes']>2*2**20
                records = [json.loads(line) for line in (root/'resource-log/events.jsonl').read_text(encoding='utf-8').splitlines()]
                growth['positive_wait_requests'] = [record['requested_bytes'] for record in records
                    if record['event']=='resource_reservation_waiting' and record.get('requested_bytes',0)>2*2**20]
                assert growth['positive_wait_requests'],'期望的大块申请必须实际进入公共等待队列'
        finally:
            runtime.executor.close()
        planned = frozen_plan((1000,1523,1523),(128,)*3,preparation_options({}),70_000_000_000,8)
        assert planned['storage']=='disk' and planned['slab_bytes']>16*2**30
        assert planned['whole_peak_bytes']>100_000_000_000
        # 同一申请的阶段缩减直接核对共享计数；不分配大型数组。
        with guard.client.reserve(8*2**20,purpose='phase-release') as ticket:
            old_reserved = session.handle.state['reserved']
            ticket.release_bytes(4*2**20)
            assert session.handle.state['reserved']==old_reserved-4*2**20
        assert not session.handle.state.get('waiting',{})
    bundle.clear_frozen()
    write_json(ROOT/'comparison.json',dict(cases=results,growth=growth,full_shape_budget_only=planned,optimizer_updates=0,
        vram_peak_bytes=None,linux_page_advice_tested=False))


def gpu_check(args):
    if not torch.cuda.is_available():
        write_json(ROOT/'gpu.json',dict(state='not_measured',reason='CUDA不可用',optimizer_updates=0))
        return
    from chd_segmentation.models.q_route1.validation_store import ValidationWorkspace
    from chd_segmentation.prediction.blocks import window_inputs
    from chd_segmentation.prediction.frozen_windows import weighted_windows
    from monai.data.utils import compute_importance_map
    from unittest import TestCase
    old_store = prior_module('src/chd_segmentation/models/q_route1/validation_store.py',
                             'chd_segmentation.models.q_route1._prior_validation_store')
    old_network = prior_module('src/chd_segmentation/models/q_route1/validation_network.py',
                               'chd_segmentation.models.q_route1._prior_validation_network')
    root = ROOT/'gpu'
    root.mkdir(exist_ok=True)
    bundle,cfg = bundles(root,read_json(ROOT/'prepared.json'),args.pretrained,NAMES)
    entry = CaseDataset(read_json(ROOT/'prepared.json'),dict(cache_bytes=0)).get(NAMES[1])
    device = torch.device('cuda:0')
    patch = tuple(bundle.spec['patch'])
    array = window_inputs(entry['image'],[tuple(slice(0,p) for p in patch)],(0,0,0),entry['label'].shape)
    with ResourceSession(request(root)) as session,SessionGuard(session.handle) as guard,guard.admit(256*2**20,label='gpu-cache-check'):
        def locate(target,reference=False):
            bundle.locator.to(target)
            config = dict(cfg,device=str(target) if reference else 'cpu',work_root=str(root),run_dir=str(root/'log'))
            workspace_class = old_store.ValidationWorkspace if reference else ValidationWorkspace
            forward = old_network.localizer_forward if reference else localizer_forward
            with workspace_class(config,dict(case=NAMES[1]),16*2**20,guard,
                                     storage='memory',array_budget_bytes=512*2**20) as work:
                valid = validity(entry,work,False)
                logits,features = forward(bundle.locator,entry['image'],valid,target,work)
                return np.array(logits,copy=True),np.array(features,copy=True)
        expected_locate = locate(torch.device('cpu'))
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
        bundle.base.to(device)
        weight = compute_importance_map(patch,mode='gaussian',device=device,dtype=torch.float32)
        before = np.concatenate([value for _,value,_ in weighted_windows(array,bundle.base,weight,device,11,patch,1)])
        torch.cuda.synchronize(device)
        free,total = torch.cuda.mem_get_info(device)
        cached = torch.cuda.memory_reserved(device)-torch.cuda.memory_allocated(device)
        assert cached>4*2**20
        reserve = free+min(cached//2,256*2**20)
        config = dict(cfg,device='cpu',work_root=str(root),run_dir=str(root/'log'),
                      execution=dict(cfg['execution'],vram_reserve_bytes=reserve))
        work = ValidationWorkspace(config,dict(case=NAMES[1]),16*2**20,guard,storage='disk')
        old_amount = int(max(0,free-reserve)/1.5)
        assert old_amount<2**20
        assert work.compute_block_bytes==work.block_bytes
        cpu_sections = list(LayerInference(work,device).sections(entry['label'].shape,128,on_gpu=False))
        assert sum(math.prod(s.stop-s.start for s in part) for part in cpu_sections)==entry['label'].size
        amount = work.compute_block_bytes_for(device)
        assert amount>=2**20
        after_free = torch.cuda.mem_get_info(device)[0]
        after = np.concatenate([value for _,value,_ in weighted_windows(array,bundle.base,weight,device,11,patch,1)])
        np.testing.assert_allclose(before,after,atol=5e-5,rtol=5e-4)
        work.config['execution']['vram_reserve_bytes'] = total
        with TestCase().assertRaisesRegex(MemoryError,'定位器验证缺少最小GPU块显存'):
            work.compute_block_bytes_for(device)
        diagnostics = [json.loads(line) for line in (root/'log/events.jsonl').read_text(encoding='utf-8').splitlines()]
        failed = [row for row in diagnostics if row['event']=='q_gpu_block_unavailable'][-1]
        assert failed['device']==str(device)
        actual_locate = locate(device)
        expected_gpu = locate(device,reference=True)
        locator_errors = []
        for expected,value in zip(expected_gpu,actual_locate):
            np.testing.assert_allclose(value,expected,atol=5e-5,rtol=5e-4)
            locator_errors.append(float(np.abs(value-expected).max()))
        cross_device_errors = [float(np.abs(a-b).max()) for a,b in zip(expected_locate,actual_locate)]
        write_json(ROOT/'gpu.json',dict(state='passed',case_id=NAMES[1],patch=list(patch),optimizer_updates=0,
            actual_device=torch.cuda.get_device_name(device),free_before_bytes=free,cached_before_bytes=cached,
            test_reserve_bytes=reserve,free_after_bytes=after_free,applied_block_bytes=amount,
            old_decision_failed=True,max_abs_error=float(np.abs(before-after).max()),
            explicit_device_overrides_config=True,cpu_sections_use_ram=True,diagnostic_device=failed['device'],
            mixed_cpu_gpu_locator_max_errors=locator_errors,
            locator_reference='同一CUDA设备的修改前真实实现；保持原误差阈值',
            cpu_cuda_max_errors=cross_device_errors,
            cpu_cuda_same_tolerance_passed=all(np.allclose(a,b,atol=5e-5,rtol=5e-4) for a,b in zip(expected_locate,actual_locate)),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(device),peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
            scope='真实冻结单窗前向后的自身CUDA缓存；提高本次检查预留量以复现旧判定；正式配置不变'))
        bundle.base.to('cpu')
        bundle.locator.to('cpu')
        del weight
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()


def training_rank(rank,root,prepared,config,handle,gate,port,stage):
    dependencies()
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method=f'tcp://127.0.0.1:{port}',world_size=2,rank=rank)
    try:
        from chd_segmentation.models.execution import synchronize_gradients,all_states
        torch.manual_seed(20261129)
        bundle = QAdapter(config,prepared,'localizer')
        optimizer = bundle.optimizer()
        rng = np.random.default_rng(20261129+rank)
        device = torch.device('cpu')
        state_path = root/f'rank{rank}.pt'
        if stage:
            saved = load_state(state_path)
            bundle.model.load_state_dict(saved['model'],strict=True)
            optimizer.load_state_dict(saved['optimizer'])
            bundle.restore_resource(saved['resource_mode'])
            restore_random(saved['random'],bundle,rng,device)
            assert bundle.low_vram and bundle.low_vram_block_bytes==2*2**20
            assert tensors_equal(bundle.model.state_dict(),saved['model'])
            assert tensors_equal(optimizer.state_dict(),saved['optimizer'])
            del saved
        with SessionGuard(handle) as guard:
            guard.config = dict(resources=handle.resources,work_root=str(root))
            bundle.training_guard = guard
            data = AdmittedCases(prepared,dict(cache_bytes=0),rank=rank,gate=gate,device=device)
            common = dict(resources=handle.resources)
            allocation = dict(shares=[2,2])
            if not stage:
                initial = random_state(bundle,rng,device)
                gate.start(rank,'reference',[2,2])
                data.mode,data.position = 'training',0
                loss = 0.
                for _ in range(2):
                    entry = bundle.sample(data,NAMES,rng)
                    value,failure = backward_sample(bundle,entry,rng,0,guard,device,handle.resources)
                    assert failure is None
                    loss += value
                del entry
                gate.finish(rank,'reference')
                synchronize_gradients(bundle.model)
                reference = [p.grad.detach().clone() for p in bundle.model.parameters()]
                reference_loss = sum(all_states(loss))
                reference_rng = deepcopy(rng.bit_generator.state)
                restore_random(initial,bundle,rng,device)
            began = perf_counter()
            loss = accumulate(bundle,optimizer,data,NAMES,rng,stage,rank,allocation,gate,device,guard,common)
            synchronize_gradients(bundle.model)
            loss = sum(all_states(loss))
            difference = None
            if not stage:
                assert rng.bit_generator.state==reference_rng
                assert abs(loss-reference_loss)<2e-5
                errors = []
                for parameter,expected in zip(bundle.model.parameters(),reference):
                    torch.testing.assert_close(parameter.grad,expected,atol=3e-5,rtol=3e-3)
                    errors.append(float((parameter.grad-expected).abs().max()))
                difference = max(errors)
            attempt = root/f'update{stage}-rank{rank}.json'
            if attempt.exists():
                raise RuntimeError('本批训练更新已登记，禁止重复执行')
            write_json(attempt,dict(global_update_index=stage+1,rank=rank,started=True))
            optimizer.step()
            # 两个rank同步更新一次算一次全局更新；两个独立进程批次合计两次。
            bundle.low_vram,bundle.low_vram_block_bytes = True,2*2**20
            save_state(state_path,dict(model=bundle.model.state_dict(),optimizer=optimizer.state_dict(),
                       resource_mode=bundle.resource_state(),random=random_state(bundle,rng,device),update=stage+1))
            checksum = hashlib.sha256()
            for parameter in bundle.model.state_dict().values():
                checksum.update(parameter.detach().cpu().numpy().tobytes())
            assert len(set(all_states(checksum.hexdigest())))==1
            gate.ready.flush(rank,force=True)
            info = psutil.Process().memory_info()
            write_json(root/f'stage{stage}-rank{rank}.json',dict(global_updates=1,seconds=perf_counter()-began,
                loss=loss,gradient_max_error=difference,random_stream_preserved=not stage,
                resource_mode_restored=bool(stage),replicas_equal=True,
                peak_rss_bytes=getattr(info,'peak_wset',info.rss),peak_vram_bytes=None))
            data.clear()
    finally:
        dist.destroy_process_group()


def training():
    root = ROOT/'training'
    root.mkdir(exist_ok=True)
    prepared = read_json(ROOT/'prepared.json')
    from chd_segmentation.models.workflow import options
    config_path = root/'config.json'
    write_json(config_path,dict(model='q_route1',run_dir=str(root/'models'),work_root=str(root),device='cpu',
        technical=True,updates=2,patch=32,local_size=32,accumulation=4,training_cache=dict(enabled=True),
        execution=dict(workers=0,low_vram_block_bytes=2*2**20),cpu_preparation=dict(max_threads=2),
        logging=dict(heartbeat_seconds=15,case_details=False)))
    config = options(config_path)
    context = torch.multiprocessing.get_context('spawn')
    for stage in range(2):
        if all((root/f'stage{stage}-rank{rank}.json').exists() for rank in range(2)):
            continue
        job = request(root)
        job.resources['memory_margin_fraction'] = .1
        with ResourceSession(job,context=context) as session:
            with socket.socket() as stream:
                stream.bind(('127.0.0.1',0))
                port = stream.getsockname()[1]
            ready = CpuReady(context,2,root,handle=session.handle)
            gate = OrderedSupply(context,[2,2],2,ready,root,capacity_bytes=32*2**20,
                estimates=[dict(case_id=n,workspace_bytes=16*2**20) for n in NAMES],handle=session.handle)
            torch.multiprocessing.spawn(training_rank,args=(root,prepared,config,session.handle,gate,port,stage),nprocs=2,join=True)
    records = [read_json(root/f'stage{s}-rank{r}.json') for s in range(2) for r in range(2)]
    write_json(ROOT/'training.json',dict(global_updates=2,world=2,global_batch=4,records=records,
        scope='Windows CPU/Gloo两进程；两例真实区域；第二次更新由新进程恢复；未测试Linux/NCCL'))


def main():
    parser = argparse.ArgumentParser()
    for name in ('manifest','data-root','pretrained'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--mode',choices=('prepare','compare','serial','gpu','training','collect'),required=True)
    args = parser.parse_args()
    dependencies()
    torch.set_num_threads(1)
    if args.mode=='prepare':
        args.case_names = NAMES
        args.roi_xyz = [[192,320],[192,320],[200,328]]
        args.target_spacing_xyz = [.91797,.91797,1.5]
        write_json(ROOT/'prepared.json',prepare(ROOT,args))
    elif args.mode=='compare':
        originals = [Path(args.pretrained),*[Path(args.data_root)/(name+suffix) for name in NAMES
                      for suffix in ('_image.nii.gz','_label.nii.gz')]]
        hashes = {}
        for path in originals:
            with path.open('rb') as stream:
                hashes[str(path)] = hashlib.file_digest(stream,'sha256').hexdigest()
        write_json(ROOT/'originals.json',hashes)
        compare(args)
    elif args.mode=='training':
        training()
    elif args.mode=='gpu':
        gpu_check(args)
    elif args.mode=='serial':
        serial_check(args)
    else:
        REPORT.mkdir(parents=True,exist_ok=True)
        files = [path for path in ROOT.rglob('*') if path.is_file()]
        assert len(files)<=650 and sum(path.stat().st_size for path in files)<=4*2**30
        hashes = read_json(ROOT/'originals.json')
        for name,expected in hashes.items():
            with Path(name).open('rb') as stream:
                assert hashlib.file_digest(stream,'sha256').hexdigest()==expected
        write_json(REPORT/'report.json',dict(date='2026-11-29',model='模型未提供',identity='先心代码助手1-2',
            comparison=read_json(ROOT/'comparison.json'),training=read_json(ROOT/'training.json'),
            gpu=read_json(ROOT/'gpu.json'),
            serial=read_json(ROOT/'serial.json'),
            original_hashes=hashes,original_unchanged=True,
            files=[dict(path=str(path),bytes=path.stat().st_size) for path in files],
            artifact_files=len(files),artifact_bytes=sum(path.stat().st_size for path in files),
            scope='ct_1126、ct_1161原始区域≤128³；CPU；最多2次全局更新；完整CT仅核算预算'))


if __name__=='__main__':
    main()
