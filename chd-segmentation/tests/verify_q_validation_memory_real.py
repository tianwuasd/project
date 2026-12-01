# 2026-12-01，模型未提供，先心代码助手1-2：真实区域验证损失与实时额度缩减，零训练更新。
import argparse
from contextlib import ExitStack
from dataclasses import asdict
import gc
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
from time import perf_counter,sleep
from unittest import TestCase


PROJECT = Path(__file__).resolve().parents[1]
NAMES = ['ct_1126','ct_1161']
MIB = 1024**2


def initialize(root):
    root.mkdir(parents=True,exist_ok=True)
    temporary = root/'temporary'
    temporary.mkdir(exist_ok=True)
    os.environ.update(CHD_Q_MEMORY_TEST_ROOT=str(root),CHD_RUNTIME_DIR=str(root/'runtime'),
        TEMP=str(temporary),TMP=str(temporary),TMPDIR=str(temporary),PYTHONDONTWRITEBYTECODE='1',
        MPLCONFIGDIR=str(temporary/'matplotlib'),PYTHONUTF8='1')
    sys.dont_write_bytecode = True
    sys.path.insert(0,str(PROJECT/'src'))


def peer(root,resources,path,ready,release):
    import nibabel as nib
    import numpy as np
    from chd_segmentation.acceleration import ResourceSession,ResourceDemand,RuntimeRequest
    image = nib.load(path)
    region = np.asarray(image.dataobj[192:320,192:320,32:160])
    assert region.shape==(128,128,128)
    request = RuntimeRequest('validation-peer','peer',root/'resources',root/'peer-log',resources,
        ResourceDemand(fixed_bytes=256*MIB))
    with ResourceSession(request):
        ready.set()
        if not release.wait(45):
            raise TimeoutError('同行释放等待超时')


def requester(root,common,allocation,path,peer_ready,peer_gone,results):
    import nibabel as nib
    import numpy as np
    from chd_segmentation.acceleration import ResourceDemand,SafeBoundary
    from chd_segmentation.acceleration.accounting import available
    from chd_segmentation.acceleration.legacy import SessionGuard
    from chd_segmentation.models.q_route1.validation import case_quota
    from chd_segmentation.models.q_route1.validation_runtime import case_demand,request_budget
    from chd_segmentation.models.q_route1.validation_store import ValidationWorkspace
    image = nib.load(path)
    region = np.asarray(image.dataobj[192:320,192:320,32:160])
    assert region.shape==(128,128,128) and np.isfinite(region).all()
    with SessionGuard(common['resource_handle']) as guard:
        guard.config = common
        assert peer_ready.wait(30)
        demands = [case_demand('local',region.shape,(64,)*3,common['resources']) for _ in NAMES]
        low = request_budget(common,allocation,guard,demands,250)
        results.put(dict(kind='low',plan=low))
        assert peer_gone.wait(30)
        high = request_budget(common,allocation,guard,demands,250)
        assert high['memory_bytes']>low['memory_bytes']
        assert min(high['quotas'])>min(low['quotas'])
        handle = guard.client.handle
        minimum = 8*MIB
        config = dict(work_root=str(root),run_dir=str(root/'case-log'),logging=dict(heartbeat_seconds=15))
        with handle.condition, ExitStack() as claims:
            for _ in range(8):
                free = available(handle.state,protect_pool=True)
                if free<=2*minimum:
                    break
                competing = claims.enter_context(guard.client.reserve(free-2*minimum,
                    purpose='concurrent-claimed-memory',wait=False))
                assert competing is not None
            assert available(handle.state,protect_pool=True)<=2*minimum
            quota_state = {key:handle.state.get(key) for key in
                ('capacity','task_rss','unrealized_bytes','headroom','workspace_capacity','workspace_reserved')}
            with case_quota(guard,128*MIB,minimum,NAMES[0],root/'case-log') as actual:
                assert minimum<=actual<128*MIB,(actual,quota_state)
                with ValidationWorkspace(config,dict(case_id=NAMES[0]),minimum,guard,
                        storage='disk',reserved_bytes=actual) as workspace:
                    began = perf_counter()
                    with workspace.boundary():
                        pass
                    boundary_seconds = perf_counter()-began
                    assert boundary_seconds<2
            began = perf_counter()
            with TestCase().assertRaises(MemoryError):
                with case_quota(guard,128*MIB,128*MIB,NAMES[0],root/'case-log'):
                    raise AssertionError('不应分配不足的最小额度')
            assert perf_counter()-began<2
        original = ResourceDemand(**allocation['resource_demand'])
        restored = guard.client.request_replan(original,safe_boundary=SafeBoundary('before_case',250),
            layout=allocation['resource_layout'],minimum_memory_bytes=original.memory_bytes)
        assert restored['memory_bytes']==original.memory_bytes
        impossible = ResourceDemand(fixed_bytes=4*1024**3,cpu_slots=2,local_batches=[1,1])
        began = perf_counter()
        with TestCase().assertRaises(RuntimeError):
            guard.client.request_replan(impossible,safe_boundary=SafeBoundary('before_case',250),
                layout=allocation['resource_layout'],minimum_memory_bytes=3500*MIB)
        failure_seconds = perf_counter()-began
        assert failure_seconds<5
        with ValidationWorkspace(config,dict(case_id='cancel-check'),minimum,guard,
                storage='disk',reserved_bytes=minimum) as workspace:
            handle.cancel.set()
            with TestCase().assertRaises(InterruptedError):
                with workspace.boundary():
                    raise AssertionError('取消后不应继续验证')
            handle.cancel.clear()
        results.put(dict(kind='done',low=low,high=high,restored_bytes=restored['memory_bytes'],
            shrunk_case_bytes=actual,boundary_seconds=boundary_seconds,failure_seconds=failure_seconds,
            mean=float(region.mean()),bytes=region.nbytes))


def control(args):
    from chd_segmentation.acceleration import ResourceSession,ResourceDemand,RuntimeRequest
    from chd_segmentation.artifacts.store import read_json,write_json
    root = args.root/'control'
    root.mkdir(exist_ok=True)
    resources = dict(device='cpu',cpu_fraction=.8,ram_fraction=.8,reserve_ram_bytes=128*MIB,
        memory_limit_bytes=3*1024**3,memory_margin_fraction=.5,max_wait=None,
        validation_block_bytes=8*MIB,validation_auto_blocks=True)
    manifest = read_json(args.manifest)
    paths = [str(Path(args.data_root)/next(row['image'] for row in manifest['cases'] if row['case_id']==name))
             for name in NAMES]
    context = mp.get_context('spawn')
    ready,release,gone = context.Event(),context.Event(),context.Event()
    queue = context.Queue()
    demand = ResourceDemand(fixed_bytes=2*1024**3,cpu_slots=2,local_batches=[1,1])
    request = RuntimeRequest('validation-control','local',root/'resources',root/'log',resources,demand)
    began = perf_counter()
    expected_failure = False
    with ResourceSession(request,context=context,layout=dict(workers=[0,0],prefetch=1)) as session:
        common = dict(resources=resources,resource_handle=session.handle,work_root=str(root))
        allocation = dict(resource_demand=asdict(demand),resource_layout=session.requested_layout)
        other = context.Process(target=peer,args=(root,resources,paths[1],ready,release))
        worker = context.Process(target=requester,args=(root,common,allocation,paths[0],ready,gone,queue))
        other.start()
        worker.start()
        deadline = perf_counter()+55
        done = None
        try:
            while worker.is_alive() and perf_counter()<deadline:
                request_row = session.state.get('replan_request')
                if request_row is not None and request_row.get('minimum_memory_bytes',0)>resources['memory_limit_bytes']:
                    with TestCase().assertRaises(MemoryError):
                        session.service_replans()
                    expected_failure = True
                else:
                    session.service_replans()
                while not queue.empty():
                    message = queue.get()
                    if message['kind']=='low':
                        release.set()
                        other.join(10)
                        assert other.exitcode==0
                        gone.set()
                    else:
                        done = message
                sleep(.02)
            worker.join(5)
            while not queue.empty():
                message = queue.get()
                if message['kind']=='done':
                    done = message
            assert worker.exitcode==0 and done is not None and expected_failure
            assert not session.state['waiting'] and session.state['reserved']==0
            peak = session.state['peak_task_rss']
        finally:
            release.set()
            for process in (worker,other):
                process.join(5)
                if process.is_alive():
                    process.terminate()
                    process.join(5)
    assert read_json(root/'resources/active.json')==[]
    write_json(args.report/'control.json',dict(date='2026-12-01',model='模型未提供',identity='先心代码助手1-2',
        state='passed',cases=NAMES,optimizer_updates=0,seconds=perf_counter()-began,peak_group_rss_bytes=peak,
        result=done,scope='实际资源请求进程、同行预留及所有者服务；未运行双rank模型验证'))
    print(json.dumps(dict(mode='control',state='passed')),flush=True)


def compare(args):
    import numpy as np
    import torch
    from chd_segmentation.acceleration import ResourceSession,ResourceDemand,RuntimeRequest
    from chd_segmentation.acceleration.legacy import SessionGuard
    from chd_segmentation.artifacts.store import read_json,write_json,file_digest
    from chd_segmentation.config import DEFAULTS
    from chd_segmentation.data.dataset import CaseDataset
    from chd_segmentation.models.q_route1.validation import validate_records
    from chd_segmentation.models.q_route1.validation_runtime import case_demand,divide_budget
    from verify_q_local_memory_real import bundles,prepare
    args.case_names,args.roi_xyz,args.target_spacing_xyz = NAMES,[[192,320],[192,320],[32,160]],[1.,1.,1.]
    manifest = read_json(args.manifest)
    paths = [Path(args.data_root)/row[key] for row in manifest['cases'] if row['case_id'] in NAMES for key in ('image','label')]
    before = {str(path):(path.stat().st_size,path.stat().st_mtime_ns) for path in paths}
    weight_hash = file_digest(args.pretrained)
    began = perf_counter()
    prepared = prepare(args.root,args)
    preprocessing_seconds = perf_counter()-began
    torch.set_num_threads(1)
    bundle,_ = bundles(args.root/'model',prepared,args.pretrained,NAMES)
    bundle.config['work_root'] = str(args.root)
    bundle.config['logging']['case_details'] = True
    bundle.config['execution'].update(validation_block_bytes=8*MIB,validation_storage='auto')
    bundle.model.eval()
    data = CaseDataset(prepared,dict(cache_bytes=0))
    resources = dict(DEFAULTS['resources'],device='cpu',cpu_processes=1,workers=0,max_workers=1,
        max_readers=1,cache_bytes=0,cpu_threads=1,ram_fraction=.8,reserve_ram_bytes=128*MIB,
        memory_limit_bytes=4*1024**3,max_wait=60.)
    job = RuntimeRequest(str(args.root),'validation-numeric',args.root/'resources',args.root/'log',resources,
        ResourceDemand(fixed_bytes=3*1024**3,cpu_slots=1,local_batches=[1]))
    rows = []
    with ResourceSession(job) as session,SessionGuard(session.handle) as guard:
        guard.config = dict(resources=resources,resource_handle=session.handle,work_root=str(args.root))
        bundle.validation_guard = guard
        for name in NAMES:
            entry = data.get(name)
            shape = list(entry['label'].shape)
            demand = case_demand('local',shape,bundle.spec['patch'],bundle.config['execution'])
            del entry
            values,timings = [],[]
            for quota in (128*MIB,16*MIB):
                bundle.validation_policy = dict(quota_bytes=quota,rank=0,demand=demand)
                mark = perf_counter()
                records = validate_records(bundle,data,[name])
                values.append(records[0]['loss'])
                timings.append(perf_counter()-mark)
                gc.collect()
            np.testing.assert_allclose(values[0],values[1],atol=2e-5,rtol=2e-5)
            rows.append(dict(case_id=name,shape=shape,large_quota_bytes=128*MIB,small_quota_bytes=16*MIB,
                losses=values,max_error=abs(values[0]-values[1]),seconds=timings))
            write_json(args.report/'comparison.json',dict(state='running',cases=rows,optimizer_updates=0))
        peak = session.state['peak_task_rss']
    full = case_demand('local',(1000,1523,1523),(128,)*3,dict(validation_block_bytes=64*MIB))
    quota = divide_budget([full['desired']]*2,[full['minimum']]*2,1024*MIB)
    assert quota==[512*MIB]*2 and all(value>=full['minimum'] for value in quota)
    assert before=={str(path):(path.stat().st_size,path.stat().st_mtime_ns) for path in paths}
    assert weight_hash==file_digest(args.pretrained)
    write_json(args.report/'comparison.json',dict(date='2026-12-01',model='模型未提供',identity='先心代码助手1-2',
        state='passed',cases=rows,optimizer_updates=0,raw_roi_xyz=args.roi_xyz,seconds=perf_counter()-began,
        preprocessing_seconds=preprocessing_seconds,peak_group_rss_bytes=peak,peak_vram_bytes=None,
        original_inputs_unchanged=True,full_shape_budget_only=dict(demand=full,quotas=quota),
        scope='两例原始128³区域，CPU局部模型验证损失；未运行全CT、CUDA或双rank模型验证'))
    print(json.dumps(dict(mode='compare',state='passed',optimizer_updates=0)),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['control','compare'])
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--data-root',required=True)
    parser.add_argument('--pretrained',required=True)
    args = parser.parse_args()
    initialize(args.root)
    args.report.mkdir(parents=True,exist_ok=True)
    (control if args.mode=='control' else compare)(args)


if __name__=='__main__':
    main()
