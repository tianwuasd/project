# 2026-11-30，模型未提供，先心代码助手1-2：两例真实区域、零训练更新及实际资源扩展验证。
import argparse
from copy import deepcopy
from dataclasses import asdict
import gc
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
from time import perf_counter


PROJECT = Path(__file__).resolve().parents[1]
NAMES = ['ct_1126','ct_1161']


def initialize(root):
    root.mkdir(parents=True,exist_ok=True)
    temporary = root/'temporary'
    temporary.mkdir(exist_ok=True)
    os.environ.update(CHD_Q_MEMORY_TEST_ROOT=str(root),CHD_RUNTIME_DIR=str(root/'runtime'),
        TEMP=str(temporary),TMP=str(temporary),TMPDIR=str(temporary),PYTHONDONTWRITEBYTECODE='1',
        MPLCONFIGDIR=str(temporary/'matplotlib'),PYTHONUTF8='1')
    sys.dont_write_bytecode = True
    sys.path.insert(0,str(PROJECT/'src'))


def reader(handle,path,ready,release,result):
    import nibabel as nib
    import numpy as np
    import psutil
    from chd_segmentation.acceleration import attach
    client = attach(handle)
    with client.reserve(512*2**20,purpose='real-region-reader'):
        image = nib.load(path)
        values = np.asarray(image.dataobj[192:320,192:320,32:160])
        result.put(dict(pid=os.getpid(),shape=list(values.shape),bytes=values.nbytes,
            rss_bytes=psutil.Process().memory_info().rss,mean=float(values.mean())))
        ready.set()
        if not release.wait(45):
            raise TimeoutError('真实区域读者等待释放超时')


def control(args):
    import psutil
    from chd_segmentation.acceleration import ResourceSession,ResourceDemand,RuntimeRequest,attach
    from chd_segmentation.acceleration.host import host_capacity
    from chd_segmentation.acceleration.limits import memory_ceiling,host_fraction
    from chd_segmentation.artifacts.store import read_json,write_json
    root = args.root/'control'
    root.mkdir(exist_ok=True)
    facts = host_capacity()
    resources = dict(device='cpu',ram_fraction=.8,cpu_fraction=.8,reserve_ram_bytes=128*2**20,
        memory_limit_bytes=256*2**20,memory_burst=True,max_wait=40.,memory_margin_fraction=.1)
    assert memory_ceiling(resources,facts)==int(facts['total_bytes']*.8)
    assert host_fraction(dict(resources,technical_cpu=True,ram_fraction=1.))==.8
    ordinary = dict(resources,memory_burst=False)
    assert memory_ceiling(ordinary,facts)==256*2**20
    manifest = read_json(args.manifest)
    paths = [str(Path(args.data_root)/next(row['image'] for row in manifest['cases'] if row['case_id']==name))
             for name in NAMES]
    context = mp.get_context('spawn')
    release = context.Event()
    ready = [context.Event(),context.Event()]
    result = context.Queue()
    request = RuntimeRequest('q-memory-elastic','control',root/'resources',root/'log',resources,
        ResourceDemand(fixed_bytes=64*2**20,cpu_slots=2,local_batches=[1]))
    began = perf_counter()
    with ResourceSession(request,context=context) as session:
        initial = session.capacity
        children = [context.Process(target=reader,args=(session.handle,path,done,release,result))
                    for path,done in zip(paths,ready)]
        try:
            for process in children:
                process.start()
            assert all(done.wait(40) for done in ready),'两例真实读者未取得资源额度'
            rows = [result.get(timeout=5) for _ in NAMES]
            grown = session.capacity
            assert grown>resources['memory_limit_bytes'] and grown>initial
            active = read_json(root/'resources/active.json')[0]
            assert active['ram_bytes']==grown and active['memory_burst']
            assert session.handle.state['project_limit_bytes']<=int(facts['total_bytes']*.8)
        finally:
            release.set()
            for process in children:
                if process.pid is not None:
                    process.join(15)
                    if process.is_alive():
                        process.terminate()
                        process.join(5)
        assert all(process.exitcode==0 for process in children)
        assert session.handle.state['reserved']==0
        generation = session.handle.state['plan_generation']
        assert not session.handle.state['waiting']
    assert read_json(root/'resources/active.json')==[]
    records = [json.loads(line) for line in (root/'log/events.jsonl').read_text(encoding='utf-8').splitlines()]
    growth = [row for row in records if row['event']=='memory_capacity_increased']
    assert growth and any(row['memory_bytes']>resources['memory_limit_bytes'] for row in growth)
    assert all(row['host_safety_bytes']>=int(facts['total_bytes']*.02) for row in growth
               if row['required_bytes']>resources['memory_limit_bytes'])
    from verify_memory_margin_real import control as ordinary_control
    ordinary_checks = ordinary_control(root/'ordinary')
    report = dict(date='2026-11-30',model='模型未提供',identity='先心代码助手1-2',state='passed',
        cases=NAMES,initial_bytes=initial,grown_bytes=grown,nominal_bytes=resources['memory_limit_bytes'],
        plan_generation=generation,readers=rows,seconds=perf_counter()-began,optimizer_updates=0,
        host=facts,growth=growth,ordinary_checks=ordinary_checks,parent_rss_bytes=psutil.Process().memory_info().rss,
        scope='实际两进程读者和动态额度扩展；使用较小常规额度验证控制路径，未实际分配100GB')
    write_json(args.report/'control.json',report)
    print(json.dumps(dict(state='passed',mode='control',grown_bytes=grown)),flush=True)


def compare(args):
    import nibabel as nib
    import numpy as np
    import psutil
    import torch
    from chd_segmentation.acceleration import ResourceSession,ResourceDemand,RuntimeRequest
    from chd_segmentation.acceleration.accounting import available
    from chd_segmentation.acceleration.legacy import SessionGuard
    from chd_segmentation.artifacts.store import read_json,write_json,file_digest
    from chd_segmentation.config import DEFAULTS
    from chd_segmentation.data.dataset import CaseDataset
    from chd_segmentation.models.q_route1.local_inputs import LocalWorkspace,frozen_plan
    from chd_segmentation.models.q_route1.preparation import Preparation,preparation_options
    from chd_segmentation.models.q_route1.validation_store import ValidationWorkspace
    from chd_segmentation.models.q_route1.validation import validity
    from chd_segmentation.models.q_route1.validation_network import LayerInference,localizer_forward
    from chd_segmentation.models.q_route1.validation_candidates import bounded_candidates
    from chd_segmentation.prediction.blocks import window_probabilities
    from chd_segmentation.prediction.slabs import slab_probabilities
    from verify_q_local_memory_real import bundles,prepare
    args.case_names,args.roi_xyz,args.target_spacing_xyz = NAMES,[[192,320],[192,320],[32,160]],[1.,1.,1.]
    original = read_json(args.manifest)
    inputs = [Path(args.data_root)/row[key] for row in original['cases'] if row['case_id'] in NAMES for key in ('image','label')]
    before = {str(path):(path.stat().st_size,path.stat().st_mtime_ns) for path in inputs}
    weight_hash = file_digest(args.pretrained)
    began = perf_counter()
    prepared = read_json(args.root/'course/prepared.json') if args.reuse_prepared else prepare(args.root,args)
    preprocessing_seconds = perf_counter()-began
    torch.set_num_threads(3)
    bundle,_ = bundles(args.root/'model',prepared,args.pretrained,NAMES)
    bundle.config['work_root'] = str(args.root)
    bundle.config['cpu_preparation'] = dict(enabled=True,max_threads=3,block_bytes=8*2**20,max_block_bytes=32*2**20)
    data = CaseDataset(prepared,dict(cache_bytes=0))
    resources = dict(DEFAULTS['resources'],device='cpu',cpu_threads=3,cpu_processes=1,cache_bytes=0,
        workers=0,max_workers=1,max_readers=1,memory_limit_bytes=8*2**30,reserve_ram_bytes=128*2**20,
        ram_fraction=.8,max_wait=60.,poll_seconds=.1)
    request = RuntimeRequest(str(args.root),'q-memory-region',args.root/'resources',args.root/'log',resources,
        ResourceDemand(fixed_bytes=2*2**30,cpu_slots=3,local_batches=[1]))
    rows,plans = [],[]
    def output(entry,work,p):
        if 'counts' in work.maps:
            work.drop(work.maps['counts'])
        valid = validity(entry,work,False)
        logits,features = localizer_forward(bundle.locator,entry['image'],valid,bundle.device,work)
        work.drop(valid)
        heat = LayerInference(work,bundle.device).unary(logits,torch.sigmoid)
        work.drop(logits)
        candidates = bounded_candidates(heat,entry['label'].shape,work,(4,4,8),.2,.8)
        return np.array(p,copy=True),np.array(features,copy=True),[asdict(row) for row in candidates]
    with ResourceSession(request) as session,SessionGuard(session.handle) as guard:
        guard.config = dict(resources=resources,resource_handle=session.handle,work_root=str(args.root))
        for name in NAMES:
            entry = data.get(name)
            config = dict(bundle.config,run_dir=str(args.root/'log'),work_root=str(args.root))
            identity = dict(case=name,case_id=name)
            options = dict(overlap=.5,blend='gaussian',window_batch=1)
            mark = perf_counter()
            with guard.admit(512*2**20,label='reference'),ValidationWorkspace(config,identity,8*2**20,guard,storage='disk') as work:
                probability = window_probabilities(entry['image'],bundle.base,bundle.spec['patch'],11,options,bundle.device,work)
                expected = output(entry,work,probability)
                del probability
            reference_seconds = perf_counter()-mark
            directory = args.root/name
            directory.mkdir(exist_ok=True)
            plan = frozen_plan(entry['label'].shape,bundle.spec['patch'],preparation_options(bundle.config['cpu_preparation']),0)
            mark = perf_counter()
            with guard.admit(plan['fixed_bytes'],label='slab'),LocalWorkspace(config,identity,8*2**20,guard,
                    directory=directory,storage='disk',array_budget_bytes=plan['array_bytes']) as work:
                runtime = Preparation(bundle.config,guard,entry,stage='local')
                try:
                    assert runtime.executor.cpu.request(3)>=3
                    runtime.executor.companion_threads = 2
                    probability = slab_probabilities(entry['image'],bundle.base,bundle.spec['patch'],11,options,
                        bundle.device,work,runtime,plan['slab_bytes'],prefetch=True,asynchronous=True)
                    work.computing(runtime,3)
                    actual = output(entry,work,probability)
                    del probability
                    metrics = runtime.executor.metrics()
                finally:
                    runtime.executor.close()
            errors = [float(np.abs(a-b).max()) for a,b in zip(expected[:2],actual[:2])]
            write_json(args.root/'candidate-comparison.json',dict(case_id=name,max_errors=errors,
                expected=expected[2],actual=actual[2]))
            for a,b in zip(expected[:2],actual[:2]):
                np.testing.assert_allclose(a,b,atol=5e-5,rtol=5e-4)
            assert expected[2]==actual[2]
            rows.append(dict(case_id=name,shape=list(entry['label'].shape),max_errors=errors,candidates_equal=True,
                reference_seconds=reference_seconds,slab_seconds=perf_counter()-mark,slab_bytes=plan['slab_bytes'],metrics=metrics))
            write_json(args.report/'comparison.json',dict(state='running',optimizer_updates=0,cases=rows))
            del expected,actual,entry
            gc.collect()
        # 使用真实已登记额度占满余量，检查已持有缓冲的边界无需新增申请。
        directory = args.root/'boundary'
        directory.mkdir(exist_ok=True)
        with LocalWorkspace(config,identity,8*2**20,guard,directory=directory,storage='disk') as work:
            with session.handle.condition:
                amount = available(session.handle.state)
            with guard.client.reserve(amount,purpose='held-memory-boundary'):
                assert guard.client.boundary().action=='wait'
                boundary_began = perf_counter()
                with work.boundary():
                    boundary_seconds = perf_counter()-boundary_began
                assert boundary_seconds<2
        peak = session.handle.state['peak_task_rss']
    for name in NAMES:
        row = next(row for row in original['cases'] if row['case_id']==name)
        shape = tuple(reversed(nib.load(str(Path(args.data_root)/row['image'])).shape[:3]))
        plan = frozen_plan(shape,(128,)*3,preparation_options({}),90_000_000_000,8)
        maximum = 256*math.prod(shape[1:])*48
        assert plan['storage']=='memory' or plan['slab_bytes']<=maximum
        plans.append(dict(case_id=name,raw_header_shape=shape,**plan))
    server_shape = (1000,1523,1523)
    server_plan = frozen_plan(server_shape,(128,)*3,preparation_options({}),90_000_000_000,8)
    assert server_plan['storage']=='disk' and server_plan['slab_bytes']<=256*1523*1523*48
    assert before=={str(path):(path.stat().st_size,path.stat().st_mtime_ns) for path in inputs}
    assert file_digest(args.pretrained)==weight_hash
    write_json(args.report/'comparison.json',dict(date='2026-11-30',model='模型未提供',identity='先心代码助手1-2',
        state='passed',cases=rows,raw_roi_xyz=args.roi_xyz,optimizer_updates=0,preprocessing_seconds=preprocessing_seconds,
        seconds=perf_counter()-began,peak_group_rss_bytes=peak,peak_vram_bytes=None,boundary_seconds=boundary_seconds,
        original_inputs_unchanged=True,full_case_budget_only=plans,server_logged_shape_budget_only=server_plan,
        scope='两例真实区域CPU滑窗、定位特征及候选比较；完整病例仅按原影像头信息核算，未做全CT或CUDA验证'))
    print(json.dumps(dict(state='passed',mode='compare',optimizer_updates=0)),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['control','compare'])
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--data-root',required=True)
    parser.add_argument('--pretrained',required=True)
    parser.add_argument('--reuse-prepared',action='store_true')
    args = parser.parse_args()
    initialize(args.root)
    args.report.mkdir(parents=True,exist_ok=True)
    (control if args.mode=='control' else compare)(args)


if __name__=='__main__':
    main()
