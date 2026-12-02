# 2026-12-02｜GPT-6｜代码助手2｜真实区域的旧版、串行及并行监督对照。
import argparse
from copy import deepcopy
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter,time
import types


PROJECT = Path(__file__).resolve().parents[1]


def write(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def worker(args):
    sys.path.insert(0,str(PROJECT/'src'))
    import nibabel as nib
    import numpy as np
    import psutil
    import torch
    from chd_segmentation.config import DEFAULTS
    from chd_segmentation.acceleration import ResourceSession,ResourceDemand,RuntimeRequest
    from chd_segmentation.datasets.manifest import LABELS
    from chd_segmentation.models.q3.dataset import CanonicalLabelArray,canonical_support
    from chd_segmentation.models.q3.l1.config import configure
    from chd_segmentation.models.q3.l1.targets import build_targets
    from chd_segmentation.models.q3.l1.blocked_targets import build_chunked_targets
    from chd_segmentation.models.q3.l1.inputs import pooled,preparation_config
    from chd_segmentation.models.q3.prepare import release_cpu_capacity
    from chd_segmentation.models.q3.memory import AGuard
    from chd_segmentation.models.q3.cache import PreparedCache,cache_lease,cleanup
    from chd_segmentation.models.q_route1.events import CLASSES
    from chd_segmentation.preprocessing.arrays import save_compressed,CompressedArray
    from chd_segmentation.acceleration.contracts import SafeBoundary
    from dataclasses import replace
    torch.set_num_threads(1)
    began = perf_counter()
    baseline_source = subprocess.check_output(['git','-C',str(PROJECT),'show',args.baseline_ref+':'+args.baseline_path])
    baseline = types.ModuleType('chd_segmentation.models.q3.l1.performance_baseline')
    baseline.__package__ = 'chd_segmentation.models.q3.l1'
    exec(compile(baseline_source,'git:'+args.baseline_ref+':'+args.baseline_path,'exec'),baseline.__dict__)
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    resources = dict(DEFAULTS['resources'],device='cpu',gpu_count=0,gpu_ids=None,cpu_processes=1,
        memory_limit_bytes=4*2**30,host_max_wait=5.,max_wait=5.,poll_seconds=.1)
    request = RuntimeRequest('q3-a-cpu-performance','cpu-prepare',args.root/'resources',args.root/'resource-log',
        resources,ResourceDemand(fixed_bytes=psutil.Process().memory_info().rss+128*2**20,cpu_slots=1))
    config = dict(run_dir=str(args.root/'run'),work_root=str(args.root),
        cpu_preparation=dict(enabled=True,max_threads=4,block_bytes=96*2**20,max_block_bytes=96*2**20,growth_seconds=.1),
        prepared_cache=dict(root=str(args.root/'compressed'),compression_chunk_bytes=65536))
    settings = configure(dict(mode='landmark_l1',enabled_tasks=[0,1,4]),PROJECT)
    config['localizer'] = settings
    result = dict(state='running',cases=[],updates=0,models_loaded=0,baseline_ref=args.baseline_ref)
    options = dict(compression_chunk_bytes=65536,compression_level=3)
    inputs = args.root/'inputs'
    inputs.mkdir()
    with ResourceSession(request) as session,AGuard(session.handle) as guard:
        guard.config = dict(resources=resources,work_root=str(args.root),run_dir=str(args.root/'resource-log'),
            logging=dict(heartbeat_seconds=15))
        for name in args.case:
            start = perf_counter()
            row = deepcopy(next(r for r in manifest['cases'] if r['case_id']==name))
            image,label = nib.load(str(args.data/row['image'])),nib.load(str(args.data/row['label']))
            section = tuple(slice(n//2-48,n//2+48) for n in label.shape)
            if any(s.start<0 or s.stop>n for s,n in zip(section,label.shape)):
                raise ValueError('原始病例不能提供本轮96立方真实区域')
            raw = np.asarray(label.dataobj[section],dtype=np.int16).transpose(2,1,0).copy()
            ct = np.asarray(image.dataobj[section],dtype=np.float32).transpose(2,1,0)[None].copy()
            save_compressed(inputs/(name+'-label.b2nd'),raw,options)
            save_compressed(inputs/(name+'-image.b2nd'),ct,options)
            labels = CanonicalLabelArray(CompressedArray(inputs/(name+'-label.b2nd')),row['unknown_classes'],LABELS['imagechd'])
            entry = dict(case_id=name,image=CompressedArray(inputs/(name+'-image.b2nd')),label=labels,
                unknown_classes=labels.unknown_classes,processed_spacing=tuple(row['spacing_xyz'][::-1]))
            canonical = np.asarray(labels)
            reference = build_targets(canonical_support(canonical,labels.unknown_classes,order=CLASSES),
                canonical>=0,entry['processed_spacing'],settings)
            times = {}
            def equal(actual):
                for key in ('heat','mask','offset','offset_mask'):
                    torch.testing.assert_close(actual[key],reference[key],rtol=0,atol=0)
                assert actual['points']==reference['points'] and actual['states']==reference['states']
                assert actual['collisions']==reference['collisions']
            for mode,threads in (('baseline',1),('serial',1),('parallel',4)):
                current = deepcopy(config)
                current['cpu_preparation']['max_threads'] = threads
                began_mode = perf_counter()
                with guard.admit(64*2**20,label='real_target_outputs'):
                    function = baseline.build_chunked_targets if mode=='baseline' else build_chunked_targets
                    actual = function(entry,settings,guard,current,mode)
                    equal(actual)
                times[mode] = perf_counter()-began_mode
            pool_config = dict(config,cpu_preparation=dict(config['cpu_preparation'],max_threads=2))
            with guard.admit(16*2**20,label='real_pooled_outputs'):
                actual_image,actual_valid = pooled(entry,pool_config,guard,'pool')
                expected_image = torch.nn.functional.avg_pool3d(torch.from_numpy(ct)[None],2,2)
                torch.testing.assert_close(actual_image,expected_image,rtol=0,atol=0)
                assert actual_valid.min()==1 and actual_valid.max()==1
            prepared = dict(storage=dict(root=str(inputs),cases={name:dict(roi=[[s.start,s.stop] for s in section],
                image=str(args.data/row['image']),label=str(args.data/row['label']))}),manifest=dict(data_root=str(args.data)))
            cache = PreparedCache(config,prepared,'targets',dict(localizer=settings))
            cache.guard = guard
            with cache_lease(config,prepared):
                cache.get(entry,lambda:actual,32*2**20)
                def no_rebuild():
                    raise AssertionError('相同科学身份的完整缓存不得重建')
                reused = cache.get(entry,no_rebuild,32*2**20)
                equal(reused)
            assert cleanup(config,prepared)['root_absent']
            result['cases'].append(dict(case_id=name,shape=list(raw.shape),seconds=perf_counter()-start,
                timings=times,exact_targets=True,compressed_input=True,compressed_cache_equal=True,pool_equal=True))
            del actual,reused,reference,expected_image,actual_image,actual_valid,entry,labels,ct,raw,canonical,cache
            gc.collect()
        # 实际重规划会话承诺额度后，在无活动张量预留的安全位置归还。
        session.replan(replace(session.applied_demand,fixed_bytes=2*2**30),safe_boundary=SafeBoundary('before_case'))
        before = session.capacity
        release_cpu_capacity(session)
        result['capacity_returned'] = dict(before=before,after=session.capacity,released=before-session.capacity)
        assert session.capacity<before
        events = [json.loads(s) for s in (args.root/'run/parallel/events.jsonl').read_text(encoding='utf-8').splitlines()]
        targets = [r for r in events if r['event']=='q3_l1_targets_prepared']
        assert len(targets)==len(args.case) and all(r['peak_threads']>=2 for r in targets)
        result['parallel'] = targets
        assert preparation_config(dict(cpu_preparation=dict(block_bytes=2*2**30,max_block_bytes=None)))[
            'cpu_preparation']['max_block_bytes']==16*2**30
        result['rss_bytes'] = psutil.Process().memory_info().rss
    result.update(state='passed',seconds=perf_counter()-began,cuda_initialized=torch.cuda.is_initialized())
    assert not result['cuda_initialized']
    write(args.root/'performance.progress.json',result)


def main():
    parser = argparse.ArgumentParser()
    for name in ('root','report','data','manifest','tool-root'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--baseline-ref',required=True)
    parser.add_argument('--baseline-path',default='src/chd_segmentation/models/q3/l1/blocked_targets.py')
    parser.add_argument('--case',action='append',required=True)
    parser.add_argument('--deadline-epoch',type=float,required=True)
    parser.add_argument('--worker',action='store_true')
    args = parser.parse_args()
    if not sys.dont_write_bytecode or not 1<=len(args.case)<=2 or len(set(args.case))!=len(args.case):
        raise ValueError('必须使用python -B，且限定1–2个不重复真实病例')
    if args.worker:
        worker(args)
        return
    from run_q3_case_entry import run_entry
    from check_windows_inventory import inventory
    root = args.root.resolve()
    if (root!=args.root.absolute() or root.exists() or args.report.exists() or root.is_relative_to(PROJECT) or
            root.is_relative_to(args.data.resolve()) or args.data.resolve().is_relative_to(root)):
        raise ValueError('测试根必须为明确指定、尚不存在且独立于源码及原始数据的目录')
    root.mkdir(parents=True)
    owner = dict(protocol='q3-a-cpu-performance',pid=os.getpid(),root=str(root))
    write(root/'test-owner.json',owner)
    environment = dict(os.environ,CHD_RUNTIME_DIR=str(root/'runtime'),PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',OMP_NUM_THREADS='1')
    environment.pop('CHD_CODE_SNAPSHOT',None)
    began = perf_counter()
    result = dict(date='2026-12-02',model='GPT-6',identity='代码助手2',state='failed',updates=0,models_loaded=0)
    try:
        command = [sys.executable,'-B',str(Path(__file__).resolve()),*sys.argv[1:],'--worker']
        result['step'] = run_entry(command,PROJECT,environment,root,'performance',min(1200,args.deadline_epoch-time()),
            6*2**30,800,512*2**20,args.tool_root)
        result['progress'] = json.loads((root/'performance.progress.json').read_text(encoding='utf-8'))
        result['state'] = 'passed'
    finally:
        result.update(seconds=perf_counter()-began,error=repr(sys.exception()) if sys.exception() else None)
        jobs = [json.loads(p.read_text(encoding='utf-8')) for p in root.glob('*.job.json')]
        result['job_receipts'] = jobs
        if not jobs or not all(j['all_workers_exited'] for j in jobs):
            raise RuntimeError('缺少进程退出证据，保留现场')
        files = inventory(root)
        result['logs'] = {p.name:p.read_text(encoding='utf-8',errors='replace') for p in root.glob('*.log')}
        result['cleanup'] = dict(root=str(root),files=len(files),bytes=sum(v['bytes'] for v in files))
        write(args.report,result)
        if root!=args.root.absolute() or root.is_symlink() or json.loads((root/'test-owner.json').read_text(encoding='utf-8'))!=owner:
            raise ValueError('测试根的完整路径或本批归属不符')
        shutil.rmtree(root)
        result['cleanup']['root_absent'] = not root.exists()
        write(args.report,result)
        print(json.dumps(dict(state=result['state'],seconds=result['seconds'],report=str(args.report)),ensure_ascii=False))


if __name__=='__main__':
    main()
