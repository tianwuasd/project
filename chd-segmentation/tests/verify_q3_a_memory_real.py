# 2026-12-01｜GPT-6｜代码助手2｜两例真实区域的分块目标及内存等待验收。
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter, time
from unittest import TestCase

PROJECT = Path(__file__).resolve().parents[1]


def write(path, value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def worker(args):
    sys.path.insert(0,str(PROJECT/'src'))
    import nibabel as nib
    import numpy as np
    import psutil
    import torch
    from chd_segmentation.config import DEFAULTS
    from chd_segmentation.acceleration import ResourceSession,ResourceDemand,RuntimeRequest
    from chd_segmentation.models.q3.memory import AGuard
    from chd_segmentation.models.q3.dataset import CanonicalLabelArray,canonical_labels,canonical_support
    from chd_segmentation.models.q3.l1.config import configure
    from chd_segmentation.models.q3.l1.inputs import targets,pooled
    from chd_segmentation.models.q3.l1.targets import build_targets
    from chd_segmentation.models.q3.l1.blocked_targets import build_chunked_targets
    from chd_segmentation.models.q3.cache import PreparedCache,cache_lease,cleanup
    from chd_segmentation.models.q_route1.events import CLASSES
    from chd_segmentation.models.q_route1.training_inputs import grid_plan
    from chd_segmentation.datasets.manifest import LABELS
    torch.set_num_threads(2)
    began = perf_counter()
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    resources = deepcopy(DEFAULTS['resources'])
    resources.update(device='cpu',gpu_count=0,gpu_ids=None,cpu_processes=1,cpu_fraction=.8,
        ram_fraction=.8,memory_limit_bytes=4*2**30,max_wait=30.,wait_seconds=30.,technical_cpu=False)
    request = RuntimeRequest('q3-a-memory-real','prepare',args.root/'resources',args.root/'resource-log',resources,
        ResourceDemand(fixed_bytes=psutil.Process().memory_info().rss+256*2**20,cpu_slots=2))
    cfg = dict(run_dir=str(args.root/'run'),work_root=str(args.root),
        cpu_preparation=dict(enabled=True,max_threads=2),
        prepared_cache=dict(root=str(args.root/'compressed'),compression_chunk_bytes=65536))
    settings = configure(dict(mode='landmark_l1',enabled_tasks=[0,1,4]),PROJECT)
    cfg['localizer'] = settings
    result = dict(cases=[],updates=0,models_loaded=0,cuda_initialized=False)
    with ResourceSession(request) as session,AGuard(session.handle) as guard:
        guard.config = dict(run_dir=str(args.root/'resource-log'),work_root=str(args.root),resources=resources,
            logging=dict(heartbeat_seconds=15))
        native = LABELS['imagechd']
        for name in ('ct_1003','ct_1126'):
            start = perf_counter()
            row = deepcopy(next(r for r in manifest['cases'] if r['case_id']==name))
            img,lab = nib.load(str(args.data/(name+'_image.nii.gz'))),nib.load(str(args.data/(name+'_label.nii.gz')))
            section = tuple(slice(n//2-16,n//2+16) for n in lab.shape)
            raw = np.asarray(lab.dataobj[section],dtype=np.int16).transpose(2,1,0).copy()
            image = np.asarray(img.dataobj[section],dtype=np.float32).transpose(2,1,0)[None].copy()
            view = CanonicalLabelArray(raw,row['unknown_classes'],native)
            canonical,unknown = canonical_labels(raw,row['unknown_classes'],native)
            np.testing.assert_array_equal(np.asarray(view),canonical)
            assert view.unknown_classes==unknown
            spacing = tuple(row['spacing_xyz'][::-1])
            entry = dict(case_id=name,image=image,label=view,unknown_classes=unknown,processed_spacing=spacing)
            reference = build_targets(canonical_support(canonical,unknown,order=CLASSES),canonical>=0,spacing,settings)
            halo = tuple(int(np.ceil(settings['radius_mm']/s))+1 for s in spacing)
            minimum = grid_plan((1,1,1),halo,2*2**30,192)['minimum_workspace_bytes']
            cfg['cpu_preparation'].update(block_bytes=minimum,max_block_bytes=minimum)
            with guard.admit(8*2**20,label='real_target_output'):
                actual = targets(entry,row,cfg,guard,'localizer',{})
            for key in ('heat','mask','offset','offset_mask'):
                torch.testing.assert_close(actual[key],reference[key],rtol=0,atol=0)
            assert actual['states']==reference['states'] and actual['points']==reference['points']
            assert actual['collisions']==reference['collisions']
            support = canonical_support(canonical,unknown,order=CLASSES)
            # 原始区域按现有CHD1282类别合同读取时，目标也保持一致。
            from chd_segmentation.models.q_route1.adapter import allowed
            np.testing.assert_array_equal(support,allowed(canonical,unknown,'chd1282'))
            prepared = dict(storage=dict(root=str(args.root/'source'),cases={name:dict(
                image=str(args.data/(name+'_image.nii.gz')),roi=[[s.start,s.stop] for s in section])}),
                manifest=dict(data_root=str(args.data)))
            cache = PreparedCache(cfg,prepared,'targets',dict(case=name,settings=settings,spacing=spacing))
            cache.guard = guard
            with cache_lease(cfg,prepared):
                stored = cache.get(entry,lambda:actual,8*2**20)
                def no_rebuild():
                    raise AssertionError('完整缓存不应重新计算')
                reused = cache.get(entry,no_rebuild,8*2**20)
                for key in ('heat','mask','offset','offset_mask'):
                    torch.testing.assert_close(stored[key],reused[key],rtol=0,atol=0)
            cleaned = cleanup(cfg,prepared)
            assert cleaned['root_absent']
            result['cases'].append(dict(case_id=name,source_region=[(s.start,s.stop) for s in section],
                shape=list(raw.shape),spacing=list(spacing),minimum_block_bytes=minimum,
                target_equal=True,point_counts=[len(p) for p in actual['points']],states=actual['states'],
                cache_hit_equal=True,canonical_mapping_equal=True,seconds=perf_counter()-start))
        # 真实公共会话持有一份申请，再请求超过整个项目容量的字节数；不实际分配该数组。
        guard.client.handle.resources = dict(guard.client.handle.resources,max_wait=None)
        started = perf_counter()
        with guard.admit(4*2**20,label='real_outer_reservation'):
            with TestCase().assertRaisesRegex(MemoryError,'新增申请'):
                with guard.admit(8*2**30,label='real_impossible_nested_request'):
                    raise AssertionError('不可能的申请不能成功')
        result.update(impossible_request_rejected=True,rejection_seconds=perf_counter()-started)
        assert result['rejection_seconds']<10
        with session.handle.condition:
            assert not session.handle.state['waiting'] and not session.handle.state['claims']
        result['rss_bytes'] = psutil.Process().memory_info().rss
    result.update(state='passed',seconds=perf_counter()-began,cuda_initialized=torch.cuda.is_initialized())
    assert not result['cuda_initialized']
    write(args.root/'memory.progress.json',result)


def main():
    parser = argparse.ArgumentParser()
    for name in ('root','report','data','manifest','tool-root'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--deadline-epoch',type=float,required=True)
    parser.add_argument('--worker',action='store_true')
    args = parser.parse_args()
    if not sys.dont_write_bytecode:
        raise ValueError('必须使用python -B')
    if args.worker:
        worker(args)
        return
    from run_q3_case_entry import run_entry
    from check_windows_inventory import inventory
    root = args.root.resolve()
    if root.exists() or args.report.exists():
        raise FileExistsError('本轮工作根和报告必须不存在')
    root.mkdir(parents=True)
    environment = dict(os.environ,CHD_RUNTIME_DIR=str(root/'runtime'),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2')
    environment.pop('CHD_CODE_SNAPSHOT',None)
    began = perf_counter()
    result = dict(date='2026-12-01',model='GPT-6',identity='代码助手2',state='failed',updates=0,models_loaded=0)
    try:
        command = [sys.executable,'-B',str(Path(__file__).resolve()),*sys.argv[1:],'--worker']
        result['step'] = run_entry(command,PROJECT,environment,root,'memory',min(900,args.deadline_epoch-time()),
            6*2**30,800,512*2**20,args.tool_root)
        result['progress'] = json.loads((root/'memory.progress.json').read_text(encoding='utf-8'))
        result['state'] = 'passed'
    finally:
        result.update(seconds=perf_counter()-began,error=repr(sys.exception()) if sys.exception() else None)
        jobs = [json.loads(p.read_text(encoding='utf-8')) for p in root.glob('*.job.json')]
        if not jobs or not all(j['all_workers_exited'] for j in jobs):
            raise RuntimeError('缺少进程退出证据，保留本批目录')
        files = inventory(root)
        result['logs'] = {p.name:p.read_text(encoding='utf-8',errors='replace') for p in root.glob('*.log')}
        result['cleanup'] = dict(root=str(root),files=len(files),bytes=sum(v['bytes'] for v in files))
        write(args.report,result)
        if not root.is_relative_to(Path('D:/projects/back/t17/chd-segmentation-assistant2').resolve()):
            raise ValueError('本批清理路径超出批准根目录')
        shutil.rmtree(root)
        result['cleanup']['root_absent'] = not root.exists()
        write(args.report,result)
        print(json.dumps(dict(state=result['state'],seconds=result['seconds'],report=str(args.report)),ensure_ascii=False))


if __name__=='__main__':
    main()
