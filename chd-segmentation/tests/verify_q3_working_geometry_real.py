# 2026-11-30｜GPT-6｜代码助手2｜两例统一预处理与L1真实数组几何验收。
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter,time

PROJECT = Path(__file__).resolve().parents[1]


def dump(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def worker(args):
    sys.path.insert(0,str(PROJECT/'src'))
    import nibabel as nib
    import numpy as np
    import psutil
    import torch
    from torch.nn import functional as F
    from scipy.ndimage import map_coordinates
    from chd_segmentation.config import DEFAULTS
    from chd_segmentation.datasets.manifest import LABELS
    from chd_segmentation.preprocessing.planning import fit_plan,plan_request
    from chd_segmentation.models.stunet.preprocess import StunetTransform
    from chd_segmentation.acceleration import ResourceSession,ResourceDemand,RuntimeRequest
    from chd_segmentation.acceleration.legacy import SessionGuard
    from chd_segmentation.models.q3.space import to_mm,source_index_affine
    from chd_segmentation.models.q3.l1.space import local_affine,working_source,coordinate_contract
    from chd_segmentation.models.q3.l1.geometry import local_labels,fusion_region,transform
    from chd_segmentation.models.q3.l1.candidates import candidate
    from chd_segmentation.models.q3.dataset import canonical_labels
    from chd_segmentation.models.q_route1.geometry import crop_local_input
    from chd_segmentation.models.q3.fusion import DeltaFusion
    from chd_segmentation.models.q3.l1.evaluation import evaluate
    from chd_segmentation.models.q3.evidence import evaluate_evidence
    from unittest import TestCase
    torch.set_num_threads(2)
    started = perf_counter()
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    rows,regions = [],{}
    for index,name in enumerate(('ct_1003','ct_1126')):
        row = deepcopy(next(v for v in manifest['cases'] if v['case_id']==name))
        row.update(image=str(args.data/(name+'_image.nii.gz')),label=str(args.data/(name+'_label.nii.gz')),
                   roles=['train'] if index==0 else ['validation'])
        shape = nib.load(row['image']).shape
        regions[name] = [[n//2-16,n//2+16] for n in shape]
        rows.append(row)
    cfg = deepcopy(DEFAULTS)
    cfg.update(dataset='imagechd',scope='technical',manifest=str(args.manifest),pretrained=str(args.pretrained.resolve(strict=True)),
               run_dir=str(args.root/'planning'),work_root=str(args.root))
    cfg['technical']['roi_xyz'] = regions[rows[0]['case_id']]
    cfg['planning'].update(samples_per_case=1024,max_samples=1024)
    cfg['resources'].update(device='cpu',gpu_count=0,max_wait=30,wait_seconds=30,poll_seconds=.5)
    technical = dict(dataset='imagechd',scope='technical',cases=rows)
    # 真实小区域仅生成本次技术计划；服务器冻结统计及正式数组保持原样。
    plan = fit_plan(cfg,technical,plan_request(cfg,technical))
    result = dict(state='running',cases=[],updates=0,models_loaded=0,
        plan_scope='one_real_training_region_technical_only',clinical_ras_verified=False)
    request = RuntimeRequest('q3-working-geometry','geometry',args.root/'resources',args.root/'resource-log',cfg['resources'],
        ResourceDemand(fixed_bytes=psutil.Process().memory_info().rss+128*2**20,cpu_slots=2))
    with ResourceSession(request) as session,SessionGuard(session.handle) as guard:
        for row in rows:
            mark = perf_counter()
            with guard.admit(1536*2**20,label='q3_real_geometry') as ready:
                if ready is None:
                    raise InterruptedError('真实几何验收资源等待取消')
                prepared = dict(technical=dict(roi_xyz=regions[row['case_id']]),plan=plan,
                    dataset_json=dict(labels={n:i for i,n in enumerate(LABELS['imagechd'])}))
                entry = StunetTransform(prepared,cfg['resources']['reserve_ram_bytes'],
                    log_dir=args.root/'preprocessing')(row)
                entry.update(source_plan=plan,processed_spacing=plan['configurations']['3d_fullres']['spacing'])
                source = working_source(entry,row)
                source_index = source_index_affine(entry,(0,0,0))
                affine = local_affine(entry,(0,0,0),row)
                forward = plan['transpose_forward']
                before = np.asarray(entry['properties']['shape_after_cropping_and_before_resampling'])
                shape = np.asarray(entry['image'].shape[1:])
                points = np.asarray(np.unravel_index(np.abs(entry['image'][0]).argmax(),shape),dtype=float)[None]
                cropped = (points+.5)*before/shape-.5
                native_zyx = (cropped+np.asarray(entry['properties']['bbox_used_for_cropping'])[:,0])[:,np.argsort(forward)]
                xyz = native_zyx[:,::-1]+np.asarray(entry['roi_xyz'])[:,0]
                np.testing.assert_allclose(to_mm(points,source_index),xyz,atol=1e-10)
                np.testing.assert_allclose(to_mm(points,affine),to_mm(xyz,source),atol=1e-10)
                np.testing.assert_allclose(np.linalg.solve(affine[:3,:3],(to_mm(points,affine)-affine[:3,3]).T).T,
                                           points,atol=1e-10)
                raw,unknown = canonical_labels(entry['label'],entry['unknown_classes'],LABELS['imagechd'])
                # 原生真实标签的one-hot仅用于几何接口，不代表模型预测或分割效果。
                base = F.one_hot(torch.from_numpy(raw.astype(np.int64).clip(0)),11).permute(3,0,1,2)[None].float()
                views = []
                for size in (128,160):
                    roi = candidate(points[0],0,.5,low=size==160)
                    raw_inputs,edit = crop_local_input(entry['image'],base,roi.start,size)
                    inputs = raw_inputs if size==128 else F.interpolate(raw_inputs[:,:1],size=(128,)*3,
                        mode='trilinear',align_corners=False)
                    expected = affine @ np.array([[1,0,0,roi.start[0]],[0,1,0,roi.start[1]],
                        [0,0,1,roi.start[2]],[0,0,0,1]]) @ transform(size)
                    mapped = local_affine(entry,roi.start,row) @ transform(size)
                    np.testing.assert_allclose(mapped,expected,atol=1e-10)
                    labels = local_labels(entry,roi)
                    assert labels.shape==(128,)*3
                    # 使用实际影像核心值验证融合接口的尺寸、偏移和加权插值。
                    core = inputs[:,:1,16:112,16:112,16:112]
                    weight = torch.ones((96,)*3)
                    delta,start,weights = fusion_region(core,weight,roi.start,roi)
                    core_size = size*3//4
                    assert delta.shape[-3:]==(core_size,)*3 and start==roi.core_start
                    np.testing.assert_allclose(to_mm(np.array([[-.5]*3,[core_size-.5]*3]),local_affine(entry,start,row)),
                        to_mm(np.array([[15.5]*3,[111.5]*3]),mapped),atol=1e-10)
                    probe = np.stack(np.meshgrid(*([np.array([0,core_size//2,core_size-1])]*3),indexing='ij')).reshape(3,-1)
                    expected_delta = map_coordinates(core[0,0].numpy(),(probe+.5)*96/core_size-.5,
                        order=1,mode='nearest',prefilter=False)
                    np.testing.assert_allclose(delta[0,0][tuple(probe)].numpy(),expected_delta,atol=5e-5,rtol=1e-5)
                    assert bool((weights==1).all())
                    views.append(dict(source_size=size,network_size=128,source_core_size=core_size,
                        source_core_start=list(start),coordinate_roundtrip=True,fusion=True))
                    del raw_inputs,inputs,edit,delta,core,weight,weights,expected_delta
                # 融合零修正应逐元素保持实际标签概率，恢复沿用公共restore的原网格接口。
                fusion = DeltaFusion(base,list(range(11)),None)
                torch.testing.assert_close(fusion.finish(),base,rtol=0,atol=0)
                coordinates = coordinate_contract(dict(localizer=dict(mode='landmark_l1')),dict(dataset='imagechd'))
                assert coordinates['space']=='author_local_mm' and not coordinates['patient_ras_verified']
                coordinate_record = dict(case_id=row['case_id'],space=coordinates['space'],coordinates=coordinates)
                with TestCase().assertRaises(ValueError):
                    evaluate_evidence(coordinate_record,{}, {})
                with TestCase().assertRaises(ValueError):
                    evaluate(dict(schema='q3-a-l1-landmarks-v1',space='RAS_mm',cases={row['case_id']:{}}),
                             {row['case_id']:coordinate_record})
                result['cases'].append(dict(case_id=row['case_id'],source_region=regions[row['case_id']],
                    processed_shape=list(map(int,shape)),source_units=entry['source_units'],working_affine=source.tolist(),
                    views=views,ras_reference_isolated=True,seconds=perf_counter()-mark))
                if args.review:
                    from verify_q3_review_components_real import verify
                    result['cases'][-1]['review'] = verify(entry,row,guard)
                    result['models_loaded'] += 2
                del entry,base,fusion
    result.update(state='passed',seconds=perf_counter()-started,peak_rss_bytes=psutil.Process().memory_info().peak_wset,
                  cuda_initialized=torch.cuda.is_initialized())
    dump(args.root/'geometry.progress.json',result)


def main():
    parser = argparse.ArgumentParser()
    for key in ('root','report','data','manifest','tool-root','pretrained'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--review',action='store_true')
    parser.add_argument('--deadline-epoch',type=float,required=True)
    args = parser.parse_args()
    if not sys.dont_write_bytecode:
        raise ValueError('请使用python -B')
    if args.worker:
        worker(args)
        return
    from run_q3_case_entry import run_entry
    from check_windows_inventory import inventory
    root = args.root.resolve()
    if root.exists() or args.report.exists():
        raise FileExistsError('工作根及报告必须使用新的本批路径')
    root.mkdir(parents=True)
    environment = dict(os.environ,CHD_RUNTIME_DIR=str(root/'runtime'),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2')
    environment.pop('CHD_CODE_SNAPSHOT',None)
    began = perf_counter()
    result = dict(date='2026-11-30',model='GPT-6',identity='代码助手2',state='failed',updates=0,models_loaded=0)
    try:
        command = [sys.executable,'-B',str(Path(__file__).resolve()),*sys.argv[1:],'--worker']
        result['step'] = run_entry(command,PROJECT,environment,root,'geometry',min(600,args.deadline_epoch-time()),
                                   6*2**30,800,512*2**20,args.tool_root)
        result['progress'] = json.loads((root/'geometry.progress.json').read_text(encoding='utf-8'))
        result['state'] = 'passed'
    finally:
        result.update(seconds=perf_counter()-began,error=repr(sys.exception()) if sys.exception() else None)
        jobs = [json.loads(p.read_text(encoding='utf-8')) for p in root.glob('*.job.json')]
        if not jobs or not all(j['all_workers_exited'] for j in jobs):
            raise RuntimeError('缺少进程退出证据，保留现场')
        files = inventory(root)
        result['logs'] = {p.name:p.read_text(encoding='utf-8',errors='replace') for p in root.glob('*.log')}
        result['cleanup'] = dict(root=str(root),files=len(files),bytes=sum(v['bytes'] for v in files))
        dump(args.report,result)
        shutil.rmtree(root)
        result['cleanup']['root_absent'] = not root.exists()
        dump(args.report,result)
        print(json.dumps(dict(state=result['state'],seconds=result['seconds'],report=str(args.report)),ensure_ascii=False))


if __name__=='__main__':
    main()
