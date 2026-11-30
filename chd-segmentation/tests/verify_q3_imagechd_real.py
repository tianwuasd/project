# 2026-11-30｜GPT-6｜代码助手2｜两例真实区域的未知监督、L1更新恢复及原生投影验收。
import argparse
from dataclasses import asdict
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
    from chd_segmentation.config import DEFAULTS
    from chd_segmentation.acceleration import ResourceSession,ResourceDemand,RuntimeRequest
    from chd_segmentation.acceleration.legacy import SessionGuard
    from chd_segmentation.models.workflow import save_state,load_state
    from chd_segmentation.training.checkpoint import tensors_equal
    from chd_segmentation.models.q_route1.adapter import allowed
    from chd_segmentation.models.q_route1.events import CLASSES
    from chd_segmentation.models.q3.dataset import native_labels,canonical_labels,project_probabilities,export_blocks,case_rows
    from chd_segmentation.models.q3.l1.config import configure
    from chd_segmentation.models.q3.l1.network import LocalizerL1
    from chd_segmentation.models.q3.l1.targets import build_targets,losses,encode_point,decode_point
    from chd_segmentation.models.q3.l1.candidates import select
    from chd_segmentation.models.q3.dense import DenseModel
    from chd_segmentation.models.q3.l1.workspace import LandmarkWorkspace
    from chd_segmentation.models.q3.space import LABELS
    import yaml
    torch.set_num_threads(2)
    torch.manual_seed(20261130)
    began = perf_counter()
    settings = configure(dict(mode='landmark_l1',enabled_tasks=[0,1,4]),PROJECT)
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    native = native_labels(dict(dataset='imagechd',dataset_json=dict(labels={n:i for i,n in enumerate(CLASSES[:8])})))
    resources = dict(DEFAULTS['resources'],device='cpu',max_wait=30,poll_seconds=.5)
    request = RuntimeRequest('imagechd-l1','components',args.root/'resources',args.root/'resource-log',resources,
        ResourceDemand(fixed_bytes=psutil.Process().memory_info().rss+128*2**20,cpu_slots=2))
    result = dict(state='running',phase=args.worker,cases=[],updates=0,models_loaded=0)
    with ResourceSession(request) as session,SessionGuard(session.handle) as guard,guard.admit(512*2**20,label='imagechd-components') as ready:
        assert ready is not None
        guard.config = dict(resources=resources,work_root=str(args.root),run_dir=str(args.root/'run'),
                            logging=dict(heartbeat_seconds=15,case_details=True))
        entries,raw_entries = [],[]
        for name in ('ct_1003','ct_1126'):
            row = next(v for v in manifest['cases'] if v['case_id']==name)
            image_file,label_file = [args.data/(name+'_'+kind+'.nii.gz') for kind in ('image','label')]
            header = nib.load(image_file)
            shape = header.shape
            roi = tuple(slice(max(0,n//2-16),max(0,n//2-16)+32) for n in shape)
            image = np.array(header.dataobj[roi],dtype=np.float32,copy=True).transpose(2,1,0).copy()
            raw = np.array(nib.load(label_file).dataobj[roi],dtype=np.int16,copy=True).transpose(2,1,0).copy()
            assert image.shape==raw.shape==(32,32,32)
            canonical,unknown = canonical_labels(raw,row['unknown_classes'],native)
            support = allowed(canonical,unknown,'chd1282')
            background = raw==0
            if background.any():
                assert support[[CLASSES.index(n) for n in ('PV','SVC','IVC')]][:,background].all()
                if 5 in row['unknown_classes']:
                    assert support[CLASSES.index('Myo')][background].all()
            target = build_targets(support,raw>=0,list(reversed(row['spacing_xyz'])),settings)
            assert all(target['states'][k]=='unknown' and not target['mask'][:,k].any() for k in (2,3,5))
            point = np.asarray(np.unravel_index(np.abs(image).argmax(),image.shape),dtype=float)
            index,offset = encode_point(point)
            np.testing.assert_allclose(decode_point(index,offset),point,atol=1e-12)
            # 同一真实原生标签的两条现有类别转换接口应严格一致。
            expected = np.where(raw<0,-1,np.asarray([LABELS.index(n) for n in native])[raw.clip(0)])
            np.testing.assert_array_equal(canonical,expected)
            chd_raw,chd_unknown = canonical_labels(canonical,unknown,LABELS)
            np.testing.assert_array_equal(chd_raw,canonical)
            assert chd_unknown==unknown
            image = (image-image.mean())/max(float(image.std()),1.)
            inputs = torch.from_numpy(image)[None,None]
            pooled = F.avg_pool3d(inputs,2,2)
            valid = torch.ones_like(pooled)
            entries.append((pooled,valid,target))
            raw_entries.append(dict(case_id=name,image=image[None],label=raw,unknown_classes=row['unknown_classes'],
                processed_spacing=list(reversed(row['spacing_xyz'])),spacing_xyz=row['spacing_xyz'],
                source_shape_xyz=list(shape),source_affine=header.affine.tolist(),source_units=header.header.get_xyzt_units()[0],
                roi_xyz=[[s.start,s.stop] for s in roi],source_plan=dict(transpose_forward=[0,1,2]),
                properties=dict(shape_after_cropping_and_before_resampling=[32]*3,bbox_used_for_cropping=[[0,32]]*3)))
            result['cases'].append(dict(case_id=name,roi=[[s.start,s.stop] for s in roi],shape=list(raw.shape),
                unknown_classes=row['unknown_classes'],unavailable_states=[target['states'][k] for k in (2,3,5)],
                supervised_voxels=int(target['mask'].sum()),offsets=int(target['offset_mask'].sum())))
        derived = dict(dataset='imagechd',manifest=dict(cases=[v for v in manifest['cases'] if v['case_id'] in ('ct_1003','ct_1126')]))
        assert all(r['patient']==name for name,r in case_rows(derived).items())
        model = LocalizerL1()
        optimizer = torch.optim.AdamW(model.parameters(),lr=.0002)
        result['models_loaded'] = 1
        if args.worker=='resume':
            saved = load_state(args.root/'component.pt')
            model.load_state_dict(saved['model'],strict=True)
            optimizer.load_state_dict(saved['optimizer'])
            assert tensors_equal(model.state_dict(),saved['model']) and tensors_equal(optimizer.state_dict(),saved['optimizer'])
            torch.set_rng_state(saved['rng'])
            assert torch.equal(torch.get_rng_state(),saved['rng'])
            result['restored_model_optimizer_rng'] = True
        if args.compressed and args.worker=='first':
            save_state(args.root/'frozen-component.pt',dict(model=model.state_dict()))
        model.eval()
        with torch.no_grad():
            located = model.forward_pooled(*entries[1][:2])
            candidates = select(located['heatmap'][0].numpy(),located['offset'][0].numpy(),(32,)*3,settings,budget=24)
            json.dumps([asdict(v) for v in candidates],allow_nan=False)
            recipe = yaml.safe_load((PROJECT/'configs/models/q3_a_l1.yaml').read_text(encoding='utf-8'))
            local = DenseModel(recipe['q3'],LABELS).eval()
            # 真实L1上下文经局部上下文投影及概率头；不冒充完整局部前向或冻结基座输出。
            context = local.backbone.context(located['features'])
            logits = local.head(context[:,:24])[:,-11:]
            probability = logits.softmax(1)
            projected = project_probabilities(probability,native)
            torch.testing.assert_close(projected.sum(1),probability.sum(1))
            torch.testing.assert_close(projected[:,0],probability[:,[LABELS.index(n) for n in ('background','PV','SVC','IVC')]].sum(1))
            torch.testing.assert_close(project_probabilities(probability,LABELS),probability)
            values = probability[:,[LABELS.index(n) for n in CLASSES]].clone()
            config = dict(work_root=str(args.root),resources=resources)
            with LandmarkWorkspace(config,dict(route='Q3-A',case_id='component',phase=args.worker),16*2**20) as workspace:
                torch.testing.assert_close(export_blocks(values,native,workspace),projected)
            result.update(candidate_json=True,candidates=len(candidates),local_context_and_probability_head=True,
                          source_of_probabilities='真实L1上下文经未训练局部组件，未加载r2基座',native_projection=True)
        if args.compressed:
            from verify_q3_prepared_component import verify
            result['compressed'] = verify(args,guard,raw_entries,entries,manifest,native,settings,located,probability,candidates)
        if not (args.worker=='resume' and args.resume_check_only):
            model.train()
            update_started = perf_counter()
            optimizer.zero_grad(set_to_none=True)
            output = model.forward_pooled(*entries[0][:2])
            terms = losses(output['logits'],output['offset'],entries[0][2])
            assert terms
            loss = sum(value/count for value,count in terms.values())
            assert torch.isfinite(loss)
            loss.backward()
            assert model.heatmap_head.weight.grad is not None and model.heatmap_head.weight.grad.norm()>0
            optimizer.step()
            result.update(updates=1,update_seconds=perf_counter()-update_started,loss=float(loss.detach()))
        save_state(args.root/('component.pt' if args.worker=='first' else 'restored.pt'),
            dict(model=model.state_dict(),optimizer=optimizer.state_dict(),rng=torch.get_rng_state()))
        result.update(state='passed',seconds=perf_counter()-began,peak_rss_bytes=psutil.Process().memory_info().peak_wset,
            cuda_initialized=torch.cuda.is_initialized())
        dump(args.root/(args.worker+'.progress.json'),result)


def main():
    parser = argparse.ArgumentParser()
    for name in ('root','report','data','manifest','tool-root'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--worker',choices=('first','resume'))
    parser.add_argument('--compressed',action='store_true')
    parser.add_argument('--resume-check-only',action='store_true')
    parser.add_argument('--deadline-epoch',type=float)
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return
    root = args.root.resolve()
    expected_root = 'q3-a-cpu-prepared-20261130' if args.compressed else 'q3-a-imagechd-20261130'
    if root.name!=expected_root or root.parent.name!='chd-segmentation-assistant2' or root.exists():
        raise ValueError('验收目录与已批准范围不符或已经存在')
    if args.report.exists():
        raise FileExistsError(args.report)
    root.mkdir(parents=True)
    (root/'.gitignore').write_text('*\n',encoding='utf-8')
    environment = dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
        CHD_RUNTIME_DIR=str(root/'runtime'))
    environment.pop('CHD_CODE_SNAPSHOT',None)
    for name in ('TEMP','TMP','MPLCONFIGDIR'):
        directory = root/name
        directory.mkdir()
        environment[name] = str(directory)
    from run_q3_case_entry import run_entry
    from check_windows_inventory import inventory
    began,deadline = perf_counter(),args.deadline_epoch if args.deadline_epoch is not None else time()+900
    result = dict(date='2026-11-30',model='GPT-6',identity='代码助手2',state='failed',steps=[])
    try:
        for phase in ('first','resume'):
            command = [sys.executable,'-B',str(Path(__file__).resolve()),*sys.argv[1:],'--worker',phase]
            result['steps'].append(run_entry(command,PROJECT,environment,root,phase,deadline-time(),6*2**30,800,2**30,args.tool_root))
        result['state'] = 'passed'
    finally:
        result['seconds'] = perf_counter()-began
        result['error'] = repr(sys.exception()) if sys.exception() else None
        jobs = [json.loads(p.read_text(encoding='utf-8')) for p in root.glob('*.job.json')]
        assert jobs and all(j['all_workers_exited'] for j in jobs)
        result['progress'] = [json.loads(p.read_text(encoding='utf-8')) for p in root.glob('*.progress.json')]
        result['logs'] = {p.name:p.read_text(encoding='utf-8',errors='replace') for p in root.glob('*.log')}
        files = inventory(root)
        result['cleanup'] = dict(root=str(root),files=len(files),bytes=sum(r['bytes'] for r in files))
        assert result['cleanup']['files']<=800 and result['cleanup']['bytes']<=2**30
        dump(args.report,result)
        shutil.rmtree(root)
        result['cleanup']['root_absent'] = not root.exists()
        dump(args.report,result)
        print(json.dumps(dict(state=result['state'],seconds=result['seconds'],report=str(args.report)),ensure_ascii=False))


if __name__=='__main__':
    main()
