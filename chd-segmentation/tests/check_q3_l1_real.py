# 2026-11-29｜GPT-6｜代码助手2｜两例L1真实区域训练、进程恢复与局部接口验收。
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter,time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'src'))


def dump(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def geometry_worker(args):
    import nibabel as nib
    import numpy as np
    import psutil
    import torch
    from scipy.ndimage import map_coordinates
    from torch.nn import functional as F
    from chd_segmentation.config import DEFAULTS
    from chd_segmentation.acceleration import ResourceSession,ResourceDemand,RuntimeRequest
    from chd_segmentation.acceleration.legacy import SessionGuard
    from chd_segmentation.models.workflow import options
    from chd_segmentation.models.q_route1.adapter import allowed
    from chd_segmentation.models.q_route1.fusion import core_weight
    from chd_segmentation.models.q_route1.geometry import sample_context
    from chd_segmentation.models.q3.space import patient_affine,to_mm
    from chd_segmentation.models.q3.l1.targets import build_targets,decode_point
    from chd_segmentation.models.q3.l1.candidates import LandmarkCandidate
    from chd_segmentation.models.q3.l1.geometry import transform,local_labels,fusion_region
    from chd_segmentation.models.q3.l1.evaluation import covered,run
    root = args.work_root
    torch.set_num_threads(2)
    source = json.loads(args.source_report.read_text(encoding='utf-8'))
    rows = [next(r for r in source['inputs'] if r['q_group']==g) for g in ('A','C')]
    result = dict(state='running',date='2026-11-29',model='GPT-6',identity='代码助手2',updates=0,models_loaded=0,cases=[])
    started = perf_counter()
    cfg = options(PROJECT/'configs/models/q3_a_l1.yaml')
    legacy = options(PROJECT/'configs/models/q3_a.yaml')
    assert 'localizer' not in legacy and cfg['q3']['candidate_policy']=='landmark_l1'
    resources = dict(DEFAULTS['resources'],device='cpu',max_wait=30,poll_seconds=.5)
    request = RuntimeRequest('l1-geometry','geometry',root/'resources',root/'resource-log',resources,
        ResourceDemand(fixed_bytes=psutil.Process().memory_info().rss+128*2**20,cpu_slots=2))
    references = {}
    with ResourceSession(request) as session,SessionGuard(session.handle) as guard:
        for row in rows:
            began = perf_counter()
            with guard.admit(128**3*220,label='l1_real_geometry') as ready:
                assert ready is not None
                roi = (slice(176,304),slice(204,332),slice(16,144))
                image = np.ascontiguousarray(np.asarray(nib.load(row['image']).dataobj[roi],dtype=np.float32).transpose(2,1,0)[None])
                label = np.ascontiguousarray(np.asarray(nib.load(row['label']).dataobj[roi],dtype=np.int16).transpose(2,1,0))
                label[np.isin(label,row.get('ignore_label_ids',[]))] = -1
                entry = dict(case_id=row['case_id'],image=image,label=label,spacing_xyz=row['spacing_xyz'],
                    roi_xyz=[[s.start,s.stop] for s in roi],source_plan=dict(transpose_forward=[0,1,2]),
                    properties=dict(shape_after_cropping_and_before_resampling=[128]*3,bbox_used_for_cropping=[[0,128]]*3))
                target = build_targets(allowed(label,row['unknown_classes'],'chd1282'),label>=0,
                    list(reversed(row['spacing_xyz'])),cfg['localizer'])
                task,*g = torch.nonzero(target['offset_mask'][0])[0].tolist()
                point = decode_point(g,target['offset'][(0,task,slice(None),*g)].numpy())
                start = tuple(np.floor(point-79.5+.5).astype(int))
                selected = LandmarkCandidate(start,'explicit_real_proxy_geometry',task,None,tuple(point),160,False)
                affine = patient_affine(entry,start,row)@transform(160)
                local = (point-np.asarray(start)-.125)/1.25
                np.testing.assert_allclose(to_mm(local,affine),to_mm(point,patient_affine(entry,(0,0,0),row)),atol=1e-9)
                axes = [np.clip(s+np.floor((np.arange(128)+.5)*1.25).astype(int),0,127) for s in start]
                np.testing.assert_array_equal(local_labels(entry,selected),label[np.ix_(*axes)])
                cut = np.ix_(*(np.clip(np.arange(s,s+160),0,127) for s in start))
                raw = torch.from_numpy(np.array(image[0][cut],copy=True))[None,None]
                resized = F.interpolate(raw,size=(128,)*3,mode='trilinear',align_corners=False)
                probe = np.asarray([[0,0,0],[17,31,43],[63,63,63],[111,111,111],[127,127,127]])
                expected = map_coordinates(image[0],(np.asarray(start)+(probe+.5)*1.25-.5).T,order=1,mode='nearest',prefilter=False)
                np.testing.assert_allclose(resized[(0,0,*probe.T)].numpy(),expected,atol=2e-3,rtol=1e-5)
                features = F.avg_pool3d(torch.from_numpy(image)[None],2,2)[:,:,::8,::8,::8]
                context = sample_context(features,point,feature_origin=.5,sample_step=20)
                samples = np.asarray(np.meshgrid(*(p+20*(np.arange(16)-7.5) for p in point),indexing='ij'))
                expected = map_coordinates(features[0,0].numpy(),(samples-.5)/16,order=1,mode='grid-constant',cval=0,prefilter=False)
                np.testing.assert_allclose(context[0,0].numpy(),expected,atol=2e-3,rtol=1e-5)
                core = resized[:,:,16:112,16:112,16:112]
                original_weight = core_weight(96)
                mapped,origin,weight = fusion_region(core,original_weight,start,selected)
                numerator = F.interpolate(core*original_weight,size=(120,)*3,mode='trilinear',align_corners=False)
                torch.testing.assert_close(mapped*weight,numerator,atol=1e-4,rtol=1e-5)
                assert origin==tuple(s+20 for s in start) and mapped.shape==(1,1,120,120,120)
                assert covered([to_mm(point,patient_affine(entry,(0,0,0),row))],[dict(affine=affine.tolist())])
                from chd_segmentation.models.q3.l1.config import NAMES
                references[row['case_id']] = {NAMES[k]:dict(state='present' if centers else 'unknown' if target['states'][k]=='unknown' else 'known_absent',
                    kind='weak_proxy',source='actual_mask_interface_proxy',points_mm=to_mm(np.asarray(centers).reshape(-1,3),patient_affine(entry,(0,0,0),row)).tolist())
                    for k,centers in enumerate(target['points'])}
                result['cases'].append(dict(case_id=row['case_id'],shape=[128]*3,seconds=perf_counter()-began,
                    affine_roundtrip=True,nearest_labels=True,trilinear_ct=True,context_against_scipy=True,
                    weighted_fusion_numerator=True,source_core=120,
                    interpretation='人工指定真实代理点的几何输入；未宣称模型预测低置信或局部网络前向通过'))
                dump(root/'geometry.progress.json',result)
        dump(root/'references.json',dict(schema='q3-a-l1-landmarks-v1',space='RAS_mm',cases=references))
        evaluation = run(root/'references.json',root,root/'evaluation')
        assert evaluation['case_denominator']==2 and len(evaluation['missing_prediction_cases'])==2
        assert all(s['detected']==0 for s in evaluation['summaries'].values())
        result.update(state='passed',seconds=perf_counter()-started,peak_rss_bytes=psutil.Process().memory_info().peak_wset,
                      missing_prediction_denominators=True,cuda_initialized=torch.cuda.is_initialized())
        dump(root/'geometry.progress.json',result)


def worker(args):
    import random
    import gc
    import nibabel as nib
    import numpy as np
    import psutil
    import torch
    from torch.nn import functional as F
    from chd_segmentation.config import DEFAULTS
    from chd_segmentation.acceleration import ResourceSession,ResourceDemand,RuntimeRequest
    from chd_segmentation.acceleration.legacy import SessionGuard
    from chd_segmentation.models.workflow import options,adapter,save_state,load_state
    from chd_segmentation.models.q3.training_replay import sample_counts,counts
    from chd_segmentation.models.q3.space import LABELS,patient_affine,to_mm
    from chd_segmentation.models.q3.l1.config import NAMES
    from chd_segmentation.models.q3.l1.geometry import local_inputs,local_labels,fusion_region,transform
    from chd_segmentation.models.q3.l1.targets import encode_point,decode_point,build_targets
    from chd_segmentation.models.q_route1.adapter import allowed
    from chd_segmentation.models.q3.l1.candidates import candidate,select
    from chd_segmentation.models.q3.l1.evaluation import evaluate
    from chd_segmentation.artifacts.store import digest,read_json
    from chd_segmentation.training.checkpoint import tensors_equal
    root = args.work_root
    torch.set_num_threads(2)
    rows = [next(r for r in read_json(args.source_report)['inputs'] if r['q_group']==g) for g in ('A','C')]
    side = 64 if args.components_only else 128
    region = (slice(176,304),slice(204,332),slice(16,144))
    entries = []
    for row in rows:
        image = np.ascontiguousarray(np.asarray(nib.load(row['image']).dataobj[region],dtype=np.float32).transpose(2,1,0)[None])
        label = np.ascontiguousarray(np.asarray(nib.load(row['label']).dataobj[region],dtype=np.int16).transpose(2,1,0))
        label[np.isin(label,row.get('ignore_label_ids',[]))] = -1
        assert image.shape==(1,128,128,128) and label.shape==(128,)*3 and np.isfinite(image).all()
        entries.append(dict(case_id=row['case_id'],image=image,label=label,unknown_classes=row['unknown_classes'],
            processed_spacing=list(reversed(row['spacing_xyz'])),spacing_xyz=row['spacing_xyz'],
            source_shape_xyz=list(nib.load(row['image']).shape),roi_xyz=[[s.start,s.stop] for s in region],
            source_plan=dict(transpose_forward=[0,1,2]),properties=dict(shape_after_cropping_and_before_resampling=[side]*3,
                bbox_used_for_cropping=[[0,side]]*3)))
    cfg = options(PROJECT/'configs/models/q3_a_l1.yaml',dict(device='cpu',run_dir=str(root/'run'),work_root=str(root),
        technical=True,updates=2,patch=64,accumulation=1,execution=dict(gpu_count=1,workers=0),
        training_cache=dict(localizer_bytes=128*2**20,local_bytes=256*2**20),cpu_preparation=dict(max_threads=2)))
    plan = dict(configurations={'3d_fullres':dict(spacing=entries[0]['processed_spacing'])})
    prepared = dict(dataset='chd1282',identity=digest([r['sha256'] for r in rows]),scope='technical',technical=dict(roi_xyz=entries[0]['roi_xyz']),
        storage=dict(root=str(root),component=True),plan=plan,manifest=dict(cases=rows),
        dataset_json=dict(labels={n:i for i,n in enumerate(LABELS)}))
    cfg['technical_roles'] = {s:dict(train=[rows[0]['case_id']],validation=[rows[1]['case_id']],test=[]) for s in ('base','localizer','local')}
    resources = dict(DEFAULTS['resources'],device='cpu',max_wait=30,poll_seconds=.5,memory_limit_bytes=100_000_000_000,
                     ram_fraction=.8,reserve_ram_bytes=4*2**30)
    result = dict(state='running',date='2026-11-29',model='GPT-6',identity='代码助手2',stage=args.worker,updates=0,stages=[])
    report = root/(args.worker+'.progress.json')
    began = perf_counter()
    torch.distributed.init_process_group('gloo',init_method=(root/(args.worker+'.dist')).as_uri(),rank=0,world_size=1)
    request = RuntimeRequest('q3-l1-real',args.worker,root/'resources',root/'resource-log',resources,
        ResourceDemand(fixed_bytes=psutil.Process().memory_info().rss+(128*2**20 if args.components_only else 2*2**30),cpu_slots=2))
    with ResourceSession(request) as session,SessionGuard(session.handle) as guard:
        guard.config = dict(resources=resources,work_root=str(root),scope='technical',run_dir=str(root/'run'),
                            logging=dict(heartbeat_seconds=15),resource_handle=session.handle)
        if args.components_only:
            for entry in entries:
                with guard.admit(128**3*220,label='l1_find_real_supervised_region') as ticket:
                    assert ticket is not None
                    full = build_targets(allowed(entry['label'],entry['unknown_classes'],'chd1282'),entry['label']>=0,
                                         entry['processed_spacing'],cfg['localizer'])
                    positive = torch.nonzero(full['offset_mask'][0])
                    if not len(positive):
                        raise ValueError('已批准真实区域没有可靠地标阳性，无法验收偏移梯度')
                    task,*g = positive[0].tolist()
                    point = decode_point(g,full['offset'][(0,task,slice(None),*g)].numpy())
                    low = np.clip(np.floor(point-31.5+.5).astype(int),0,64)
                    section = tuple(slice(int(s),int(s)+64) for s in low)
                    entry['image'] = np.array(entry['image'][(slice(None),*section)],copy=True)
                    entry['label'] = np.array(entry['label'][section],copy=True)
                    entry['roi_xyz'] = [[s.start+int(shift),s.start+int(shift)+64] for s,shift in zip(region,low[::-1])]
                    entry['properties']['shape_after_cropping_and_before_resampling'] = [64]*3
                    entry['properties']['bbox_used_for_cropping'] = [[0,64]]*3
                    result['stages'].append(dict(name='real_supervised_crop',case=entry['case_id'],roi_xyz=entry['roi_xyz'],
                        purpose='仅监督与接口组件验收；按真实代理点选取区域，不能作为盲法整图定位评价'))
                    dump(report,result)
                    del full
        if args.worker=='first':
            torch.manual_seed(20261129)
            np.random.seed(20261129)
            random.seed(20261129)
        bundle = adapter(cfg,prepared,'localizer')
        bundle.guard = guard
        bundle.prepare_training(None,[rows[0]['case_id']])
        optimizer = bundle.optimizer()
        rng = np.random.default_rng(20261129)
        previous = None
        if args.worker=='resume':
            previous = load_state(root/'locator.pt')
            bundle.model.load_state_dict(previous['model'],strict=True)
            optimizer.load_state_dict(previous['optimizer'])
            bundle.restore_extra(previous['extra'])
            rng.bit_generator.state = previous['numpy_generator']
            torch.set_rng_state(previous['torch'])
            np.random.set_state(previous['numpy'])
            random.setstate(previous['python'])
            assert tensors_equal(optimizer.state_dict(),previous['optimizer'])
            assert tensors_equal(bundle.model.state_dict(),previous['model'])
            assert torch.equal(torch.get_rng_state(),previous['torch'])
            np.testing.assert_equal(rng.bit_generator.state,previous['numpy_generator'])
            np.testing.assert_equal(np.random.get_state(),previous['numpy'])
            assert random.getstate()==previous['python']
            result['restored_model_optimizer_rng_extra'] = True
        for entry in entries:
            started = perf_counter()
            with bundle.workspace(entry,'targets') as workspace,bundle.case_scope(entry,workspace,'localizer'):
                target = bundle.locator_targets(bundle.canonical_entry(entry))
                assert target['heat'].shape==(1,6,side//2,side//2,side//2)
                assert not target['mask'][:,5].any() and not target['offset_mask'][:,5].any()
                assert target['states'][5]=='unknown'
                for k,centers in enumerate(target['points']):
                    for p in centers:
                        g,d = encode_point(p)
                        np.testing.assert_allclose(decode_point(g,d),p,atol=1e-10)
                for k in range(6):
                    indices = torch.nonzero(target['offset_mask'][0,k]).numpy()
                    for g in indices:
                        p = decode_point(g,target['offset'][(0,k,slice(None),*g)].numpy())
                        assert min(np.linalg.norm(p-np.asarray(q)) for q in target['points'][k])<1e-5
                result['stages'].append(dict(name='targets',case=entry['case_id'],seconds=perf_counter()-started,
                    states=target['states'],heat_mask_count=target['mask'].sum((0,2,3,4)).tolist(),
                    offset_count=target['offset_mask'].sum((0,2,3,4)).tolist()))
                dump(report,result)
        started = perf_counter()
        measured = sample_counts(bundle,entries[0],rng)
        assert measured[2][1] and all(not key.endswith('_5') for key in measured[2][1])
        weights = bundle.weights(None)
        bundle.model.train()
        optimizer.zero_grad(set_to_none=True)

        def consume(patient,fields):
            assert counts(patient,fields)==measured[2]
            loss = sum(value*weights[key]/n for key,(value,n) in fields.items())
            assert torch.isfinite(loss)
            loss.backward()
            return float(loss.detach())

        loss = bundle.training_fields(entries[0],rng,consume)
        gradients = {key:float(p.grad.abs().sum()) for key,p in bundle.model.named_parameters() if p.grad is not None}
        result['gradient_probe'] = {p:sum(v for k,v in gradients.items() if k.startswith(p)) for p in ('heatmap_head','offset_head','context')}
        dump(report,result)
        assert all(np.isfinite(v) for v in gradients.values())
        for prefix in ('heatmap_head','offset_head','context'):
            assert sum(v for k,v in gradients.items() if k.startswith(prefix))>0
        optimizer.step()
        result['updates'] = 1
        result['stages'].append(dict(name='locator_update',loss=loss,seconds=perf_counter()-started,
            gradients={p:sum(v for k,v in gradients.items() if k.startswith(p)) for p in ('heatmap_head','offset_head','context')}))
        dump(report,result)
        optimizer.zero_grad(set_to_none=True)
        bundle.model.eval()
        with torch.no_grad():
            value = bundle.validate(type('RealRegions',(),{'get':lambda self,name:entries[[r['case_id'] for r in rows].index(name)]})(),
                                    [rows[1]['case_id']])
            located = bundle._locate(bundle.model,entries[1])
        assert value is not None and np.isfinite(value)
        if previous is not None:
            assert any(not torch.equal(previous['model'][k],v.cpu()) for k,v in bundle.model.state_dict().items())
        save_state(root/('locator.pt' if args.worker=='first' else 'locator-resumed.pt'),dict(model=bundle.model.state_dict(),
            optimizer=optimizer.state_dict(),extra=bundle.extra_state(),numpy_generator=rng.bit_generator.state,
            torch=torch.get_rng_state(),numpy=np.random.get_state(),python=random.getstate(),update=1 if previous is None else 2,
            config=cfg,validation=value))
        result['validation_loss'] = value
        candidates = select(located['heatmap'][0].numpy(),located['offset'][0].numpy(),(side,)*3,cfg['localizer'])
        assert candidates and all(c.task!=5 for c in candidates)
        result['candidate_count'] = len(candidates)
        result['low_confidence_tasks'] = sorted({t for c in candidates for t in c.uncertain_tasks})
        if args.worker=='resume' and args.components_only and any(c.crop_size==160 for c in candidates):
            from chd_segmentation.models.q_route1.geometry import sample_context
            entry = entries[1]
            chosen = next(c for c in candidates if c.crop_size==160)
            labels = local_labels(entry,chosen)
            axes = [np.clip(s+np.floor((np.arange(128)+.5)*1.25).astype(int),0,side-1) for s in chosen.start]
            np.testing.assert_array_equal(labels,entry['label'][np.ix_(*axes)])
            affine = patient_affine(entry,chosen.start,rows[1])@transform(160)
            actual_points = bundle.locator_targets(bundle.canonical_entry(entry))['points']
            for channel in actual_points:
                for point in channel:
                    local = (np.asarray(point)-np.asarray(chosen.start)-.125)/1.25
                    np.testing.assert_allclose(to_mm(local,affine),to_mm(np.asarray(point),patient_affine(entry,(0,0,0),rows[1])),atol=1e-9)
            context = sample_context(located['features'],chosen.center,feature_origin=.5,samples=16,sample_step=20)
            assert context.shape==(1,64,16,16,16) and torch.isfinite(context).all()
            ct = F.interpolate(torch.from_numpy(entry['image'])[None],size=(96,)*3,mode='trilinear',align_corners=False)
            values,origin,weight = fusion_region(ct,torch.ones((96,)*3),chosen.start,chosen)
            assert values.shape==(1,1,120,120,120) and torch.isfinite(values).all() and weight.min()==1
            assert origin==tuple(s+20 for s in chosen.start)
            result['geometry_components'] = dict(source_size=160,network_size=128,source_core=120,
                labels_nearest_exact=True,actual_point_affine_roundtrip=True,context_shape=list(context.shape),
                fusion_interpolation='真实CT单通道数值；未执行局部网络或11通道整图融合')
            result['local_forward'] = dict(state='not_run',reason='本机主存准入不足；按用户要求结束于真实局部组件')
        elif args.worker=='resume' and args.components_only:
            result['geometry_components'] = dict(state='not_generated_by_prediction',
                reason='本次真实输出没有低置信候选；扩大视野几何由显式真实代理点独立核查')
            result['local_forward'] = dict(state='not_run',reason='本机主存准入不足；按用户要求结束于真实局部组件')
        if args.worker=='resume' and not args.components_only:
            from chd_segmentation.models.stunet.adapter import StunetAdapter
            from dataclasses import asdict
            from chd_segmentation.models.q3.dense import DenseModel
            from chd_segmentation.models.q3.fusion import DeltaFusion
            from chd_segmentation.models.q3.l1.workspace import LandmarkWorkspace
            from chd_segmentation.models.q_route1.fusion import core_weight
            from chd_segmentation.prediction.blocks import window_probabilities
            entry = entries[1]
            pretrained = read_json(args.source_report)['configs']['a-upstream.json']['pretrained']
            spec = asdict(StunetAdapter.spec(dict(dataset='chd1282',training=dict(patch=[64]*3)),plan))
            spec['num_classes'] = 11
            base = StunetAdapter.build(spec)
            StunetAdapter.load_pretrained(base,pretrained)
            base.eval().requires_grad_(False)
            started = perf_counter()
            with LandmarkWorkspace(guard.config,dict(route='Q3-A',case_id=entry['case_id'],phase='l1_component'),64*2**20,guard) as workspace:
                with guard.admit(3*2**30,label='l1_actual_frozen_and_local') as ticket:
                    assert ticket is not None
                    with torch.inference_mode():
                        coarse = torch.from_numpy(window_probabilities(entry['image'],base,spec['patch'],11,
                            dict(overlap=.5,blend='gaussian',window_batch=1),torch.device('cpu'),workspace))[None]
                        candidates = select(located['heatmap'][0].numpy(),located['offset'][0].numpy(),(128,)*3,cfg['localizer'],coarse[0].numpy())
                        chosen = next((c for c in candidates if c.crop_size==160),None)
                        if chosen is None:
                            raise ValueError('真实预测未产生低置信160候选，当前短测缺少扩大视野覆盖')
                        inputs,edit,start,affine,context = local_inputs(entry,coarse,located['features'],chosen,rows[1])
                        assert inputs.shape==(1,16,128,128,128) and context.shape==(1,64,16,16,16)
                        np.testing.assert_allclose(affine,patient_affine(entry,start,rows[1])@transform(160),atol=1e-12)
                        label = local_labels(entry,chosen)
                        assert label.shape==(128,)*3
                        # 实际标签的逐轴nearest-exact索引与像素中心公式一致。
                        axes = [np.clip(s+np.floor((np.arange(128)+.5)*1.25).astype(int),0,127) for s in start]
                        np.testing.assert_array_equal(label,entry['label'][np.ix_(*axes)])
                        inputs[:,1:12] = inputs[:,[1+CLASSES.index(n) for n in LABELS]]
                        model = DenseModel(cfg['q3'],LABELS).eval()
                        out = model(inputs,context,edit,affine,'0',located['features'].mean((2,3,4)))
                        assert torch.isfinite(out['probability']).all()
                        assert torch.equal(out['probability'][~edit.expand_as(out['probability'])],inputs[:,1:12][~edit.expand_as(out['probability'])])
                        core = (slice(None),slice(None),*(slice(16,112) for _ in range(3)))
                        delta = (out['probability'][core]-inputs[:,1:12][core])[:,[LABELS.index(n) for n in CLASSES]]
                        change,origin,weight = fusion_region(delta,core_weight(96)*edit[core][0,0],start,chosen)
                        assert change.shape==(1,11,120,120,120)
                        fusion = DeltaFusion(coarse,list(range(11)),workspace)
                        fusion.add(change,origin,weight)
                        fused = fusion.finish()
                        assert torch.isfinite(fused).all()
                        evidence = dict(case_id=entry['case_id'],localizer=dict(mode='landmark_l1'),rois=[dict(affine=affine.tolist())],
                            original_candidates=[dict(task=c.task,center_mm=to_mm(np.asarray(c.center),patient_affine(entry,(0,0,0),rows[1])).tolist()) for c in candidates])
                        target = bundle.locator_targets(bundle.canonical_entry(entry))
                        refs = {NAMES[k]:dict(state='present' if centers else target['states'][k] if target['states'][k] in ('unknown','known_absent') else 'unknown',
                            source='deterministic_interface_proxy',kind='weak_proxy',points_mm=to_mm(np.asarray(centers).reshape(-1,3),patient_affine(entry,(0,0,0),rows[1])).tolist())
                            for k,centers in enumerate(target['points'])}
                        evaluation = evaluate(dict(schema='q3-a-l1-landmarks-v1',space='RAS_mm',cases={entry['case_id']:refs}),{entry['case_id']:evidence})
                        assert evaluation['case_denominator']==1 and evaluation['unknown_channels_excluded']>=1
                        result['local_forward'] = dict(seconds=perf_counter()-started,mode=cfg['q3']['local_mode'],input=list(inputs.shape),
                            source_size=chosen.crop_size,core_source_size=change.shape[-1],branches=len(out['branches']),edges=len(out['edges']),
                            frozen_base='official_backbone_with_untrained_chd_head',local_weights='initialization_only',evaluation=evaluation['summaries'])
            del base,model,out,coarse
            gc.collect()
        result.update(state='passed',seconds=perf_counter()-began,peak_rss_bytes=psutil.Process().memory_info().peak_wset,
                      cuda_initialized=torch.cuda.is_initialized())
        dump(report,result)
    torch.distributed.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    for name in ('source-report','work-root','report','tool-root'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--worker',choices=('first','resume','geometry'))
    parser.add_argument('--deadline-epoch',type=float)
    parser.add_argument('--components-only',action='store_true')
    parser.add_argument('--geometry-only',action='store_true')
    args = parser.parse_args()
    if args.worker:
        if args.worker=='geometry':
            geometry_worker(args)
            return
        from chd_segmentation.models.q_route1.events import CLASSES
        globals()['CLASSES'] = CLASSES
        worker(args)
        return
    root = args.work_root.resolve()
    if not root.is_absolute() or root.name!='q3-a-l1-20261129' or root.parent.name!='chd-segmentation-assistant2':
        raise ValueError('测试目录与批准范围不符')
    root.mkdir(parents=True,exist_ok=False)
    (root/'.gitignore').write_text('*\n',encoding='utf-8')
    environment = dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
                       CHD_RUNTIME_DIR=str(root/'runtime'))
    environment.pop('CHD_CODE_SNAPSHOT',None)
    for name in ('TEMP','TMP','MPLCONFIGDIR'):
        directory = root/name
        directory.mkdir()
        environment[name] = str(directory)
    from run_q3_case_entry import run_entry
    from check_windows_inventory import inventory
    began,deadline = perf_counter(),args.deadline_epoch if args.deadline_epoch is not None else time()+1800
    result = dict(state='failed',date='2026-11-29',model='GPT-6',identity='代码助手2',deadline_epoch=deadline,steps=[])
    locks = Path(os.environ['PROGRAMDATA'])/'chd-segmentation-locks'
    locks_existed = locks.exists()
    volume_lock = locks/f'q3-evaluation-{root.stat().st_dev}.lock'
    lock_files = set(locks.iterdir()) if locks.exists() else set()
    try:
        for tag in (('geometry',) if args.geometry_only else ('first','resume')):
            command = [sys.executable,'-B',str(Path(__file__).resolve()),*sys.argv[1:],'--worker',tag]
            result['steps'].append(run_entry(command,PROJECT,environment,root,tag,min(600,deadline-time()),8*2**30,800,2*2**30,args.tool_root))
        result['state']='passed'
    finally:
        result['seconds']=perf_counter()-began
        result['error']=repr(sys.exception()) if sys.exception() else None
        result['progress']={p.name:json.loads(p.read_text(encoding='utf-8')) for p in root.glob('*.progress.json')}
        jobs = [json.loads(p.read_text(encoding='utf-8')) for p in root.glob('*.job.json')]
        assert jobs and all(j['all_workers_exited'] for j in jobs)
        result['jobs'] = jobs
        result['logs']={p.name:p.read_text(encoding='utf-8',errors='replace') for p in root.glob('*.log')}
        files = inventory(root)
        amount = sum(r['bytes'] for r in files)
        assert len(files)<=800 and amount<=2*2**30
        result['cleanup']=dict(files=len(files),bytes=amount,root=str(root),state='pending')
        args.report.parent.mkdir(parents=True,exist_ok=True)
        if args.report.exists():
            raise FileExistsError(args.report)
        dump(args.report,result)
        shutil.rmtree(root)
        result['cleanup'].update(state='complete',root_absent=not root.exists())
        if locks.exists():
            for p in ({volume_lock}-lock_files if volume_lock.exists() else set()):
                if p.name.startswith('q3-evaluation-') and p.is_file() and not p.is_symlink() and p.stat().st_size<4096:
                    from filelock import FileLock
                    with FileLock(str(p),timeout=0):
                        pass
                    p.unlink()
            if not locks_existed and not any(locks.iterdir()):
                locks.rmdir()
        dump(args.report,result)
        print(json.dumps(dict(state=result['state'],seconds=result['seconds'],report=str(args.report)),ensure_ascii=False))


if __name__=='__main__':
    main()
