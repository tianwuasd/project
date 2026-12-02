# 2026-12-02，模型未提供，先心代码助手1-2：两例真实区域独立预测与原空间Dice比较，零更新。
import argparse
from copy import deepcopy
from dataclasses import asdict
import gc
import os
from pathlib import Path
import sys
import threading
from time import perf_counter


def same_labels(left,right):
    import numpy as np
    assert left.shape==right.shape
    for begin in range(0,left.shape[0],8):
        np.testing.assert_array_equal(left[begin:begin+8],right[begin:begin+8])


def run(args):
    args.root.mkdir(parents=True,exist_ok=True)
    temporary = args.root/'temporary'
    temporary.mkdir(exist_ok=True)
    os.environ.update(CHD_Q_MEMORY_TEST_ROOT=str(args.root),CHD_RUNTIME_DIR=str(args.root/'runtime'),
        TEMP=str(temporary),TMP=str(temporary),TMPDIR=str(temporary),PYTHONDONTWRITEBYTECODE='1',
        MPLCONFIGDIR=str(temporary/'matplotlib'))
    sys.dont_write_bytecode = True
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
    import nibabel as nib
    import numpy as np
    import psutil
    import torch
    from chd_segmentation.artifacts.store import read_json,write_json,file_digest
    from chd_segmentation.acceleration import ResourceSession,RuntimeRequest,ResourceDemand
    from chd_segmentation.acceleration.legacy import SessionGuard
    from chd_segmentation.config import DEFAULTS
    from chd_segmentation.data.dataset import CaseDataset
    from chd_segmentation.models.execution import execution_config
    from chd_segmentation.models.memory import case_estimates
    from chd_segmentation.models.prediction import _predict
    from chd_segmentation.models.workflow import save_state
    from chd_segmentation.models.q_route1.adapter import export_probabilities
    from chd_segmentation.models.q_route1.candidates import select_candidates
    from chd_segmentation.models.q_route1.prediction import predict_source,prediction_plan,PredictionWorkspace,export_blocks
    from chd_segmentation.models.q_route1.validation import frozen_local,local_probability
    from chd_segmentation.prediction.slabs import slab_probabilities
    from chd_segmentation.prediction.blocks import restore_blocks
    from chd_segmentation.prediction.geometry import restore_source
    from chd_segmentation.prediction.dice import supervised_dice
    from verify_q_local_memory_real import prepare,bundles

    started = perf_counter()
    names = ['ct_1126','ct_1161']
    global_roi = [[256,320],[224,288],[96,160]]
    args.case_names,args.roi_xyz,args.target_spacing_xyz = names,[[8,72]]*3,[1.,1.,1.]
    originals = [Path(args.data_root)/(name+'_'+suffix+'.nii.gz') for name in names for suffix in ('image','label')]
    original_state = {str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in originals}
    source_root = Path(args.data_root)
    manifest = read_json(args.manifest)
    full_rows = [deepcopy(r) for r in manifest['cases'] if r['case_id'] in names]
    cropped_root = args.root/'cropped-source'
    cropped_root.mkdir(exist_ok=True)
    crop = tuple(slice(a,b) for a,b in ((248,328),(216,296),(88,168)))
    rows = deepcopy(full_rows)
    for row in rows:
        for key in ('image','label'):
            source = nib.load(source_root/row[key])
            affine = source.affine.copy()
            affine[:3,3] += affine[:3,:3] @ np.asarray([s.start for s in crop])
            target = cropped_root/row[key]
            nib.save(nib.Nifti1Image(np.asarray(source.dataobj[crop]),affine,source.header.copy()),target)
            row['sha256'][key] = file_digest(target)
    manifest.update(cases=rows,data_root=str(cropped_root),binding_required=False)
    write_json(args.root/'cropped-manifest.json',manifest)
    args.manifest,args.data_root = str(args.root/'cropped-manifest.json'),str(cropped_root)
    weight_hash = file_digest(args.pretrained)
    prepared_path = args.root/'course/prepared.json'
    mark = perf_counter()
    prepared = read_json(prepared_path) if prepared_path.exists() else prepare(args.root,args)
    preprocessing_seconds = perf_counter()-mark
    formal_plan = read_json(args.formal_plan)
    budgets = []
    for row in full_rows:
        shape = np.asarray(nib.load(source_root/row['image']).shape,dtype=np.int64)
        order = formal_plan['transpose_forward']
        spacing = np.asarray(formal_plan['configurations']['3d_fullres']['spacing'])
        target = np.ceil(shape[::-1][order]*np.asarray(row['spacing_xyz'])[::-1][order]/spacing).astype(np.int64)
        plan = prediction_plan(target,[128]*3,shape,100_000_000_000)
        assert plan['minimum_bytes']+2*1024**3 < 100_000_000_000
        budgets.append(dict(case_id=row['case_id'],native_shape_xyz=shape.tolist(),working_shape=target.tolist(),
            legacy_prediction_bytes=int(np.prod(target))*(11*32+288)+int(np.prod(shape))*8*8+int(np.prod(shape))*2,
            **plan))
    write_json(args.report/'budget.json',dict(date='2026-12-02',model='模型未提供',identity='先心代码助手1-2',
        cases=budgets,plan_sha256=file_digest(args.formal_plan),
        scope='只读两例真实头信息与本地正式计划；按完整视野网格核算，服务器实际裁剪网格待核对'))
    torch.set_num_threads(1)
    bundle,config = bundles(args.root/'model',prepared,args.pretrained,names,patch=32)
    bundle.model.eval()
    config['work_root'] = str(args.root)
    bundle.config['work_root'] = str(args.root)
    data = CaseDataset(prepared,dict(cache_bytes=0))
    resources = dict(DEFAULTS['resources'],device='cpu',workers=0,cpu_processes=1,cpu_threads=1,
        cache_bytes=0,memory_limit_bytes=4*1024**3,ram_fraction=1.,technical_cpu=True,reserve_ram_bytes=128*1024**2,
        max_wait=60.,wait_seconds=60.)
    job = RuntimeRequest(str(args.root),'prediction-block-check',args.root/'resources',args.root/'log',
        resources,ResourceDemand(fixed_bytes=4*1024**3-2*1024**2,workspace_bytes=2*1024**2,reader_slots=1,cpu_slots=1))
    peak = [0]
    ended = threading.Event()
    def sample():
        while not ended.wait(.25):
            peak[0] = max(peak[0],psutil.Process().memory_info().rss)
    monitor = threading.Thread(target=sample,daemon=True)
    monitor.start()
    rows = []
    with ResourceSession(job) as session,SessionGuard(session.handle) as guard:
        guard.config = dict(execution_config(bundle.config),resources=resources,
            work_root=str(args.root),resource_handle=session.handle)
        bundle.training_guard = guard
        for name in names:
            entry = data.get(name)
            mark = perf_counter()
            # 原实现保留作数值参照，使用相同网络、窗口、候选和求解器。
            with torch.inference_mode():
                old_probability,old_diagnostics = bundle.predict(dict(entry,label=None))
            reference = restore_source(old_probability,entry)
            reference_seconds = perf_counter()-mark
            comparisons = []
            for storage in ('memory','disk'):
                bundle.config['execution']['validation_storage'] = storage
                mark = perf_counter()
                with predict_source(bundle,dict(entry,label=None)) as (native,diagnostics):
                    same_labels(native,reference)
                    assert [r['start'] for r in diagnostics['rois']]==[r['start'] for r in old_diagnostics['rois']]
                    comparisons.append(dict(storage=storage,seconds=perf_counter()-mark,
                        block_bytes=diagnostics['block_bytes'],labels_equal=True))
                del native
                gc.collect()
            # 强制单窗口深度的环形累积及小块恢复，覆盖跨块边界。
            plan = prediction_plan(entry['image'].shape[1:],bundle.spec['patch'],entry['source_shape_xyz'],1024**3,'disk')
            plan['block_bytes'] = 256*1024
            padded = [max(n,p) for n,p in zip(entry['image'].shape[1:],bundle.spec['patch'])]
            plan['slab_bytes'] = bundle.spec['patch'][0]*padded[1]*padded[2]*48
            with PredictionWorkspace(bundle.config,dict(case_id=name,comparison='small'),plan,None) as workspace:
                mark = perf_counter()
                with torch.inference_mode():
                    probability = slab_probabilities(entry['image'],bundle.base,bundle.spec['patch'],11,
                        dict(overlap=.5,blend='gaussian',window_batch=1),bundle.device,workspace,None,plan['slab_bytes'])
                    np.testing.assert_allclose(export_blocks(probability,prepared['dataset'],workspace),
                        export_probabilities(bundle.base_probability(entry)[0].numpy(),prepared['dataset']),rtol=3e-5,atol=3e-6)
                    features,candidates = frozen_local(bundle,entry,workspace)
                    with torch.no_grad():
                        original_locator = bundle.locate(entry)
                    np.testing.assert_allclose(features,original_locator['features'][0].numpy(),rtol=3e-4,atol=4e-5)
                    expected_candidates = select_candidates(original_locator['heatmap'][0].numpy(),entry['image'].shape[1:])
                    assert [(c.start,c.source,c.task) for c in candidates]==[(c.start,c.source,c.task) for c in expected_candidates]
                    workspace.drop(features)
                    diagnostics = []
                    probability = local_probability(bundle,entry,probability,workspace,diagnostics=diagnostics)
                    exported = export_blocks(probability,prepared['dataset'],workspace)
                    np.testing.assert_allclose(exported,old_probability,rtol=5e-4,atol=5e-5)
                    native = restore_blocks(exported,entry,workspace)
                    same_labels(native,reference)
                boundary_seconds = perf_counter()-mark
            # 原图标签仅用于评价，预测函数接收label=None。
            source_row = next(r for r in prepared['manifest']['cases'] if r['case_id']==name)
            region = tuple(slice(a,b) for a,b in entry['roi_xyz'])
            truth = np.asarray(nib.load(source_row['label']).dataobj[region])
            dice = supervised_dice(reference[region],truth,8,entry['unknown_classes'])
            rows.append(dict(case_id=name,working_shape=list(entry['image'].shape[1:]),
                reference_seconds=reference_seconds,comparisons=comparisons,boundary_seconds=boundary_seconds,
                candidates_equal=True,labels_equal=True,classes=dice))
            data.clear()
            del entry,reference,old_probability,truth,original_locator
            gc.collect()
            write_json(args.report/'report.json',dict(state='running',cases=rows))

        # 完整预测入口保存模型、原子提交及第二次调用复用，不执行训练更新。
        checkpoint = args.root/'model/local.pt'
        bundle.config['execution']['validation_storage'] = 'disk'
        save_state(checkpoint,dict(model=bundle.model.state_dict(),config=bundle.config,prepared=prepared,
            scope=prepared['scope'],stage='local',spec=bundle.spec,identity='real-cpu-zero-update',
            parent_models=bundle.parent_models))
        checkpoint_hash = file_digest(checkpoint)
        applied = dict(bundle.config,execution=dict(DEFAULTS['resources'],**bundle.config['execution']),
            prediction_case_estimates={name:2*1024**2 for name in names})
        del bundle
        data.clear()
        gc.collect()
        output = args.root/'predictions'
        first = _predict(applied,str(prepared_path),str(checkpoint),str(output),names,memory=guard)
        second = _predict(applied,str(prepared_path),str(checkpoint),str(output),names,memory=guard)
        assert (first['new'],second['new'],second['reused'])==(2,0,2)
        assert checkpoint_hash==file_digest(checkpoint)
        group_peak = session.state['peak_task_rss']
    ended.set()
    monitor.join()
    assert original_state=={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in originals}
    assert weight_hash==file_digest(args.pretrained)
    report = dict(date='2026-12-02',model='模型未提供',identity='先心代码助手1-2',state='passed',
        cases=rows,raw_roi_xyz=global_roi,technical_roi_xyz=args.roi_xyz,source_crop_shape_xyz=[80]*3,
        optimizer_updates=0,seconds=perf_counter()-started,
        preprocessing_seconds=preprocessing_seconds,peak_rss_bytes=peak[0],peak_group_rss_bytes=group_peak,
        technical_network_patch=32,technical_local_size=32,
        rss_sampling_seconds=.25,peak_vram_bytes=None,checkpoint_unchanged=True,original_inputs_unchanged=True,
        prediction_new=first['new'],prediction_reused=second['reused'],
        scope='CPU两例真实区域和技术网络，未运行服务器最终训练检查点或完整CT预测')
    write_json(args.report/'report.json',report)
    print(report['state'],flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--data-root',required=True)
    parser.add_argument('--pretrained',required=True)
    parser.add_argument('--formal-plan',required=True)
    args = parser.parse_args()
    args.report.mkdir(parents=True,exist_ok=True)
    run(args)


if __name__=='__main__':
    main()
