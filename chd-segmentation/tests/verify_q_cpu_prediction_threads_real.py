# 2026-12-02，模型未提供，先心代码助手1-2：两例真实区域CPU预测线程、数值及复用检查，零训练更新。
import argparse
from copy import deepcopy
import gc
import json
import os
from pathlib import Path
import sys
import threading
from time import perf_counter


def run(args):
    root = args.root.resolve()
    root.mkdir(parents=True,exist_ok=True)
    temporary = root/'temporary'
    temporary.mkdir(exist_ok=True)
    os.environ.update(CHD_Q_MEMORY_TEST_ROOT=str(root),CHD_RUNTIME_DIR=str(root/'runtime'),
        TEMP=str(temporary),TMP=str(temporary),TMPDIR=str(temporary),PYTHONDONTWRITEBYTECODE='1',
        MPLCONFIGDIR=str(temporary/'matplotlib'))
    sys.dont_write_bytecode = True
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
    import nibabel as nib
    import numpy as np
    import psutil
    import torch
    from chd_segmentation.artifacts.store import read_json,write_json,file_digest
    from chd_segmentation.data.dataset import CaseDataset
    from chd_segmentation.models.execution import execution_config
    from chd_segmentation.models.prediction import predict
    from chd_segmentation.models.workflow import save_state
    from chd_segmentation.models.q_route1.prediction import prediction_planner
    from chd_segmentation.acceleration.host import host_capacity
    from chd_segmentation.acceleration.memory import identity,process_memory
    from chd_segmentation.training.budget import cpu_plan
    from chd_segmentation.training.session import supply_planner
    from verify_q_local_memory_real import prepare,bundles
    from verify_q_prediction_blocks_real import same_labels

    started = perf_counter()
    names = ['ct_1126','ct_1161']
    originals = [Path(args.data_root)/(name+'_'+suffix+'.nii.gz') for name in names for suffix in ('image','label')]
    original_state = {str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in originals}
    pretrained_hash = file_digest(args.pretrained)
    manifest = read_json(args.manifest)
    rows = [deepcopy(row) for row in manifest['cases'] if row['case_id'] in names]
    cropped = root/'cropped-source'
    cropped.mkdir(exist_ok=True)
    region = tuple(slice(a,b) for a,b in ((248,328),(216,296),(88,168)))
    for row in rows:
        for key in ('image','label'):
            source = nib.load(Path(args.data_root)/row[key])
            affine = source.affine.copy()
            affine[:3,3] += affine[:3,:3] @ np.asarray([r.start for r in region])
            path = cropped/row[key]
            nib.save(nib.Nifti1Image(np.asarray(source.dataobj[region]),affine,source.header.copy()),path)
            row['sha256'][key] = file_digest(path)
    manifest.update(cases=rows,data_root=str(cropped),binding_required=False)
    write_json(root/'cropped-manifest.json',manifest)
    args.manifest,args.data_root = str(root/'cropped-manifest.json'),str(cropped)
    args.case_names,args.roi_xyz,args.target_spacing_xyz = names,[[8,72]]*3,[1.,1.,1.]
    args.technical_cpu = True
    mark = perf_counter()
    prepared = prepare(root,args)
    prepare_seconds = perf_counter()-mark
    torch.set_num_threads(1)
    bundle,config = bundles(root/'model',prepared,args.pretrained,names,patch=32)
    bundle.model.eval()
    config['work_root'] = str(root/'execution')
    config['execution'].update(memory_limit_bytes=8*1024**3,reserve_ram_bytes=256*1024**2,
        cache_bytes=0,ram_fraction=1.,wait_seconds=60.,validation_storage='memory')
    bundle.config.update(config)
    dataset = CaseDataset(prepared,dict(cache_bytes=0))
    probabilities = []
    for name in names:
        entry = dataset.get(name)
        torch.set_num_threads(1)
        cpu_before = sum(psutil.Process().cpu_times()[:2])
        mark = perf_counter()
        with torch.inference_mode():
            single = bundle.base_probability(entry).cpu().numpy()
        single_seconds = perf_counter()-mark
        single_cpu_percent = 100*(sum(psutil.Process().cpu_times()[:2])-cpu_before)/single_seconds
        torch.set_num_threads(4)
        cpu_before = sum(psutil.Process().cpu_times()[:2])
        mark = perf_counter()
        with torch.inference_mode():
            multi = bundle.base_probability(entry).cpu().numpy()
        multi_seconds = perf_counter()-mark
        multi_cpu_percent = 100*(sum(psutil.Process().cpu_times()[:2])-cpu_before)/multi_seconds
        np.testing.assert_allclose(multi,single,rtol=5e-4,atol=5e-5)
        probabilities.append(dict(case_id=name,single_seconds=single_seconds,multi_seconds=multi_seconds,
            single_cpu_percent=single_cpu_percent,multi_cpu_percent=multi_cpu_percent,
            max_absolute_error=float(np.max(np.abs(single-multi))),working_shape=list(entry['image'].shape[1:])))
        del entry,single,multi
        dataset.clear()
        gc.collect()
    checkpoint = root/'model/local.pt'
    save_state(checkpoint,dict(model=bundle.model.state_dict(),config=bundle.config,prepared=prepared,
        scope=prepared['scope'],stage='local',spec=bundle.spec,identity='real-cpu-zero-update',
        parent_models=bundle.parent_models))
    checkpoint_hash = file_digest(checkpoint)
    del bundle,dataset
    gc.collect()
    torch.set_num_threads(1)

    # 使用真实CPU供数规划，对多个当前可用额度核对登记，未初始化额外模型。
    common = execution_config(config)
    common['model_stage'] = 'prediction'
    facts = host_capacity()
    supply = cpu_plan(common,prepared,1,stage='prediction',bounds=dict(
        facts=facts,memory_budget_bytes=8*1024**3,cpu_budget_slots=4))
    assert supply['admitted'],supply['reason']
    cpu_planner = prediction_planner(supply_planner(common,prepared,'prediction',supply['case_estimates']),
        cpu=True,max_threads=4)
    planned = []
    for slots in (1,2,4):
        value = cpu_planner(world=1,shares=[1],facts=facts,memory_budget_bytes=8*1024**3,cpu_budget_slots=slots)
        assert value['admitted'] and value['demand'].cpu_slots==slots
        assert value['supply']['prediction_threads']==[slots]
        planned.append(dict(available_slots=slots,granted_slots=value['demand'].cpu_slots))

    stop = threading.Event()
    samples = dict(peak_group_rss_bytes=0)
    def sample():
        while not stop.wait(.2):
            processes = [psutil.Process(),*psutil.Process().children(recursive=True)]
            rss = sum(process_memory(identity(process)).get('rss_bytes') or 0 for process in processes)
            samples['peak_group_rss_bytes'] = max(samples['peak_group_rss_bytes'],rss)
    monitor = threading.Thread(target=sample,daemon=True)
    monitor.start()
    runs = []
    for threads in (1,4):
        applied = deepcopy(config)
        applied['execution']['cpu_threads'] = threads
        mark = perf_counter()
        result = predict(applied,str(root/'course/prepared.json'),str(checkpoint),str(root/f'output-{threads}'),names)
        assert result['new']==2 and result['reused']==0
        # 原启动入口的资源登记与工作进程日志共同证明线程实际传入模型预测。
        rank_logs = list((root/'execution/runs/ImageCHD-Q/predictions').glob('*/prediction/rank0.log'))
        newest = max(rank_logs,key=lambda p:p.stat().st_mtime_ns)
        records = [json.loads(line) for line in newest.read_text(encoding='utf-8').splitlines() if line.startswith('{')]
        runtime = next(row for row in records if row.get('event')=='model_runtime_applied')
        plans = [row for row in records if row.get('event')=='q_prediction_plan']
        resource = read_json(newest.parent/'resources.json')
        assert runtime['threads']==threads and runtime['cpu_slots']==threads
        assert len(plans)==2 and all(row['cpu_threads']==threads for row in plans)
        assert resource['threads_per_rank']==threads and resource['torch_threads_by_rank']==[threads]
        assert resource['applied']['resource_demand']['cpu_slots']==threads
        runs.append(dict(threads=threads,seconds=perf_counter()-mark,new=result['new'],
            runtime=runtime,cases=result['cases']))
    reused = predict(applied,str(root/'course/prepared.json'),str(checkpoint),str(root/'output-4'),names)
    assert reused['new']==0 and reused['reused']==2
    stop.set()
    monitor.join()
    for name in names:
        first = nib.load(root/'output-1'/(name+'.nii.gz'))
        second = nib.load(root/'output-4'/(name+'.nii.gz'))
        np.testing.assert_array_equal(first.affine,second.affine)
        same_labels(np.asarray(first.dataobj),np.asarray(second.dataobj))
        left = next(row for row in runs[0]['cases'] if row['case_id']==name)['diagnostics']['rois']
        right = next(row for row in runs[1]['cases'] if row['case_id']==name)['diagnostics']['rois']
        assert [row['start'] for row in left]==[row['start'] for row in right]
    assert checkpoint_hash==file_digest(checkpoint) and pretrained_hash==file_digest(args.pretrained)
    assert original_state=={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in originals}
    files = [path for path in root.rglob('*') if path.is_file()]
    assert len(files)<=650 and sum(path.stat().st_size for path in files)<=4*1024**3
    report = dict(date='2026-12-02',model='模型未提供',identity='先心代码助手1-2',state='passed',
        cases=names,optimizer_updates=0,seconds=perf_counter()-started,prepare_seconds=prepare_seconds,
        probability_comparisons=probabilities,planned=planned,runs=runs,reused=reused['reused'],
        checkpoint_unchanged=True,original_inputs_unchanged=True,pretrained_unchanged=True,
        restored_labels_equal=True,candidates_equal=True,samples=samples,
        temporary_files=len(files),temporary_bytes=sum(path.stat().st_size for path in files),
        source_crop_shape_xyz=[80]*3,technical_roi_xyz=args.roi_xyz,technical_patch=32,technical_local_size=32,
        scope='两例真实小区域、CPU技术网络；未运行完整CT、CUDA或服务器最终训练模型')
    write_json(args.report/'report.json',report)
    print('passed',flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--data-root',required=True)
    parser.add_argument('--pretrained',required=True)
    args = parser.parse_args()
    args.report.mkdir(parents=True,exist_ok=True)
    run(args)


if __name__=='__main__':
    main()
