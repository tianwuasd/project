# 2026-12-01，模型未提供，先心代码助手1-2：真实区域冻结验证缓存及零更新生命周期检查。
import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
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


def checksum(value):
    return hashlib.sha256(value.tobytes()).hexdigest()


def parent_checksum(bundle):
    import torch
    value = hashlib.sha256()
    for stage,model in (('base',bundle.base),('localizer',bundle.locator)):
        value.update(stage.encode())
        for name,tensor in sorted(model.state_dict().items()):
            value.update(name.encode())
            value.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return value.hexdigest()


def child(args):
    import numpy as np
    from chd_segmentation.artifacts.store import read_json
    from chd_segmentation.preprocessing.arrays import CompressedArray
    rows = read_json(args.root/'child.json')
    for row in rows:
        for name in ('probability','features'):
            array = CompressedArray(Path(row['path'])/(name+'.b2nd'))
            assert checksum(np.asarray(array))==row[name]
    print(json.dumps(dict(state='passed',cases=len(rows))),flush=True)


def run(args):
    import numpy as np
    import torch
    from chd_segmentation.acceleration import ResourceSession,RuntimeRequest,ResourceDemand
    from chd_segmentation.acceleration.legacy import SessionGuard
    from chd_segmentation.artifacts.store import read_json,write_json,file_digest
    from chd_segmentation.config import DEFAULTS
    from chd_segmentation.data.dataset import CaseDataset
    from chd_segmentation.preprocessing.arrays import CompressedArray
    from chd_segmentation.models.workflow import save_state,load_state
    from chd_segmentation.models.q_route1.validation import frozen_local,local_probability,_validate_case,case_quota
    from chd_segmentation.models.q_route1.validation_loss import segmentation_statistics
    from chd_segmentation.models.q_route1.validation_cache import ValidationCache
    from chd_segmentation.models.q_route1.validation_store import ValidationWorkspace
    from chd_segmentation.models.q_route1.prepared_cache import PreparedLocalCache
    from chd_segmentation.models.q_route1.training_cache import TrainingCache
    from chd_segmentation.models.q_route1.cache_lifecycle import complete,remove_namespace
    from chd_segmentation.prediction.blocks import window_probabilities
    from verify_q_local_memory_real import bundles,prepare
    args.case_names,args.roi_xyz,args.target_spacing_xyz = NAMES,[[256,320],[224,288],[96,160]],[1.,1.,1.]
    manifest = read_json(args.manifest)
    paths = [Path(args.data_root)/row[key] for row in manifest['cases'] if row['case_id'] in NAMES for key in ('image','label')]
    before = {str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in paths}
    weights_hash = file_digest(args.pretrained)
    began = perf_counter()
    prepared = read_json(args.root/'course/prepared.json') if args.reuse_prepared else prepare(args.root,args)
    preprocessing_seconds = perf_counter()-began
    torch.set_num_threads(1)
    bundle,config = bundles(args.root/'model',prepared,args.pretrained,NAMES)
    bundle.config['work_root'] = str(args.root)
    bundle.config['logging']['case_details'] = True
    bundle.training_cache = TrainingCache(bundle.config,prepared,'local',bundle.training_cache.identity['parents'])
    bundle.model.eval()
    data = CaseDataset(prepared,dict(cache_bytes=0))
    resources = dict(DEFAULTS['resources'],device='cpu',cpu_processes=1,workers=0,max_workers=1,
        max_readers=1,cache_bytes=0,cpu_threads=1,ram_fraction=.8,reserve_ram_bytes=128*MIB,
        memory_limit_bytes=4*1024**3,max_wait=60.)
    job = RuntimeRequest(str(args.root),'validation-cache',args.root/'resources',args.root/'log',resources,
        ResourceDemand(fixed_bytes=2*1024**3,cpu_slots=1,local_batches=[1]))
    rows,child_rows = [],[]
    training = PreparedLocalCache(bundle.training_cache)
    with ResourceSession(job) as session,SessionGuard(session.handle) as guard:
        guard.config = dict(resources=resources,resource_handle=session.handle,work_root=str(args.root))
        bundle.validation_guard = guard
        for name in NAMES:
            entry = data.get(name)
            assert np.asarray(entry['roi_xyz']).tolist()==args.roi_xyz
            entry = dict(entry,processed_spacing=entry.get('processed_spacing',[1.,1.,1.]))
            reference = {}
            workspace_config = dict(bundle.config,work_root=str(args.root),run_dir=str(args.root/'validation-log'))
            cache = ValidationCache(bundle)
            mark = perf_counter()
            def produce():
                t = perf_counter()
                probability = window_probabilities(entry['image'],bundle.base,bundle.spec['patch'],11,
                    dict(overlap=.5,blend='gaussian',window_batch=1),bundle.device,workspace)
                features,candidates = frozen_local(bundle,entry,workspace)
                reference.update(probability=np.array(probability,copy=True),features=np.array(features,copy=True),
                    padded=np.array(workspace.maps['logits'],copy=True),candidates=candidates,
                    compute_seconds=perf_counter()-t)
                return probability,features,candidates
            with case_quota(guard,128*MIB,8*MIB,name,args.root/'validation-log') as quota,ValidationWorkspace(
                    workspace_config,dict(case_id=name,mode='compare'),128*MIB,guard,
                    storage='disk',reserved_bytes=quota) as workspace:
                with cache.acquire(entry,workspace,produce) as frozen:
                    build_seconds = perf_counter()-mark
                    actual = np.asarray(frozen['probability'])
                    np.testing.assert_array_equal(actual,reference['probability'])
                    np.testing.assert_array_equal(frozen['features'][0].numpy(),reference['features'])
                    assert [asdict(c) for c in frozen['candidates']]==[asdict(c) for c in reference['candidates']]
                    del actual
                    with TestCase().assertRaises(RuntimeError):
                        remove_namespace(cache.path,cache.owner)
                    mark = perf_counter()
                    old = local_probability(bundle,entry,reference['probability'].copy(),workspace)
                    expected = segmentation_statistics(old,entry['label'],entry['unknown_classes'],prepared['dataset'],workspace)
                    comparison_seconds = reference['compute_seconds']+perf_counter()-mark
                    del old
                    mark = perf_counter()
                    merged = local_probability(bundle,entry,frozen['probability'],workspace,frozen)
                    first = segmentation_statistics(merged,entry['label'],entry['unknown_classes'],prepared['dataset'],workspace)
                    first_seconds = perf_counter()-mark
                    np.testing.assert_allclose(first,expected,atol=2e-5,rtol=2e-5)
                    del merged
                location = cache.path/(cache.key(entry)+'.case')
                child_rows.append(dict(path=str(location),probability=checksum(reference['probability']),features=checksum(reference['features'])))
            original_key = cache.key(entry)
            parents = bundle.training_cache.identity['parents']
            assert parent_checksum(bundle)==parents
            parameter = next(bundle.base.parameters())
            saved_value = parameter.detach().clone()
            with torch.no_grad():
                parameter.add_(.01)
            bundle.training_cache.identity['parents'] = parent_checksum(bundle)
            assert cache.key(entry)!=original_key
            with torch.no_grad():
                parameter.copy_(saved_value)
            bundle.training_cache.identity['parents'] = parents
            assert parent_checksum(bundle)==parents
            with case_quota(guard,16*MIB,8*MIB,name,args.root/'validation-log') as quota,ValidationWorkspace(
                    workspace_config,dict(case_id=name,mode='warm'),16*MIB,guard,
                    storage='disk',reserved_bytes=quota) as workspace:
                mark = perf_counter()
                warmed = _validate_case(bundle,entry,workspace,name)['loss']
                warm_seconds = perf_counter()-mark
            np.testing.assert_allclose(warmed,expected,atol=2e-5,rtol=2e-5)
            assert checksum(np.asarray(CompressedArray(location/'probability.b2nd')))==child_rows[-1]['probability']
            def training_build(destination,key):
                values = dict(probability=reference['padded'],features=reference['features'])
                for kind,value in values.items():
                    np.save(destination/(kind+'.npy'),value,allow_pickle=False)
                shape = list(entry['image'].shape[1:])
                return dict(shape=shape,before=[(b-a)//2 for a,b in zip(shape,values['probability'].shape[1:])],
                    shapes={kind:list(value.shape) for kind,value in values.items()},
                    candidates=[asdict(c) for c in reference['candidates']])
            train_value = training.acquire(entry,training_build)
            np.testing.assert_array_equal(train_value.probability[(slice(None),)*5][0].numpy(),reference['probability'])
            with TestCase().assertRaises(RuntimeError):
                remove_namespace(training.path,training.owner)
            train_value.close()
            rows.append(dict(case_id=name,shape=list(entry['image'].shape[1:]),losses=[expected,first,warmed],
                max_error=max(abs(first-expected),abs(warmed-expected)),frozen_build_seconds=build_seconds,
                reference_compute_and_comparison_seconds=comparison_seconds,cached_local_and_loss_seconds=first_seconds,
                warm_validation_seconds=warm_seconds,immutable=True,compressed_exact=True))
            del reference
            data.clear()
            gc.collect()
            write_json(args.report/'report.json',dict(state='running',cases=rows,optimizer_updates=0))
        peak = session.state['peak_task_rss']
    write_json(args.root/'child.json',child_rows)
    command = [sys.executable,'-B',str(Path(__file__).resolve()),'child','--root',str(args.root),'--report',str(args.report)]
    result = subprocess.run(command,check=True,capture_output=True,text=True,timeout=60,env=os.environ.copy())
    write_json(args.report/'cross-process.json',dict(date='2026-12-01',model='模型未提供',identity='先心代码助手1-2',
        state='passed',stdout=result.stdout,stderr=result.stderr,scope='真实子进程只读压缩数组并核对完整数值摘要'))
    config = bundle.config
    checkpoint = Path(config['run_dir'])/'local/latest.pt'
    checkpoint.parent.mkdir(parents=True,exist_ok=True)
    save_state(checkpoint,dict(model=bundle.model.state_dict(),update=0,history=[dict(update=0,validation_loss=rows[-1]['losses'][-1])]))
    checkpoint_hash = file_digest(checkpoint)
    summary = dict(model='q_route1',stage='local',update=0,checkpoint=str(checkpoint),
        history=[dict(update=0,validation_loss=rows[-1]['losses'][-1])])
    assert complete(config,'local',summary)['state']=='retained'
    assert training.path.exists() and ValidationCache(bundle).path.exists()
    terminal = dict(config,updates=0)
    unknown = training.path/'keep-user-file.txt'
    unknown.write_text('本批清理检查文件',encoding='utf-8')
    with TestCase().assertRaises(ValueError):
        complete(terminal,'local',summary)
    assert unknown.is_file()
    unknown.unlink()
    cleanup = complete(terminal,'local',summary)
    assert cleanup['state']=='removed' and not training.path.exists() and not ValidationCache(bundle).path.exists()
    assert file_digest(checkpoint)==checkpoint_hash and load_state(checkpoint)['update']==0
    assert before=={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in paths}
    assert weights_hash==file_digest(args.pretrained)
    write_json(args.report/'report.json',dict(date='2026-12-01',model='模型未提供',identity='先心代码助手1-2',
        state='passed',cases=rows,raw_roi_xyz=args.roi_xyz,optimizer_updates=0,seconds=perf_counter()-began,
        preprocessing_seconds=preprocessing_seconds,reused_this_batch_prepared=args.reuse_prepared,
        peak_group_rss_bytes=peak,rss_sampling_seconds=1,peak_vram_bytes=None,
        original_inputs_unchanged=True,checkpoint_unchanged=True,active_reader_blocks_deletion=True,
        incomplete_retains=True,unknown_file_blocks_deletion=True,terminal_cleanup=cleanup,
        scope='CPU两例真实区域，零更新；以零更新检查点验证生命周期函数，不代表完整训练结束或CUDA验收'))
    print(json.dumps(dict(state='passed',optimizer_updates=0)),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['run','child'])
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--manifest')
    parser.add_argument('--data-root')
    parser.add_argument('--pretrained')
    parser.add_argument('--reuse-prepared',action='store_true')
    args = parser.parse_args()
    initialize(args.root)
    args.report.mkdir(parents=True,exist_ok=True)
    (child if args.mode=='child' else run)(args)


if __name__=='__main__':
    main()
