# 2026-11-30，模型未提供，先心代码助手1-2：真实区域、持久冻结输入及最多两次训练更新的续训检查。
import argparse
from copy import deepcopy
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


def initialize(root):
    root.mkdir(parents=True,exist_ok=True)
    temporary = root/'temporary'
    temporary.mkdir(exist_ok=True)
    os.environ.update(CHD_Q_MEMORY_TEST_ROOT=str(root),CHD_RUNTIME_DIR=str(root/'runtime'),
        TEMP=str(temporary),TMP=str(temporary),TMPDIR=str(temporary),
        PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',MPLCONFIGDIR=str(temporary/'matplotlib'))
    sys.dont_write_bytecode = True
    sys.path.insert(0,str(PROJECT/'src'))


def child(args):
    import numpy as np
    from chd_segmentation.artifacts.store import read_json
    from chd_segmentation.data.dataset import CaseDataset
    from chd_segmentation.models.q_route1.training_cache import TrainingCache
    from chd_segmentation.models.q_route1.prepared_cache import PreparedLocalCache
    if args.current_source:
        import importlib.util
        spec = importlib.util.spec_from_file_location('chd_segmentation.models.q_route1._current_prepared_cache',
            PROJECT/'src/chd_segmentation/models/q_route1/prepared_cache.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        PreparedLocalCache = module.PreparedLocalCache
    meta = read_json(args.root/'child.json')
    prepared = read_json(args.root/'course/prepared.json')
    dataset = CaseDataset(prepared,dict(cache_bytes=0))
    source_cache = TrainingCache(meta['config'],prepared,'local',meta['parents'])
    if args.tiny_limit:
        source_cache.limit = 1
    cache = PreparedLocalCache(source_cache)
    assert not args.tiny_limit or cache.limit==1
    def unexpected(*_):
        raise AssertionError('持久缓存命中时不应重新推理')
    result = []
    for name in NAMES:
        entry = dataset.get(name)
        value = cache.acquire(entry,unexpected)
        full = value.probability[(slice(None),slice(None),slice(None),slice(None),slice(None))]
        result.append(dict(case_id=name,sha256=hashlib.sha256(full.numpy().tobytes()).hexdigest(),
                           features_sha256=hashlib.sha256(value.features.numpy().tobytes()).hexdigest()))
        value.close()
    if args.owner_recovery:
        recovery_config = dict(meta['config'],run_dir=str(args.root/'owner-recovery-models'))
        recovery = PreparedLocalCache(TrainingCache(recovery_config,prepared,'local',meta['parents']))
        recovery.path.mkdir(parents=True,exist_ok=True)
        (recovery.path/'owner.json.pending').write_text('{',encoding='utf-8')
        value = recovery.acquire(dataset.get(NAMES[0]),unexpected)
        assert (recovery.path/'owner.json').is_file()
        assert not (recovery.path/'owner.json.pending').exists()
        value.close()
    print(json.dumps(result))


def run(args):
    import numpy as np
    import psutil
    import torch
    from chd_segmentation.artifacts.store import read_json,write_json,file_digest
    from chd_segmentation.acceleration import ResourceSession,RuntimeRequest,ResourceDemand
    from chd_segmentation.acceleration.legacy import SessionGuard
    from chd_segmentation.acceleration.model_supply import CpuReady,OrderedSupply
    from chd_segmentation.config import DEFAULTS
    from chd_segmentation.data.dataset import CaseDataset
    from chd_segmentation.models.supply import AdmittedCases
    from chd_segmentation.models.q_route1.prepared_cache import PreparedLocalCache
    from chd_segmentation.models.q_route1.geometry import crop_local_input,sample_context
    from chd_segmentation.models.q_route1.sampling import CandidateRecord
    from chd_segmentation.models.q_route1.preparation import prepare_candidates
    from chd_segmentation.models.q_route1.training_retry import random_state,restore_random
    from chd_segmentation.models.contracts import require_resume_contract
    from chd_segmentation.models.workflow import save_state,load_state
    from chd_segmentation.training.checkpoint import tensors_equal
    from verify_q_local_memory_real import bundles,prepare
    began = perf_counter()
    args.case_names,args.roi_xyz = NAMES,[[192,320],[192,320],[32,160]]
    args.target_spacing_xyz = [1.,1.,1.]
    original = read_json(args.manifest)
    sources = [Path(args.data_root)/row[key] for row in original['cases'] if row['case_id'] in NAMES for key in ('image','label')]
    before = {str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in sources}
    weights_hash = file_digest(args.pretrained)
    prepared = read_json(args.root/'course/prepared.json') if args.continue_test else prepare(args.root,args)
    if (args.root/'resumed-latest.pt').exists():
        raise ValueError('本批两次更新额度已经使用，禁止重复训练')
    torch.set_num_threads(2)
    bundle,config = bundles(args.root/'model',prepared,args.pretrained,NAMES)
    bundle.training_cache.settings['persistent_local'] = False
    data = CaseDataset(prepared,dict(cache_bytes=0))
    resources = dict(DEFAULTS['resources'],device='cpu',cpu_processes=1,cpu_threads=2,
        workers=0,max_workers=1,max_readers=1,cache_bytes=0,memory_limit_bytes=8*2**30,
        reserve_ram_bytes=256*2**20,ram_fraction=.8,max_wait=120,poll_seconds=.1)
    request = RuntimeRequest(str(args.root),'q-prepared-real',args.root/'resources',args.root/'resource-log',
        resources,ResourceDemand(fixed_bytes=2*2**30,cpu_slots=2,reader_slots=1,workspace_bytes=32*2**20,local_batches=[1]))
    references,checks,timing = {},[],{}
    with ResourceSession(request) as session,SessionGuard(session.handle) as guard:
        guard.config = dict(resources=resources,resource_handle=session.handle,work_root=str(args.root))
        bundle.training_guard = guard
        mark = perf_counter()
        for name in NAMES:
            entry = data.get(name)
            if args.continue_test:
                from chd_segmentation.models.q_route1.local_cache import LocalCache
                def unexpected(*_):
                    raise AssertionError('继续本批检查应读取已经生成的真实区域缓存')
                bundle.frozen_store = LocalCache(bundle.training_cache).acquire(entry,unexpected,guard)
                probability,features,candidates = (bundle.frozen_store.probability,
                    bundle.frozen_store.features,bundle.frozen_store.candidates)
            else:
                probability,features,candidates = bundle.frozen(entry)
            references[name] = dict(probability=probability.clone(),features=features.clone(),candidates=deepcopy(candidates))
            bundle.clear_frozen()
        bundle.clear_frozen()
        timing['legacy_build_seconds'] = perf_counter()-mark
        rng = np.random.default_rng(20261130)
        legacy_files = {str(p):file_digest(p) for p in (bundle.training_cache.path.parent/'local-blocks').rglob('*')
                        if p.name in ('probability.npy','features.npy','entry.json')}
        if not args.continue_test:
            records = bundle.prepare_training(data,[NAMES[0]])
            bundle.set_training_records(records,[NAMES[0]])
            optimizer = bundle.optimizer()
            entry = bundle.sample(data,[NAMES[0]],rng)
            optimizer.zero_grad(set_to_none=True)
            loss = bundle.loss(entry,rng,1)
            loss.backward()
            optimizer.step()
            bundle.clear_frozen()
            checkpoint = dict(model=bundle.model.state_dict(),optimizer=optimizer.state_dict(),
                random=random_state(bundle,rng,torch.device('cpu')),config=deepcopy(config),prepared=prepared,
                parent_models=bundle.parent_models,update=1,history=[dict(update=1,loss=float(loss))])
            save_state(args.root/'legacy-latest.pt',checkpoint)
            del optimizer,loss,checkpoint
        checks.append('真实旧格式冻结输入与第1次训练更新检查点已保存')
        parents = bundle.training_cache.identity['parents']
        del bundle
        gc.collect()
        saved = load_state(args.root/'legacy-latest.pt')
        bundle,config = bundles(args.root/'model',prepared,args.pretrained,NAMES)
        bundle.training_guard = guard
        bundle.training_cache.settings.update(persistent_local=True,local_bytes=1)
        bundle.training_cache.limit = 1
        assert not require_resume_contract(saved['config'],prepared,config,prepared,'local')
        bundle.model.load_state_dict(saved['model'],strict=True)
        optimizer = bundle.optimizer()
        optimizer.load_state_dict(saved['optimizer'])
        assert tensors_equal(bundle.model.state_dict(),saved['model'])
        assert tensors_equal(optimizer.state_dict(),saved['optimizer'])
        cache = PreparedLocalCache(bundle.training_cache)
        mark = perf_counter()
        for name in NAMES:
            entry = data.get(name)
            actual = bundle.frozen(entry)
            full = actual[0][(slice(None),slice(None),slice(None),slice(None),slice(None))]
            torch.testing.assert_close(full,references[name]['probability'],atol=0,rtol=0)
            torch.testing.assert_close(actual[1],references[name]['features'],atol=0,rtol=0)
            assert actual[2]==references[name]['candidates']
            for candidate in actual[2][:2]:
                start = tuple(int(np.floor(c-(config['local_size']-1)/2+.5)) for c in candidate.center)
                expected = crop_local_input(entry['image'],references[name]['probability'],start,config['local_size'])
                received = crop_local_input(entry['image'],actual[0],start,config['local_size'])
                for a,b in zip(expected,received):
                    torch.testing.assert_close(a,b,atol=0,rtol=0)
                torch.testing.assert_close(sample_context(actual[1],candidate.center,samples=4),
                    sample_context(references[name]['features'],candidate.center,samples=4),atol=0,rtol=0)
            bundle.clear_frozen()
        timing['migration_and_compare_seconds'] = perf_counter()-mark
        assert all(file_digest(p)==value for p,value in legacy_files.items())
        checks.append('16GiB额度路径之外持久保留；NPY转B2ND、概率与特征、裁剪、上下文及候选逐值一致；原NPY不变')
        broken_key = 'f'*64
        incomplete = cache.path/(broken_key+'.pending')
        incomplete.mkdir()
        cache.remove_pending(incomplete,broken_key)
        incomplete.mkdir()
        (incomplete/'owner.json.pending').write_text('{',encoding='utf-8')
        cache.remove_pending(incomplete,broken_key)
        assert not incomplete.exists()
        failure_log = args.root/'event-parent-file'
        failure_log.write_text('本批日志失败检查',encoding='utf-8')
        active_claims = dict(session.handle.state['claims'])
        cache.log_dir = failure_log
        with TestCase().assertRaises(OSError):
            cache.acquire(data.get(NAMES[0]),lambda *_:None,guard)
        assert dict(session.handle.state['claims'])==active_claims
        checks.append('未完成归属登记可清理；真实日志路径失败后读取资源票释放')
        meta = dict(config=config,parents=parents)
        write_json(args.root/'child.json',meta)
        mark = perf_counter()
        child_result = subprocess.run([sys.executable,'-B',str(__file__),'--root',str(args.root),'--child'],
            stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True,timeout=60)
        rows = json.loads(child_result.stdout.decode('utf-8').splitlines()[-1])
        for row in rows:
            ref = references[row['case_id']]
            assert row['sha256']==hashlib.sha256(ref['probability'].numpy().tobytes()).hexdigest()
            assert row['features_sha256']==hashlib.sha256(ref['features'].numpy().tobytes()).hexdigest()
        timing['cross_process_hit_seconds'] = perf_counter()-mark
        checks.append('独立进程两例缓存全部命中，未调用生成函数')
        context = torch.multiprocessing.get_context('spawn')
        ready = CpuReady(context,1,args.root/'supply',handle=session.handle)
        gate = OrderedSupply(context,[1],1,ready,args.root/'supply',capacity_bytes=32*2**20,
            estimates=[dict(case_id=NAMES[0],workspace_bytes=2*2**20)],handle=session.handle)
        admitted = AdmittedCases(prepared,dict(cache_bytes=0),with_label=True,log_dir=args.root/'supply',
            rank=0,gate=gate,device=torch.device('cpu'))
        mark = perf_counter()
        torch.distributed.init_process_group('gloo',store=torch.distributed.FileStore(str(args.root/'gloo-store'),1),rank=0,world_size=1)
        try:
            prepare_candidates(bundle,admitted,[NAMES[0]],0,1,gate,torch.device('cpu'),
                resume_records=saved['random']['extra']['sampler']['identity'])
        finally:
            torch.distributed.destroy_process_group()
        timing['resume_prepare_seconds'] = perf_counter()-mark
        assert bundle.sampler.identity==saved['random']['extra']['sampler']['identity']
        restore_random(saved['random'],bundle,rng,torch.device('cpu'))
        before_draw = deepcopy(bundle.sampler.state_dict())
        from chd_segmentation.models.q_route1.sampling import CandidateSampler
        independent = CandidateSampler([CandidateRecord(**r) for r in before_draw['identity']],config['seed'])
        independent.load_state_dict(before_draw)
        expected_pick = independent.draw()
        entry = bundle.sample(data,[NAMES[0]],rng)
        assert bundle.picked==expected_pick
        checks.append('真实候选准备入口复用旧检查点候选清单，优化器与随机状态恢复后下一次抽样一致')
        old_parameters = {k:v.detach().clone() for k,v in bundle.model.named_parameters()}
        optimizer.zero_grad(set_to_none=True)
        loss = bundle.loss(entry,rng,2)
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        assert any(not torch.equal(old_parameters[k],v) for k,v in bundle.model.named_parameters())
        save_state(args.root/'resumed-latest.pt',dict(model=bundle.model.state_dict(),optimizer=optimizer.state_dict(),
            update=2,history=[*saved['history'],dict(update=2,loss=float(loss))],random=random_state(bundle,rng,torch.device('cpu'))))
        bundle.clear_frozen()
        admitted.clear()
        data.clear()
        checks.append('从第1步检查点继续到第2步，保留旧历史，模型参数实际更新')
    assert before=={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in sources}
    assert file_digest(args.pretrained)==weights_hash
    files = [p for p in args.root.rglob('*') if p.is_file()]
    assert len(files)<=650 and sum(p.stat().st_size for p in files)<=4*2**30
    write_json(args.report,dict(date='2026-11-30',model='模型未提供',identity='先心代码助手1-2',state='passed',
        cases=NAMES,raw_roi_xyz=args.roi_xyz,optimizer_updates=2,checks=checks,timing=timing,
        seconds=perf_counter()-began,peak_rss_bytes=getattr(psutil.Process().memory_info(),'peak_wset',None),
        peak_vram_bytes=None,original_data_and_weights_unchanged=True,
        artifact_files=len(files),artifact_bytes=sum(p.stat().st_size for p in files),
        files=[dict(path=str(p),bytes=p.stat().st_size) for p in files],
        scope='两例真实小区域，实际CPU依赖；组件级旧检查点恢复及单rank真实供数入口；未验证服务器全CT、CUDA或双rank完整训练'))
    print(json.dumps(dict(state='passed',optimizer_updates=2,seconds=perf_counter()-began)))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--report',type=Path)
    parser.add_argument('--manifest')
    parser.add_argument('--data-root')
    parser.add_argument('--pretrained')
    parser.add_argument('--child',action='store_true')
    parser.add_argument('--continue-test',action='store_true')
    parser.add_argument('--tiny-limit',action='store_true')
    parser.add_argument('--current-source',action='store_true')
    parser.add_argument('--owner-recovery',action='store_true')
    args = parser.parse_args()
    initialize(args.root)
    child(args) if args.child else run(args)
