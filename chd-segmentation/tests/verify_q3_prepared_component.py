# 2026-11-30｜GPT-6｜代码助手2｜真实区域的压缩CPU准备、冻结载荷及清理组件检查。
from copy import deepcopy
from dataclasses import asdict
import gc
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F


def verify(args,guard,raw_entries,entries,manifest,native,settings,located,probability,candidates):
    from chd_segmentation.artifacts.store import digest,file_digest
    from chd_segmentation.models.workflow import options
    from chd_segmentation.models.q3.cache import cache_lease,location,BlockTensor
    from chd_segmentation.models.q3.dataset import canonical_labels
    from chd_segmentation.models.q3.training_cache import Q3TrainingCache
    from chd_segmentation.models.q3.prepare import complete
    from chd_segmentation.models.q3.l1.inputs import pooled,targets
    from chd_segmentation.models.q3.l1.candidates import LandmarkCandidate
    from chd_segmentation.models.q3.fusion import DeltaFusion
    from chd_segmentation.models.q3.l1.workspace import LandmarkWorkspace
    project = Path(__file__).resolve().parents[1]
    cfg = options(project/'configs/models/q3_a_l1.yaml',dict(device='cuda',run_dir=str(args.root/'train'),
        work_root=str(args.root),technical=True,updates=1 if args.resume_check_only else 2,patch=32,accumulation=1,
        execution=dict(gpu_count=1),
        prepared_cache=dict(root=str(args.root/'compressed'),compression_chunk_bytes=65536),
        cpu_preparation=dict(max_threads=2)))
    cfg['localizer'] = settings
    rows = {r['case_id']:r for r in manifest['cases'] if r['case_id'] in [e['case_id'] for e in raw_entries]}
    pointers = {}
    for entry in raw_entries:
        source = args.data/(entry['case_id']+'_image.nii.gz')
        stat = source.stat()
        pointers[entry['case_id']] = dict(key=digest(dict(source=str(source),stamp=[stat.st_size,stat.st_mtime_ns],roi=entry['roi_xyz'])),
            shape_czyx=list(entry['image'].shape))
    prepared = dict(dataset='imagechd',dataset_json=dict(labels={n:i for i,n in enumerate(native)}),
        plan=dict(component='native-normalized-32-region',spacing=[e['processed_spacing'] for e in raw_entries]),
        storage=dict(root=str(args.root/'existing-input'),cases=pointers),
        manifest=dict(data_root=str(args.data),cases=list(rows.values())),identity=digest(pointers),technical=True)
    made = dict(pool=0,target=0,frozen=0)
    result = dict(cases=[],cpu_prepared_from_cuda_config=True)
    cache = Q3TrainingCache(cfg,prepared,'localizer')
    cache.pool_cache.guard = cache.cache.guard = guard
    began = perf_counter()
    with cache_lease(cfg,prepared):
        for entry,expected in zip(raw_entries,entries):
            def produce_pool():
                made['pool'] += 1
                return pooled(entry,cfg,guard,'localizer')
            value = cache.pool_cache.get(entry,produce_pool,2**20)
            for actual,wanted in zip(value,expected[:2]):
                torch.testing.assert_close(actual,wanted,rtol=0,atol=0)
            raw,unknown = canonical_labels(entry['label'],entry['unknown_classes'],native)
            canonical = dict(entry,label=raw,unknown_classes=unknown)
            def produce_target():
                made['target'] += 1
                return targets(canonical,rows[entry['case_id']],cfg,guard,'localizer',{})
            value = cache.cache.get(canonical,produce_target,2**20)
            for key in ('heat','mask','offset','offset_mask'):
                torch.testing.assert_close(value[key],expected[2][key],rtol=0,atol=0)
            assert value['states']==expected[2]['states']
            local = Q3TrainingCache(dict(cfg,device='cpu'),prepared,'local')
            assert local.pool_cache.key(entry)==cache.pool_cache.key(entry)
            assert cache.pool_cache.key(entry)!=cache.cache.key(canonical)
            result['cases'].append(dict(case_id=entry['case_id'],pool_target_equal=True))
        expected_count = 2 if args.worker=='first' else 0
        assert made['pool']==made['target']==expected_count,made
        entry = raw_entries[1]
        coarse = F.interpolate(probability,size=(32,)*3,mode='trilinear',align_corners=False)
        frozen = Q3TrainingCache(cfg,prepared,'local',dict(base='component-no-r2-base',
            localizer=file_digest(args.root/'frozen-component.pt')))
        frozen.candidate_type = LandmarkCandidate
        frozen.pool_cache.guard = guard
        workspace_config = dict(work_root=str(args.root),resources=guard.client.handle.resources)
        def produce_frozen():
            if args.worker=='resume':
                raise AssertionError('固定第一份真实组件检查点的冻结缓存丢失')
            made['frozen'] += 1
            return coarse,located['features'],candidates,candidates
        with LandmarkWorkspace(workspace_config,dict(route='Q3-A',case_id=entry['case_id'],phase=args.worker),16*2**20,guard) as workspace:
            with frozen.candidates(entry,workspace,produce_frozen) as values:
                block,features,original,selected = values
                assert isinstance(block,BlockTensor)
                region = (slice(None),slice(None),slice(3,13),slice(4,15),slice(5,17))
                decoded = block[region]
                if args.worker=='first':
                    torch.testing.assert_close(decoded,coarse[region],rtol=0,atol=0)
                assert decoded.shape==(1,11,10,11,12)
                json.dumps([asdict(c) for c in selected],allow_nan=False)
                fusion = DeltaFusion(block,list(range(11)),workspace)
                fused = fusion.finish()
                torch.testing.assert_close(fused[region],decoded,rtol=0,atol=0)
                del block,features,original,selected,fusion,fused,decoded,values
        assert made['frozen']==(1 if args.worker=='first' else 0),made
        record = complete(cfg,prepared,'local',dict(update=0,reason=None))
        assert record['retained'] and location(cfg,prepared)[2].exists()
        result['interrupted_retained'] = True
        if args.worker=='resume':
            # 所有压缩数组引用释放后调用实际完成入口，原始输入不属于清理范围。
            del frozen,local,cache,value
            gc.collect()
            result['cleanup'] = complete(cfg,prepared,'local',dict(update=cfg['updates'],reason=None))
            assert result['cleanup']['root_absent']
        result.update(seconds=perf_counter()-began,produced=made,cuda_initialized=torch.cuda.is_initialized(),
            frozen_scope='实际L1/局部概率头组件输出，仅测压缩载荷与块读，未加载正式r2父权重')
        assert not result['cuda_initialized']
    return result
