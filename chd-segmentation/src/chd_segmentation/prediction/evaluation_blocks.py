from contextlib import ExitStack
import gzip
import math
from pathlib import Path
import shutil

import nibabel as nib
import numpy as np

from ..acceleration import ResourceDemand, ResourceSession, RuntimeRequest
from ..acceleration.legacy import SessionGuard
from ..models.stunet.streaming import tiles
from ..observability.events import event
from .evaluation_geometry import require_evaluation_geometry
from .workspace import PredictionWorkspace


def local_image(path, name, workspace):
    path = Path(path)
    if path.suffix != '.gz':
        return nib.load(path)
    image = nib.load(path)
    workspace.check_disk(math.prod(image.shape)*image.get_data_dtype().itemsize+16*1024**2)
    destination = workspace.path/(name+'.nii')
    with gzip.open(path, 'rb') as source, destination.open('xb') as target:
        shutil.copyfileobj(source, target, length=8*1024**2)
    return nib.load(destination)


def count_labels(prediction_path, reference_path, roi, classes, unknown, ignore, config, *, surface_mm=None, spacing=None,guard=None,source=None,export_space='source',source_binding=None):
    block_bytes = config['prediction'].get('max_block_bytes', 64*1024**2)
    policy = config['resources'].get('memory_policy')
    resources = dict(config['resources'],device='cpu',cpu_processes=1,gpu_ids=None,
                     memory_policy='shared_host_95' if policy=='shared_host_95' else 'host_fraction',
                     max_wait=config['resources']['wait_seconds'])
    demand = ResourceDemand(fixed_bytes=math.ceil((512*1024**2+4*block_bytes)*
        (1+resources.get('memory_margin_fraction',.5))),cpu_slots=1)
    request = RuntimeRequest(str(prediction_path),'evaluation',Path(config['work_root'])/'resources',
                             config['run_dir'],resources,demand)
    with ExitStack() as cleanup:
        if guard is None:
            session = cleanup.enter_context(ResourceSession(request))
            guard = cleanup.enter_context(SessionGuard(session.handle))
        else:
            from ..models.q3.evaluation_budget import evaluation_capacity
            from ..models.stunet.streaming import tile_extent
            shape = np.asarray([s.stop-s.start for s in roi])
            extent = np.asarray(tile_extent(shape,max(1,block_bytes//64)))
            limit = max((v['tolerance_mm'] for v in (surface_mm or {}).values()),default=0.)
            halo = 2*(np.ceil(limit/np.asarray(spacing)).astype(int)+2)
            amount = 4*block_bytes+192*int(np.prod(np.minimum(shape,extent+halo)))
            if amount>evaluation_capacity(guard):
                raise MemoryError('分割评价块及物理表面计算超出资源容量')
            cleanup.enter_context(guard.admit(amount,label='q3_segmentation_evaluation',wait=True))
        workspace = cleanup.enter_context(PredictionWorkspace(config,
            dict(evaluation=str(prediction_path),reference=str(reference_path)),block_bytes,guard))
        prediction_image = local_image(prediction_path,'prediction',workspace)
        reference_image = local_image(reference_path,'reference',workspace)
        geometry = require_evaluation_geometry(prediction_image, reference_image, reference_path,
                                               source, export_space, guard.checkpoint,source_binding=source_binding)
        event(config['run_dir'], 'evaluation_geometry_checked',
              case_id=None if source is None else source['case_id'], **geometry)
        shape = tuple(s.stop-s.start for s in roi)
        counts = {c:[0,0,0] for c in range(1,classes) if c not in unknown}
        surfaces = {c:[0,0] for c in counts}
        parts = tiles(shape,max(1,block_bytes//64))
        for index, part in enumerate(parts,1):
            with workspace.boundary():
                section = tuple(slice(s.start+base.start,s.stop+base.start) for s,base in zip(part,roi))
                prediction = np.asanyarray(prediction_image.dataobj[section])
                truth = np.asanyarray(reference_image.dataobj[section])
                if not np.isfinite(truth).all() or not np.equal(truth,np.rint(truth)).all():
                    raise ValueError('评价标签不是有限整数')
                truth = truth.astype(np.int16)
                truth[np.isin(truth,ignore)] = -1
                if not ((truth>=-1)&(truth<classes)).all():
                    raise ValueError('评价标签超出协议范围')
                valid = truth>=0
                if surface_mm:
                    from monai.metrics.utils import get_mask_edges
                    from scipy.ndimage import distance_transform_edt
                    import torch
                    distance_limit = max(record['tolerance_mm'] for record in surface_mm.values())
                    halo = np.ceil(distance_limit/np.asarray(spacing)).astype(int)+2
                    outer = tuple(slice(max(r.start,s.start-h),min(r.stop,s.stop+h)) for s,r,h in zip(section,roi,halo))
                    inner = tuple(slice(s.start-o.start,s.stop-o.start) for s,o in zip(section,outer))
                    a = np.asarray(prediction_image.dataobj[outer])
                    b = np.asarray(reference_image.dataobj[outer])
                    if min(b.shape)<2:
                        continue_surface = True
                    else:
                        continue_surface = False
                        valid_corners = (b>=0)&~np.isin(b,ignore)
                        reliable = np.lib.stride_tricks.sliding_window_view(valid_corners,(2,2,2)).all(axis=(-3,-2,-1))
                    for c,(matched,total) in surfaces.items():
                        if c not in surface_mm or continue_surface:
                            continue
                        left,right,left_area,right_area = [v.numpy() for v in get_mask_edges(
                            torch.from_numpy(a==c),torch.from_numpy(b==c),crop=False,spacing=tuple(spacing),
                            always_return_as_numpy=False)]
                        left &= reliable
                        right &= reliable
                        n = 0.
                        for source,target,areas in ((left,right,left_area),(right,left,right_area)):
                            owned = source[inner]
                            weights = areas[inner]
                            n += float(weights[owned].sum(dtype=np.float64))
                            if source[inner].any() and target.any():
                                distances = distance_transform_edt(~target,sampling=spacing)
                                matched += float(weights[owned & (distances[inner]<=surface_mm[c]['tolerance_mm'])].sum(dtype=np.float64))
                        surfaces[c] = [matched,total+n]
                for c, value in counts.items():
                    target, found = (truth==c)&valid, (prediction==c)&valid
                    value[0] += int(target.sum())
                    value[1] += int(found.sum())
                    value[2] += int((target&found).sum())
                    del target, found
                del prediction, truth, valid
            workspace.progress('evaluation',index,None)
        del prediction_image, reference_image
    result = {str(c):dict(reference_voxels=target,predicted_voxels=found,
        dice=float(2*overlap/(target+found)) if target+found else None)
        for c,(target,found,overlap) in counts.items()}
    if surface_mm is not None:
        for c,(matched,total) in surfaces.items():
            record = surface_mm.get(c,{})
            result[str(c)].update(surface_dice=matched/total if total else None,surface_area_mm2=total,
                matched_surface_area_mm2=matched,surface_tolerance_mm=record.get('tolerance_mm'),
                surface_reference_source=record.get('reference_source'),surface_method='monai_subvoxel_area',
                surface_reason=None if total else 'no_reviewed_surface' if record else 'missing_independent_retest_tolerance')
    return result
