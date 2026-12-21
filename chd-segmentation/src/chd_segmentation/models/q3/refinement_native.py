# 2026-12-19｜先心代码助手6｜原图恢复、有效范围和验证
import numpy as np
import torch

from ...prediction.blocks import restore_blocks
from ..stunet.streaming import tiles
from .refinement import edit_tiles, editable_boxes
from .refinement_training import image_patch, projection
from .space import source_index_affine


def native_mask(entry, candidates):
    shape = entry['image'].shape[1:]
    mask = np.zeros(entry['source_shape_xyz'], bool)
    affine = source_index_affine(entry, (0, 0, 0))
    # 工作体素中心 [a,b) 对应的连续支撑 [a-.5,b-.5)，仅有正比例轴置换。
    for a, b in editable_boxes(candidates, shape):
        bounds = np.ceil((np.asarray([a, b])-.5) @ affine[:3,:3].T + affine[:3,3]).astype(int)
        left, right = np.clip(bounds, 0, mask.shape)
        mask[tuple(map(slice, left, right))] = True
    return mask


@torch.no_grad()
def restore_pair(refiner, entry, coarse, candidates, workspace):
    image = entry['image']
    shape = image.shape[1:]
    prob = workspace.create('region_probs', (8, *shape), np.float32)
    for box in tiles(shape, max(1, workspace.block_bytes//160)):
        with workspace.boundary():
            prob[(slice(None), *box)] = projection(coarse, box)
        workspace.release()
    base = restore_blocks(prob, entry, workspace, output_name='region_base')
    device = next(refiner.parameters()).device
    previous = None
    for start, dst, src, valid in edit_tiles(candidates, shape):
        with workspace.boundary():
            if start != previous:
                x = torch.from_numpy(image_patch(image, start)).to(device)[None, None]
                proposal = refiner(x)[0].softmax(0).cpu().numpy()
                if not np.isfinite(proposal).all():
                    raise FloatingPointError('局部概率非有限')
                previous = start
            np.copyto(prob[(slice(None), *dst)], proposal[(slice(None), *src)], where=valid[None])
        workspace.release()
    direct = restore_blocks(prob, entry, workspace)
    mask = native_mask(entry, candidates)
    np.copyto(direct, base, where=~mask)
    return base.T, direct.T, mask.T


def compare(base, result, truth, editable, unknown):
    counts = np.zeros((2, 8, 8), np.int64)
    corrected = harmed = both = missed = errors = 0
    for a, b, t, m in zip(base, result, truth, editable, strict=True):
        valid = t >= 0
        if np.any(t[valid] > 7):
            raise ValueError('原图真值标签越界')
        for matrix, labels in zip(counts, (a, b)):
            matrix += np.bincount(t[valid]*8+labels[valid], minlength=64).reshape(8,8)
        diff = valid & (a != b)
        if (diff & ~m).any():
            raise ValueError('候选范围外发生修改')
        errors += int((valid & (a != t)).sum())
        missed += int((valid & (a != t) & ~m).sum())
        corrected += int((diff & (b == t)).sum())
        harmed += int((diff & (a == t)).sum())
        both += int((diff & (a != t) & (b != t)).sum())
    return paired_counts(counts, unknown, corrected, harmed, both, errors, missed)


def paired_counts(counts, unknown, corrected, harmed, both, errors, missed):
    changed = corrected+harmed+both
    values = {}
    for k in range(1,8):
        den = counts[:,k,:].sum(1)+counts[:,:,k].sum(1)
        if k not in unknown and (den > 0).all():
            old, new = 2*counts[:,k,k]/den
            values[str(k)] = [float(old), float(new), float(new-old)]
    if not values:
        raise ValueError('没有可配对的原图结构')
    return dict(classes=values, gain=float(np.mean([v[2] for v in values.values()])),
                corrected=corrected, harmed=harmed, both_wrong=both, errors=errors,
                outside_errors=missed, changed=changed, unchanged=int(counts[0].sum())-changed)


def validation_grid(base, direct, mask, truth, roi, unknown, regions, heads, grid):
    """只扫描一遍原图，其余阈值由受影响体素的混淆矩阵增量精确计算。"""
    from .region_decision import region_scores
    matrix = np.zeros((8,8), np.int64)
    missed = 0
    for a, t, m in zip(base[roi], truth[roi], mask[roi], strict=True):
        valid = t >= 0
        if (t[valid] > 7).any():
            raise ValueError('原图真值标签越界')
        matrix += np.bincount(t[valid]*8+a[valid], minlength=64).reshape(8,8)
        missed += int((valid & (a != t) & ~m).sum())
    errors = int(matrix.sum()-matrix.trace())
    if regions is None:
        ref = paired_counts(np.stack([matrix, matrix]), unknown, 0, 0, 0, errors, missed)
        return dict(direct=ref, options=[ref]*len(grid), intensity=[ref]*len(grid))
    limits = np.asarray([(s.start, s.stop) for s in roi])
    inside = ((regions.points >= limits[:,0]) & (regions.points < limits[:,1])).all(1)
    ix = tuple(regions.points.T)
    if not mask[ix].all():
        raise ValueError('修改超出候选并集')
    valid = inside & (truth[ix] >= 0)
    a, b, t = base[ix][valid], direct[ix][valid], truth[ix][valid]
    ids = regions.ids[valid]

    def evaluate(take):
        old, new, gt = a[take], b[take], t[take]
        change = np.bincount(gt*8+new, minlength=64)-np.bincount(gt*8+old, minlength=64)
        counts = np.stack([matrix, matrix+change.reshape(8,8)])
        good, bad = int((new == gt).sum()), int((old == gt).sum())
        return paired_counts(counts, unknown, good, bad, len(gt)-good-bad, errors, missed)

    def sweep(judge):
        scores = region_scores(regions, [judge])
        return [evaluate((scores > threshold)[ids]) for threshold in grid]

    return dict(direct=evaluate(slice(None)), options=sweep(heads.judge), intensity=sweep(heads.intensity))
