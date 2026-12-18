# 2026-12-19｜先心代码助手6｜原图局部区域的双方案几何和灰度核验
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize


def _vessel(mask, points, spacing):
    # 沿用 Q3 骨架、端点、分叉候选定义。内切球接触裁剪边缘时半径未知。
    result = np.zeros((len(points), 6), dtype=np.float32)
    boxes = ndimage.find_objects(mask.astype(np.uint8))
    if not boxes:
        return result
    box = tuple(slice(max(0, s.start-1), min(n, s.stop+1))
                for s, n in zip(boxes[0], mask.shape))
    part = np.ascontiguousarray(mask[box])
    skeleton = skeletonize(part).astype(bool)
    if not skeleton.any():
        return result
    degree = ndimage.convolve(skeleton.astype(np.uint8), np.ones((3,)*3, np.uint8),
                              mode='constant')[skeleton] - 1
    radii = ndimage.distance_transform_edt(part, sampling=spacing)[skeleton]
    centers = np.argwhere(skeleton) + [s.start for s in box]
    margin = np.minimum(centers, np.asarray(mask.shape)-1-centers) * spacing
    valid = margin.min(1) > radii + 1.
    if not valid.any():
        return result
    centers, radii, degree = centers[valid]*spacing, radii[valid], degree[valid]
    distance, nearest = cKDTree(centers).query(points*spacing)
    radius = radii[nearest]
    result[:, 0] = 1
    result[:, 1] = radius
    result[:, 2] = np.minimum(distance, 20)
    result[:, 3] = distance <= radius
    for column, selected in [(4, degree == 1), (5, degree >= 3)]:
        result[:, column] = 20
        if selected.any():
            values = cKDTree(centers[selected]).query(points*spacing)[0]
            result[:, column] = np.minimum(values, 20)
    return result


def measure(seg, ct, spacing, points, regions, sizes):
    """对每个修改区域的界面按物理面积加权。CT 保持原始读数。"""
    spacing = np.asarray(spacing, dtype=np.float64)
    if spacing.shape != (3,) or not np.all(np.isfinite(spacing) & (spacing > 0)):
        raise ValueError('需要与数组轴一致的毫米间距')
    if seg.shape != ct.shape:
        raise ValueError('CT 和分割必须同网格')
    index = tuple(points.T)
    label = seg[index]
    values = ct[index].astype(np.float32)

    def total(x):
        return np.bincount(regions, weights=x, minlength=len(sizes))

    area, edge, known, profile, contact = np.zeros((5, len(sizes)))
    neighbors = np.zeros(len(points), np.uint8)
    for axis in range(3):
        weight = np.prod(spacing)/spacing[axis]
        width = max(1, round(1.25/spacing[axis]))
        for sign in (-1, 1):
            def sample(offset):
                coord = points[:, axis] + offset*sign
                valid = (coord >= 0) & (coord < seg.shape[axis])
                ix = list(index)
                ix[axis] = coord.clip(0, seg.shape[axis]-1)
                return valid, seg[tuple(ix)], ct[tuple(ix)].astype(np.float32)

            valid, other, near = sample(1)
            left, inside, inner = sample(-width)
            right, outside, outer = sample(1+width)
            face = valid & (label != other)
            usable = face & left & right & (inside == label) & (outside == other)
            neighbors += face
            area += weight*total(face)
            edge += weight*total(face*np.abs(values-near))
            known += weight*total(usable)
            profile += weight*total(usable*np.abs(inner-outer))
            contact += weight*total(face & (other > 0) & (label > 0))
    den = np.maximum(area, 1e-8)
    fields = dict(area_mm2=area, edge_contrast=edge/den, profile_fraction=known/den,
                  profile_contrast=profile/np.maximum(known, 1e-8),
                  contact_fraction=contact/den, exposed_fraction=total(neighbors >= 4)/sizes,
                  interior_fraction=total(neighbors == 0)/sizes)
    for k, name in [(6, 'AO'), (7, 'PA')]:
        geometry = _vessel(seg == k, points, spacing)
        keys = ('available', 'radius_mm', 'axis_distance_mm', 'in_tube',
                'endpoint_distance_mm', 'junction_distance_mm')
        for key, column in zip(keys, geometry.T, strict=True):
            fields[name+'_'+key] = total(column)/sizes
    return fields
