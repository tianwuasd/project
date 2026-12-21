# 2026-12-19｜先心代码助手5｜最终原生分割的局部毫米几何证据。
from itertools import product

import numpy as np
import psutil
from scipy import ndimage
from skimage.morphology import skeletonize


LABELS = ('background', 'LV', 'RV', 'LA', 'RA', 'Myo', 'AO', 'PA')
SCHEMA = 'q3-refinement-final-segmentation-geometry-v1'
OFFSETS = tuple(v for v in product((-1, 0, 1), repeat=3) if any(v))
REVERSE = tuple(OFFSETS.index(tuple(-x for x in v)) for v in OFFSETS)
MAX_NODES = 200_000
MAX_WORKSPACE = 1024**3


def _reserve(required):
    memory = psutil.virtual_memory()
    available = int(memory.available - np.ceil(memory.total * .05))
    if required > min(MAX_WORKSPACE, available):
        raise MemoryError(f'几何证据需预留 {required} 字节；工作区上限 '
                          f'{min(MAX_WORKSPACE, available)} 字节，保留整机5%内存')


def _mm(points, affine):
    return np.asarray(points, dtype=np.float64) @ affine[:3, :3].T + affine[:3, 3]


def _inventory(seg):
    # 逐切片统计，避免为整卷生成坐标数组或标签副本。
    counts = np.zeros(8, dtype=np.int64)
    low = np.full((2, 3), seg.shape, dtype=np.int64)
    high = np.zeros((2, 3), dtype=np.int64)
    for z, plane in enumerate(seg):
        counts += np.bincount(plane.reshape(-1).astype(np.intp, copy=False), minlength=8)
        for i, label in enumerate((6, 7)):
            mask = plane == label
            rows = np.flatnonzero(mask.any(axis=1))
            if len(rows):
                cols = np.flatnonzero(mask.any(axis=0))
                low[i] = np.minimum(low[i], (z, rows[0], cols[0]))
                high[i] = np.maximum(high[i], (z+1, rows[-1]+1, cols[-1]+1))
    return counts, low, high


def _radius(points, radii, shape, spacing):
    margin = np.minimum(points + .5, np.asarray(shape) - .5 - points) * spacing
    censored = radii >= margin.min(axis=1)
    return [None if flag else float(r) for r, flag in zip(radii, censored)], censored.tolist()


def _contacts(part, origin, vessel, affine, spacing, cap):
    # 只统计六邻接真实共面界面；接触不认证解剖连接或接收腔身份。
    result = []
    targets = (1, 2, 3, 4, 7) if vessel == 6 else (1, 2, 3, 4)
    for target in targets:
        area, faces = 0., 0
        weighted = np.zeros(3, dtype=np.float64)
        for axis in range(3):
            a, b = [slice(None)]*3, [slice(None)]*3
            a[axis], b[axis] = slice(None, -1), slice(1, None)
            left, right = part[tuple(a)], part[tuple(b)]
            contact = ((left == vessel) & (right == target)) | (
                (right == vessel) & (left == target))
            indices = np.argwhere(contact)
            if len(indices):
                face_area = float(np.prod(spacing) / spacing[axis])
                center = indices.mean(axis=0) + origin
                center[axis] += .5
                weighted += len(indices)*face_area*center
                area += len(indices)*face_area
                faces += len(indices)
        if faces:
            result.append(dict(id=f'{LABELS[vessel]}-contact-{LABELS[target]}',
                source=LABELS[vessel], target='unknown', candidate_label=LABELS[target],
                relation='segmentation_face_contact_candidate', identity_verified=False,
                visible=None, score=None, contact_centroid_mm=_mm(weighted/area, affine).tolist(),
                contact_area_mm2=area, face_count=faces, spatially_connected_site_verified=False,
                status='candidate', reason='hard_segmentation_contact_only'))
    return result[:cap], len(result)


def _paths(skeleton, degree, junctions, cap, point_cap, origin, affine, distance,
           shape, spacing, name):
    nodes = np.argwhere(skeleton)
    visited = np.zeros(skeleton.shape, dtype=np.uint32)
    # degree!=2 节点优先，随后覆盖闭环；每条无向骨架边只遍历一次。
    order = np.concatenate((np.flatnonzero(degree[tuple(nodes.T)] != 2),
                            np.flatnonzero(degree[tuple(nodes.T)] == 2)))
    output, seen_paths, source_points, remaining = [], 0, 0, point_cap
    grid_shape = np.asarray(skeleton.shape)

    def neighbors(point):
        for i, offset in enumerate(OFFSETS):
            other = tuple(point[d] + offset[d] for d in range(3))
            if all(0 <= other[d] < grid_shape[d] for d in range(3)) and skeleton[other]:
                yield i, other

    def mark(point, other, direction):
        visited[point] |= np.uint32(1 << direction)
        visited[other] |= np.uint32(1 << REVERSE[direction])

    for index in order:
        start = tuple(nodes[index])
        for direction, other in neighbors(start):
            if visited[start] & (1 << direction):
                continue
            mark(start, other, direction)
            if junctions[start] and junctions[start] == junctions[other]:
                continue
            path = [start, other]
            while degree[path[-1]] == 2 and path[-1] != start:
                options = [(i, q) for i, q in neighbors(path[-1]) if q != path[-2]]
                if len(options) != 1:
                    raise RuntimeError('骨架邻接和度数不一致')
                direction, nxt = options[0]
                if visited[path[-1]] & (1 << direction):
                    break
                mark(path[-1], nxt, direction)
                path.append(nxt)
            seen_paths += 1
            source_points += len(path)
            if len(output) >= cap or remaining < 2:
                continue
            indices = np.asarray(path, dtype=np.int64)
            physical = _mm(indices + origin, affine)
            arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(physical, axis=0), axis=1))]
            # 按弧长抽样，保留两端；完整路径长度用未抽样骨架测量。
            count = min(len(path), remaining, 32)
            chosen = np.unique(np.r_[0, np.searchsorted(arc, np.linspace(0, arc[-1], count)), len(path)-1])
            chosen = chosen[:count-1].tolist() + [len(path)-1] if len(chosen) > count else chosen.tolist()
            sample = indices[chosen]
            radii = distance[tuple(sample.T)]
            valid_radii, censored = _radius(sample+origin, radii, shape, spacing)
            output.append(dict(id=f'{name}-centerline-{len(output)}', structure=name,
                points_mm=physical[chosen].tolist(), radius_mm=valid_radii,
                radius_estimate_mm=radii.tolist(), radius_fov_censored=censored,
                length_mm=float(arc[-1]), skeleton_voxels=len(path),
                closed=path[0] == path[-1], visible=None, score=None,
                sampling='arc_length_subsample', sampling_decimated=len(chosen) < len(path),
                method='26_neighbor_skeleton_chain', status='measured_geometry'))
            remaining -= len(chosen)
    return output, seen_paths, source_points, point_cap - remaining


def _vessel(seg, label, low, high, affine, spacing, cap, point_cap):
    name = LABELS[label]
    lo, hi = np.maximum(low-1, 0), np.minimum(high+1, seg.shape)
    shape = hi - lo + 2
    # EDT、骨架、分叉标签和遍历标记均按裁剪体积计入保守预留。
    required = int(np.prod(shape))*48 + MAX_NODES*256 + 16*1024**2
    _reserve(required)
    box = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    part = seg[box]
    contacts, total_contacts = _contacts(part, lo, label, affine, spacing, min(cap, 5))
    mask = np.pad(part == label, 1)
    origin = lo - 1
    skeleton = skeletonize(mask).astype(bool)
    node_count = int(np.count_nonzero(skeleton))
    if node_count > MAX_NODES:
        raise MemoryError(f'{name} 骨架 {node_count} 个节点超过上限 {MAX_NODES}')
    distance = ndimage.distance_transform_edt(mask, sampling=spacing)
    degree = ndimage.convolve(skeleton.astype(np.uint8), np.ones((3, 3, 3), np.uint8),
                              mode='constant', cval=0)
    degree[skeleton] -= 1
    junctions, junction_count = ndimage.label(skeleton & (degree >= 3), np.ones((3, 3, 3)))
    endpoints = np.argwhere(skeleton & (degree == 1))
    isolated = int(np.count_nonzero(skeleton & (degree == 0)))
    components = int(ndimage.label(mask, np.ones((3, 3, 3)))[1])
    remaining = cap - len(contacts)
    endpoint_cap = min(len(endpoints), remaining//3)
    endpoint_records = []
    for i, point in enumerate(endpoints[:endpoint_cap]):
        radius = float(distance[tuple(point)])
        values, censored = _radius((point+origin)[None], np.array([radius]), seg.shape, spacing)
        endpoint_records.append(dict(id=f'{name}-endpoint-{i}', structure=name,
            position_mm=_mm(point+origin, affine).tolist(), radius_mm=values[0],
            radius_estimate_mm=radius, fov_censored=censored[0],
            anatomical_termination_verified=False, visible=None, status='candidate'))
    remaining -= len(endpoint_records)
    junction_cap = min(junction_count, remaining//2)
    junction_records = []
    for i, region in enumerate(ndimage.find_objects(junctions)[:junction_cap], 1):
        points = np.argwhere(junctions[region] == i) + [s.start for s in region]
        center = points.mean(axis=0)
        representative = points[np.argmin(np.sum(((points-center)*spacing)**2, axis=1))]
        radius = float(distance[tuple(representative)])
        values, censored = _radius((representative+origin)[None], np.array([radius]), seg.shape, spacing)
        junction_records.append(dict(id=f'{name}-junction-{i}', structure=name,
            position_mm=_mm(representative+origin, affine).tolist(), radius_mm=values[0],
            radius_estimate_mm=radius, fov_censored=censored[0], skeleton_voxels=len(points),
            anatomical_bifurcation_verified=False, visible=None, status='candidate'))
    remaining -= len(junction_records)
    branches, path_count, source_points, used_points = _paths(skeleton, degree, junctions, remaining,
        point_cap, origin, affine, distance, seg.shape, spacing, name)
    touched = bool(np.any(low == 0) or np.any(high == seg.shape))
    summary = dict(structure=name, status='measured_geometry' if node_count else 'skeleton_unavailable',
        mask_components_26=components, skeleton_voxels=node_count, isolated_skeleton_voxels=isolated,
        endpoint_candidates=int(len(endpoints)), junction_candidate_clusters=int(junction_count),
        centerline_chains=path_count, contact_candidates=total_contacts, touches_input_boundary=touched,
        emitted_centerline_points=used_points, centerline_source_points=source_points,
        omitted_centerline_points=source_points-used_points,
        omitted_records=dict(endpoints=len(endpoints)-len(endpoint_records),
            junctions=junction_count-len(junction_records), branches=path_count-len(branches),
            contacts=total_contacts-len(contacts)),
        workspace_reservation_bytes=required)
    return summary, branches, endpoint_records, junction_records, contacts


def build_evidence(seg, affine, case_id, *, limit=128):
    """原生八类 ZYX 硬分割；affine 将体素中心索引直接映射到局部毫米。

    limit 同时限制所有证据记录总数及中心线采样点总数，AO/PA 各分一半。
    半径为预测掩膜的 EDT 内切球估计；输入边界可能截断时 radius_mm 为 None。
    """
    if not isinstance(seg, np.ndarray) or seg.ndim != 3 or not all(seg.shape):
        raise ValueError('seg 必须为非空三维 NumPy ZYX 数组')
    if seg.dtype.kind not in 'iu' or seg.min() < 0 or seg.max() > 7:
        raise ValueError('seg 必须遵循 background/LV/RV/LA/RA/Myo/AO/PA 原生整数顺序')
    if not isinstance(case_id, str) or not case_id:
        raise ValueError('case_id 必须为非空字符串')
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 4096:
        raise ValueError('limit 必须为1至4096的整数')
    affine = np.asarray(affine, dtype=np.float64)
    if affine.shape != (4, 4) or not np.isfinite(affine).all() or not np.allclose(
            affine[3], (0, 0, 0, 1), rtol=0, atol=1e-10):
        raise ValueError('需要有限的4×4 ZYX→author_local_mm 仿射')
    basis = affine[:3, :3]
    spacing = np.linalg.norm(basis, axis=0)
    if not np.isfinite(spacing).all() or np.any(spacing <= 0) or not np.allclose((basis/spacing).T @ (basis/spacing),
                                             np.eye(3), atol=1e-6, rtol=0):
        raise ValueError('EDT毫米半径要求非退化正交轴，当前仿射含剪切或退化')
    corners = np.asarray(tuple(product(*((0, n-1) for n in seg.shape))), dtype=np.float64)
    if not np.isfinite(_mm(corners, affine)).all():
        raise ValueError('工作网格的局部毫米坐标超出有限数值范围')
    _reserve(int(np.prod(seg.shape[1:]))*24 + 16*1024**2)
    counts, low, high = _inventory(seg)
    evidence = dict(case_id=case_id, evidence_schema=SCHEMA,
        source='final_native_segmentation', space='author_local_mm', units='mm',
        coordinates=dict(array_axes='ZYX', affine=affine.tolist(), voxel_reference='center_index',
            patient_ras_verified=False, physical_registration_verified=False),
        shape_zyx=list(seg.shape), label_ids={name: i for i, name in enumerate(LABELS)},
        predicted_voxels={name: int(n) for name, n in zip(LABELS, counts)},
        branches=[], endpoints=[], junctions=[], connection_candidates=[], vessels=[],
        limits=dict(max_records=limit, max_centerline_points=limit, max_skeleton_nodes_per_vessel=MAX_NODES,
                    max_workspace_bytes=MAX_WORKSPACE),
        diagnosis=dict(status='insufficient_evidence', independent_receiver_identity=False,
            image_visibility_verified=False, negative_coverage_verified=False,
            reason='final_hard_segmentation_geometry_only'),
        unassessed_structures=['PV', 'SVC', 'IVC'],
        limitations=['mask_contact_does_not_verify_connection', 'skeleton_junctions_are_candidates',
            'missing_prediction_does_not_establish_anatomical_absence',
            'radii_are_discrete_mask_edt_estimates', 'no_independent_diagnostic_reference'])
    for i, label in enumerate((6, 7)):
        if counts[label] == 0:
            evidence['vessels'].append(dict(structure=LABELS[label], status='prediction_empty',
                anatomical_absence_verified=False))
            continue
        cap = (limit+1)//2 if i == 0 else limit//2
        summary, branches, endpoints, junctions, contacts = _vessel(
            seg, label, low[i], high[i], affine, spacing, cap, cap)
        evidence['vessels'].append(summary)
        for key, records in zip(('branches', 'endpoints', 'junctions', 'connection_candidates'),
                                (branches, endpoints, junctions, contacts)):
            evidence[key].extend(records)
    evidence['truncated'] = any(any(v.get('omitted_records', {}).values()) or
        v.get('omitted_centerline_points', 0) > 0 for v in evidence['vessels'])
    return evidence
