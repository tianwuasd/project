# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 几何测量与可评价性
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from .volume import CaseVolume


def contact(vol: CaseVolume, struct_a: str, struct_b: str):
    if struct_a == struct_b:
        raise ValueError("接触测量需要两个不同结构")
    if any(s not in vol.names or vol.boxes[vol.names[s] - 1] is None for s in (struct_a, struct_b)):
        return {"state": "unevaluable", "scope": "mask_adjacency", "pair": [struct_a, struct_b],
                "contact_faces": None, "contact_area_mm2": None, "center_vox": None,
                "diagnosis_state": "unevaluable", "reason": "结构不在字典中或掩膜未识别", **vol.metadata()}
    box_a, box_b = [vol.boxes[vol.names[s] - 1] for s in (struct_a, struct_b)]
    box = tuple(slice(max(0, min(a.start, b.start) - 1), min(vol.label.shape[i], max(a.stop, b.stop) + 1))
                for i, (a, b) in enumerate(zip(box_a, box_b)))
    label = vol.label[box]
    total, weighted, area = 0, np.zeros(3), 0.0
    for axis in range(3):
        before = [slice(None)] * 3
        after = [slice(None)] * 3
        before[axis], after[axis] = slice(None, -1), slice(1, None)
        left, right = label[tuple(before)], label[tuple(after)]
        faces = ((left == vol.names[struct_a]) & (right == vol.names[struct_b])) | ((left == vol.names[struct_b]) & (right == vol.names[struct_a]))
        count = int(faces.sum())
        total += count
        if count:
            center = np.asarray(ndimage.center_of_mass(faces)) + [s.start for s in box]
            center[axis] += 0.5
            weighted += center * count
        if vol.matrix is not None:
            axes = [x for x in range(3) if x != axis]
            area += count * np.linalg.norm(np.cross(vol.matrix[:3, axes[0]], vol.matrix[:3, axes[1]]))
    center = weighted / total if total else None
    relative_z = None if center is None else float((center[2] - vol.bbox[2].start) / max(1, vol.bbox[2].stop - vol.bbox[2].start))
    return {"state": "supported" if total else "refuted", "scope": "mask_adjacency",
            "pair": [struct_a, struct_b], "contact_faces": total,
            "contact_area_mm2": None if vol.matrix is None else float(area),
            "center_vox": None if center is None else center.tolist(),
            "center_mm": None if center is None else vol.coordinates(center),
            "key_slices_xyz": None if center is None else np.rint(center).astype(int).tolist(),
            "relative_z_in_heart": relative_z,
            "diagnosis_state": "unknown", "reason": "体素邻接结果；交通管腔及疾病仍需原图与开口核查", **vol.metadata()}


def components(vol: CaseVolume, structure: str, min_voxels: int = 1):
    if min_voxels < 1:
        raise ValueError("最小分量体素数必须为正数")
    box = vol.boxes[vol.names[structure] - 1] if structure in vol.names else None
    if box is None:
        return {"state": "unevaluable", "structure": structure, "reason": "结构未识别", **vol.metadata()}
    labels, count = ndimage.label(vol.label[box] == vol.names[structure])
    sizes = np.bincount(labels.ravel())[1:]
    return {"state": "supported", "scope": "mask_components_6_connectivity", "structure": structure,
            "components": int((sizes >= min_voxels).sum()), "sizes_voxels": sizes[sizes >= min_voxels].tolist(),
            "excluded_small_components": int((sizes < min_voxels).sum()), "diagnosis_state": "unknown", **vol.metadata()}


def centerline(vol: CaseVolume, structure: str, start_vox: list[float], end_vox: list[float]):
    box = vol.boxes[vol.names[structure] - 1] if structure in vol.names else None
    if box is None:
        return {"state": "unevaluable", "reason": "结构未识别", **vol.metadata()}
    mask = vol.label[box] == vol.names[structure]
    if mask.size > 8_000_000:
        raise ValueError("中心线局部区域超过800万体素；需要缩小输入区域")
    vol.resources.check(mask.size * 40)
    points = np.column_stack(np.nonzero(skeletonize(mask))).astype(float)
    if not len(points):
        return {"state": "unevaluable", "reason": "未获得可追踪骨架", **vol.metadata()}
    offset = np.asarray([s.start for s in box])
    tree = cKDTree(points)
    endpoints = []
    for point in (start_vox, end_vox):
        distance, index = tree.query(np.asarray(point) - offset)
        if distance > 3:
            raise ValueError("指定端点距离骨架超过3体素")
        endpoints.append(index)
    edges = tree.query_pairs(np.sqrt(3) + 1e-6, output_type="ndarray")
    difference = points[edges[:, 0]] - points[edges[:, 1]]
    distance = np.linalg.norm(difference if vol.matrix is None else difference @ vol.matrix[:3, :3].T, axis=1)
    graph = sparse.csr_matrix((np.r_[distance, distance], (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])), shape=(len(points), len(points)))
    distances, predecessors = dijkstra(graph, indices=endpoints[0], return_predecessors=True)
    if not np.isfinite(distances[endpoints[1]]):
        return {"state": "unknown", "reason": "指定骨架端点未连通；不能据此判定闭锁或中断", **vol.metadata()}
    indices = [endpoints[1]]
    while indices[-1] != endpoints[0]:
        indices.append(int(predecessors[indices[-1]]))
    path = points[indices[::-1]] + offset
    return {"state": "supported", "scope": "mask_skeleton_path", "structure": structure,
            "path_vox": path.tolist(), "path_mm": None if vol.matrix is None else vol.coordinates(path),
            "length": float(distances[endpoints[1]]), "length_unit": "voxel" if vol.matrix is None else "mm",
            "diagnosis_state": "unknown", **vol.metadata()}


def orthogonal_section(vol: CaseVolume, structure: str, center_vox: list[float], tangent_vox: list[float], radius_mm: float = 20, step_mm: float = 0.5):
    if vol.matrix is None:
        return {"state": "unevaluable", "reason": "缺少可信毫米坐标", **vol.metadata()}
    if radius_mm <= 0 or step_mm <= 0 or radius_mm / step_mm > 256:
        raise ValueError("截面半径/步长无效或超过512像素")
    direction = vol.matrix[:3, :3] @ np.asarray(tangent_vox)
    if np.linalg.norm(direction) == 0:
        raise ValueError("切向量不能为零")
    direction /= np.linalg.norm(direction)
    basis = np.eye(3)[np.argmin(np.abs(direction))]
    u = np.cross(direction, basis)
    u /= np.linalg.norm(u)
    v = np.cross(direction, u)
    positions = np.arange(-radius_mm, radius_mm + step_mm / 2, step_mm)
    x, y = np.meshgrid(positions, positions, indexing="ij")
    world = np.asarray(vol.coordinates(center_vox))[:, None, None] + u[:, None, None] * x + v[:, None, None] * y
    coords = nib_inverse(vol, world)
    if any(coords[i].min() < 0 or coords[i].max() > vol.label.shape[i] - 1 for i in range(3)):
        return {"state": "unevaluable", "reason": "截面区域超出扫描范围", **vol.metadata()}
    plane = ndimage.map_coordinates(vol.label, coords, order=0, mode="constant", cval=0)
    mask = plane == vol.names[structure]
    labels, _ = ndimage.label(mask)
    mid = len(positions) // 2
    label_id = labels[mid, mid]
    if label_id == 0:
        return {"state": "unevaluable", "reason": "截面中心未落入目标管腔", **vol.metadata()}
    region = labels == label_id
    if region[0].any() or region[-1].any() or region[:, 0].any() or region[:, -1].any():
        return {"state": "unevaluable", "reason": "管腔超出截面范围", **vol.metadata()}
    area = float(region.sum() * step_mm**2)
    return {"state": "supported", "scope": "mask_orthogonal_section", "structure": structure,
            "center_vox": center_vox, "center_mm": vol.coordinates(center_vox), "tangent_vox": tangent_vox,
            "area_mm2": area, "equivalent_diameter_mm": float(2 * np.sqrt(area / np.pi)),
            "sampling_step_mm": step_mm, "diagnosis_state": "unknown", **vol.metadata()}


def nib_inverse(vol, world):
    inverse = np.linalg.inv(vol.matrix)
    return np.einsum("ij,j...->i...", inverse[:3, :3], world) + inverse[:3, 3, None, None]


def measure_chamber_balance(vol: CaseVolume):
    from .rules.primitives import chamber_balance
    return chamber_balance(vol)


def measure_outflow_topology(vol: CaseVolume, pa_path_vox: list[list[float]] | None = None, root_bbox_vox: list[list[int]] | None = None, landmark_source: str = "", ao_path_vox: list[list[float]] | None = None, pa_reference_range: list[int] | None = None):
    from .rules.primitives import outflow_topology
    return outflow_topology(vol, pa_path_vox, root_bbox_vox, landmark_source, ao_path_vox, pa_reference_range)


def analyze_aortic_arch(vol: CaseVolume, path_vox: list[list[float]] | None = None, arch_range: list[int] | None = None,
        isthmus_range: list[int] | None = None, reference_range: list[int] | None = None, arch_apex_vox: list[float] | None = None,
        midline_ras_x: float | None = None, interruption_endpoints: list[list[float]] | None = None, landmark_source: str = "", min_voxels: int | None = None):
    from .rules.primitives import aortic_arch
    return aortic_arch(vol, path_vox, arch_range, isthmus_range, reference_range, arch_apex_vox, midline_ras_x, interruption_endpoints, landmark_source, min_voxels)


def count_superior_venous_trunks(vol: CaseVolume, upper_fraction: float | None = None, min_voxels: int | None = None):
    from .rules.primitives import superior_trunks
    return superior_trunks(vol, upper_fraction, min_voxels)


def coronary_root_check(vol: CaseVolume, origin_vox: dict[str, list[float]] | None = None, sinus_identity: dict[str, str] | None = None,
        proximal_course: dict[str, str] | None = None, observation_source: str = "", evidence_ids: list[str] | None = None):
    from .rules.primitives import coronary_root
    return coronary_root(vol, origin_vox, sinus_identity, proximal_course, observation_source, evidence_ids)
