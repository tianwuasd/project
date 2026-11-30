# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 有界、共用缓存的三维几何原语
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


def structure_mask(vol, name):
    box = vol.boxes[vol.names[name] - 1] if name in vol.names else None
    return (None, None) if box is None else (vol.label[box] == vol.names[name], box)


def pair_contact(vol, a, b):
    from ..geometry import contact
    return vol.cached("inspect_interface_contact", {"struct_a": a, "struct_b": b}, lambda: contact(vol, a, b))[0]


def surface_area(vol, name):
    mask, _ = structure_mask(vol, name)
    if mask is None or vol.spacing is None:
        return None
    padded = np.pad(mask, 1)
    return float(sum(np.count_nonzero(np.diff(padded.astype(np.int8), axis=axis)) * np.prod(np.delete(vol.spacing, axis)) for axis in range(3)))


def surface_distance(vol, a, b):
    if vol.spacing is None:
        return None
    points = []
    for name in (a, b):
        mask, box = structure_mask(vol, name)
        if mask is None:
            return None
        vol.resources.check(mask.size * 4)
        edge = mask & ~ndimage.binary_erosion(mask)
        native = np.column_stack(np.nonzero(edge)) + [s.start for s in box]
        points.append(np.asarray(vol.coordinates(native)))
    return float(cKDTree(points[0]).query(points[1])[0].min())


def diameter_curve(vol, structure, path):
    from ..geometry import orthogonal_section
    if not path:
        return {"state": "unknown", "reason": "需要已定位的中心路径", "samples": []}
    points = np.asarray(path, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not 3 <= len(points) <= 128 or not np.isfinite(points).all():
        raise ValueError("管径路径需要3至128个有限体素坐标")
    if any((points[:, axis] < 0).any() or (points[:, axis] >= vol.ct.shape[axis]).any() for axis in range(3)):
        raise ValueError("管径路径越界")
    if (np.linalg.norm(np.diff(points, axis=0), axis=1) == 0).any():
        raise ValueError("管径路径存在重复点")
    tangents = np.gradient(points, axis=0)
    lengths = np.linalg.norm(np.diff(points, axis=0) * (vol.spacing if vol.spacing is not None else 1), axis=1)
    samples = []
    for index, (point, tangent) in enumerate(zip(points, tangents)):
        vol.resources.check()
        section = orthogonal_section(vol, structure, point.tolist(), tangent.tolist())
        samples.append({"path_index": index, "distance": float(lengths[:index].sum()), **section})
    return {"state": "supported" if all(row["state"] == "supported" for row in samples) else "unknown",
        "length_unit": "mm" if vol.spacing is not None else "voxel", "samples": samples}


def chamber_balance(vol):
    counts = {name: row["voxel_count"] for name, row in vol.profile()["structures"].items()}
    contacts = {a + "-" + b: pair_contact(vol, a, b) for a, b in (("LA", "RA"), ("LA", "LV"), ("LA", "RV"), ("RA", "LV"), ("RA", "RV"))}
    areas = {name: surface_area(vol, name) for name in ("LA", "RA")}
    smaller = min(areas.values()) if all(value is not None for value in areas.values()) else None
    maximum = max(counts["LV"], counts["RV"])
    return {"tool": "measure_chamber_balance", "state": "supported", "scope": "mask_geometry_proxy",
        "ventricular_balance": min(counts["LV"], counts["RV"]) / maximum if maximum else None,
        "dominant_ventricle": "LV" if counts["LV"] >= counts["RV"] else "RV",
        "atrial_surface_mm2": areas, "la_ra_smaller_surface_ratio": contacts["LA-RA"]["contact_area_mm2"] / smaller if smaller else None,
        "contacts": contacts, **vol.metadata()}


def outflow_topology(vol, pa_path_vox=None, root_bbox_vox=None, landmark_source="", ao_path_vox=None, pa_reference_range=None):
    if (pa_path_vox or ao_path_vox) and not landmark_source.strip():
        raise ValueError("血管路径需要实际定位来源")
    pairs = (("LV", "AO"), ("RV", "AO"), ("RV", "PA"), ("LV", "PA"))
    contacts = {a + "-" + b: pair_contact(vol, a, b) for a, b in pairs}
    fractions = {}
    for artery in ("AO", "PA"):
        lv, rv = [contacts[v + "-" + artery]["contact_area_mm2"] for v in ("LV", "RV")]
        fractions[artery] = rv / (lv + rv) if lv is not None and rv is not None and lv + rv else None
    root = {"state": "unknown", "reason": "需要带来源的近端根部区域"}
    if root_bbox_vox is not None:
        if not landmark_source.strip() or len(root_bbox_vox) != 3 or any(not 0 <= a < b <= vol.ct.shape[i] for i, (a, b) in enumerate(root_bbox_vox)):
            raise ValueError("根部区域需要有效边界及定位来源")
        region = tuple(slice(a, b) for a, b in root_bbox_vox)
        union = np.isin(vol.label[region], [vol.names["AO"], vol.names["PA"]])
        _, count = ndimage.label(union)
        cropped_pair = pair_contact(vol, "AO", "PA")
        local = vol.label[region]
        fused_faces = 0
        for axis in range(3):
            before, after = [slice(None)] * 3, [slice(None)] * 3
            before[axis], after[axis] = slice(None, -1), slice(1, None)
            a, b = local[tuple(before)], local[tuple(after)]
            fused_faces += int((((a == vol.names["AO"]) & (b == vol.names["PA"])) | ((a == vol.names["PA"]) & (b == vol.names["AO"]))).sum())
        root = {"state": "supported", "components": int(count), "direct_fusion_faces": fused_faces,
            "bbox_vox": root_bbox_vox, "landmark_source": landmark_source, "whole_ao_pa_contact": cropped_pair}
    pa_curve = diameter_curve(vol, "PA", pa_path_vox)
    if pa_reference_range is not None and (len(pa_reference_range) != 2 or not 0 <= pa_reference_range[0] < pa_reference_range[1] <= len(pa_curve["samples"])):
        raise ValueError("PA参考段索引范围无效")
    return {"tool": "measure_outflow_topology", "state": "supported", "scope": "mask_geometry_proxy", "contacts": contacts,
        "rv_support_fraction": fractions, "ao_pa_surface_distance_mm": surface_distance(vol, "AO", "PA"),
        "rv_pa_surface_distance_mm": surface_distance(vol, "RV", "PA"), "distance_method": "voxel_surface_centers",
        "pa_diameter_curve": pa_curve, "ao_diameter_curve": diameter_curve(vol, "AO", ao_path_vox),
        "pa_reference_range": pa_reference_range, "landmark_source": landmark_source, "proximal_root": root, **vol.metadata()}


def component_records(vol, name, min_voxels, upper_fraction=None):
    mask, box = structure_mask(vol, name)
    if mask is None:
        return []
    vol.resources.check(mask.size * 6)
    if upper_fraction is not None:
        threshold = vol.bbox[2].start + upper_fraction * (vol.bbox[2].stop - vol.bbox[2].start)
        mask[:, :, :max(0, min(mask.shape[2], int(np.ceil(threshold)) - box[2].start))] = False
    labels, _ = ndimage.label(mask)
    sizes = np.bincount(labels.ravel())
    boxes = ndimage.find_objects(labels)
    rows = []
    for lid, size in enumerate(sizes[1:], 1):
        if size < min_voxels:
            continue
        sub = boxes[lid - 1]
        offset = [box[i].start + sub[i].start for i in range(3)]
        center = np.asarray(ndimage.center_of_mass(labels[sub] == lid)) + offset
        bounds = [[box[i].start + sub[i].start, box[i].start + sub[i].stop] for i in range(3)]
        rows.append({"voxels": int(size), "center_vox": center.tolist(), "center_mm": vol.coordinates(center), "bbox_vox": bounds,
            "touches_scan_boundary": any(a == 0 or b == vol.ct.shape[i] for i, (a, b) in enumerate(bounds))})
    return sorted(rows, key=lambda row: row["voxels"], reverse=True)


def aortic_arch(vol, path_vox=None, arch_range=None, isthmus_range=None, reference_range=None,
                arch_apex_vox=None, midline_ras_x=None, interruption_endpoints=None, landmark_source="", min_voxels=None):
    if min_voxels is None:
        from .registry import load_thresholds
        min_voxels = load_thresholds()["min_component_voxels"]
    if min_voxels < 1:
        raise ValueError("分量阈值必须为正数")
    supplied = any(value is not None for value in (path_vox, arch_range, isthmus_range, reference_range, arch_apex_vox, midline_ras_x, interruption_endpoints))
    if supplied and not landmark_source.strip():
        raise ValueError("弓段与中线定位需要来源")
    curve = diameter_curve(vol, "AO", path_vox)
    for region in (arch_range, isthmus_range, reference_range):
        if region is not None and (len(region) != 2 or not 0 <= region[0] < region[1] <= len(curve["samples"])):
            raise ValueError("弓段索引范围无效")
    right = None
    if arch_apex_vox is not None:
        if len(arch_apex_vox) != 3 or any(not np.isfinite(v) or v < 0 or v >= vol.ct.shape[i] for i, v in enumerate(arch_apex_vox)):
            raise ValueError("弓顶坐标无效")
        if vol.calibration["patient_orientation_verified"] and midline_ras_x is not None:
            right = vol.coordinates(arch_apex_vox)[0] - midline_ras_x
    if interruption_endpoints is not None and (len(interruption_endpoints) != 2 or any(len(p) != 3 or any(not np.isfinite(v) or v < 0 or v >= vol.ct.shape[i] for i, v in enumerate(p)) for p in interruption_endpoints)):
        raise ValueError("断裂端需要两个有效体素坐标")
    return {"tool": "analyze_aortic_arch", "state": "supported", "scope": "mask_geometry_proxy",
        "components": component_records(vol, "AO", min_voxels), "diameter_curve": curve,
        "arch_range": arch_range, "isthmus_range": isthmus_range, "reference_range": reference_range,
        "arch_apex_vox": arch_apex_vox, "right_offset_mm": right, "interruption_endpoints": interruption_endpoints,
        "landmark_source": landmark_source, **vol.metadata()}


def superior_trunks(vol, upper_fraction=None, min_voxels=None):
    from .registry import load_thresholds
    thresholds = load_thresholds()
    upper_fraction = thresholds["svc_upper_fraction"] if upper_fraction is None else upper_fraction
    min_voxels = thresholds["min_component_voxels"] if min_voxels is None else min_voxels
    if not 0 <= upper_fraction < 1 or min_voxels < 1:
        raise ValueError("上部比例或分量阈值无效")
    if "SVC" not in vol.names:
        return {"tool": "count_superior_venous_trunks", "state": "unevaluable", "reason": "缺少SVC结构掩膜", "trunks": [], **vol.metadata()}
    trunks = component_records(vol, "SVC", min_voxels, upper_fraction)
    contacts = {"SVC-" + name: pair_contact(vol, "SVC", name) for name in ("RA", "LA", "PV") if name in vol.names}
    return {"tool": "count_superior_venous_trunks", "state": "supported", "trunks": trunks, "contacts": contacts,
        "upper_fraction": upper_fraction, "axis_basis": "native_array_z", "vertical_pv_exclusion_verified": False,
        "receptor_assignment_per_trunk_verified": False, **vol.metadata()}


def coronary_root(vol, origin_vox=None, sinus_identity=None, proximal_course=None, observation_source="", evidence_ids=None):
    import nibabel as nib
    origins, sinuses, courses = origin_vox or {}, sinus_identity or {}, proximal_course or {}
    if set(origins) - {"LCA", "RCA"} or set(sinuses) - origins.keys() or set(courses) - origins.keys():
        raise ValueError("冠脉观察仅接受LCA/RCA及对应起点")
    if origins and (not observation_source.strip() or not evidence_ids):
        raise ValueError("冠脉观察需要来源和真实原图EV")
    for name, point in origins.items():
        if len(point) != 3 or any(not np.isfinite(v) or not 0 <= v < vol.ct.shape[i] for i, v in enumerate(point)):
            raise ValueError("冠脉起点越界")
        if sinuses.get(name) not in {"left", "right", "noncoronary", "unknown"} or courses.get(name) not in {"interarterial", "retroaortic", "prepulmonic", "septal", "unknown"}:
            raise ValueError("起源窦或走行类别无效")
    counts = {}
    if vol.case.coronary_mask is not None:
        source = nib.load(vol.case.coronary_mask)
        original = nib.load(vol.case.image)
        if source.shape != vol.source_shape or not np.allclose(source.affine, original.affine):
            raise ValueError("冠脉掩膜与原CT网格不一致")
        region = tuple(slice(start, stop) for start, stop in vol.case.roi_vox) if vol.case.roi_vox else (slice(None),) * 3
        vol.resources.check(vol.ct.size * source.get_data_dtype().itemsize)
        mask = np.asanyarray(source.dataobj[region])
        if not np.issubdtype(mask.dtype, np.integer):
            raise ValueError("冠脉掩膜需要整数类型")
        counts = {name: int(np.count_nonzero(mask == label)) for name, label in vol.case.coronary_labels.items()}
    state = "supported" if origins else "unknown" if counts else "unevaluable"
    return {"tool": "coronary_root_check", "state": state, "reason": "冠脉起源与近段走行需专项掩膜或实际高分辨原图观察",
        "coronary_counts": counts, "coronary_mask_source": vol.case.coronary_mask_source,
        "origins_vox": origins, "sinus_identity": sinuses, "proximal_course": courses,
        "observation_source": observation_source, "source_evidence_ids": evidence_ids or [],
        "wall_intramural_confirmation": "壁内段需专项影像或手术核实", **vol.metadata()}
