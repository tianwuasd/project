# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 默认四项高层观察工具
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .geometry import contact, components, orthogonal_section
from .rendering import get_volume_overview, render_local_zoom_strip, render_slice_view
from .rules.primitives import chamber_balance, outflow_topology, aortic_arch, superior_trunks, coronary_root, structure_mask
from .rules.registry import load_thresholds


def strip_images(value):
    if isinstance(value, dict):
        return {key: strip_images(item) for key, item in value.items() if key != "image_base64"}
    if isinstance(value, list):
        return [strip_images(item) for item in value]
    return value


def atom(vol, name, arguments, compute):
    if name == "inspect_interface_contact":
        a, b = canonical_pair(arguments["struct_a"], arguments["struct_b"])
        arguments = {"struct_a": a, "struct_b": b}
    return vol.cached(name, arguments, compute)[0]


def canonical_pair(a, b):
    order = {name: index for index, name in enumerate(("PV", "LV", "RV", "LA", "RA", "AO", "PA", "SVC", "IVC", "Myo"))}
    return tuple(sorted((a, b), key=lambda name: (order.get(name, 100), name)))


def result(vol, tool, summary, observations, images, center=None, status="supported", **metrics):
    return {"evidence_id": None, "tool": tool, "status": status, "summary": summary,
        "metrics": {"observations": [{"tool": row["tool"], "result": strip_images(row)} for row in observations],
            "geometry": vol.metadata(), **metrics},
        "coords_mm": None if center is None else vol.coordinates(center),
        "key_slices_xyz": None if center is None else np.rint(center).astype(int).tolist(),
        "images": images, "budget_remaining": None}


def look_whole_heart(vol):
    t = load_thresholds()
    overview = atom(vol, "get_volume_overview", {}, lambda: get_volume_overview(vol))
    observations = [overview]
    hints = []
    for a, b in (("LV", "RV"), ("LA", "RA"), ("AO", "PA"), ("PV", "LA"), ("PV", "RA"), ("PV", "SVC"), ("PV", "IVC")):
        if a not in vol.names or b not in vol.names:
            continue
        value = atom(vol, "inspect_interface_contact", {"struct_a": a, "struct_b": b}, lambda a=a, b=b: contact(vol, a, b))
        observations.append({"tool": "inspect_interface_contact", **value})
        if value.get("contact_faces") and (a, b) != ("PV", "LA"):
            hints.append({"priority": value.get("contact_area_mm2") or value["contact_faces"], "tool": "check_connection",
                "arguments": {"struct_a": a, "struct_b": b}, "reason": f"{a}-{b}存在掩膜接触，核查原图开口与连续路径"})
    for name, function in (("measure_chamber_balance", chamber_balance), ("measure_outflow_topology", outflow_topology),
            ("analyze_aortic_arch", aortic_arch), ("count_superior_venous_trunks", superior_trunks), ("coronary_root_check", coronary_root)):
        value = atom(vol, name, {}, lambda function=function: function(vol))
        observations.append({"tool": name, **value})
        if name == "measure_outflow_topology":
            for pair, measure in value["contacts"].items():
                if measure.get("contact_faces"):
                    a, b = pair.split("-")
                    hints.append({"priority": measure.get("contact_area_mm2") or measure["contact_faces"], "tool": "check_connection", "arguments": {"struct_a": a, "struct_b": b}, "reason": "核实心室—大动脉起源与瓣环附近连续性"})
    for structure in ("AO", "PA"):
        if vol.profile()["structures"][structure]["present"]:
            hints.append({"priority": 0, "tool": "check_vessel", "arguments": {"structure": structure}, "reason": "核查血管连续性与管径变化"})
    hints.sort(key=lambda row: row["priority"], reverse=True)
    return result(vol, "look_whole_heart", f"全心概览完成，{len(hints)}项待核查线索；间距与窗口来源随测量保留", observations, overview["views"],
        overview["center_slices_xyz"], profile=vol.profile(), hints=hints, thresholds_version=t["thresholds_version"])


def closest_pair(vol, a, b):
    points = []
    for name in (a, b):
        mask, box = structure_mask(vol, name)
        if mask is None:
            return None
        vol.resources.check(mask.size * 8)
        edge = mask & ~ndimage.binary_erosion(mask)
        points.append(np.column_stack(np.nonzero(edge)) + [s.start for s in box])
    coordinates = [np.asarray(vol.coordinates(p)) if vol.spacing is not None else p for p in points]
    distances, indices = cKDTree(coordinates[0]).query(coordinates[1])
    index = int(np.argmin(distances))
    return {"points_vox": [points[0][indices[index]].tolist(), points[1][index].tolist()], "distance": float(distances[index]),
        "unit": "mm" if vol.spacing is not None else "voxel", "method": "surface_voxel_centers"}


def discontinuity_center(vol, structure, min_voxels):
    mask, box = structure_mask(vol, structure)
    if mask is None:
        return None
    vol.resources.check(mask.size * 16)
    labels, _ = ndimage.label(mask)
    sizes = np.bincount(labels.ravel()); sizes[0] = 0
    selected = sorted((i for i in range(1, len(sizes)) if sizes[i] >= min_voxels), key=lambda i: sizes[i], reverse=True)[:2]
    if len(selected) < 2:
        return None
    points = []
    for lid in selected:
        region = labels == lid
        edge = region & ~ndimage.binary_erosion(region)
        points.append(np.column_stack(np.nonzero(edge)) + [s.start for s in box])
    metric = [np.asarray(vol.coordinates(p)) if vol.spacing is not None else p for p in points]
    distance, index = cKDTree(metric[0]).query(metric[1])
    closest = int(np.argmin(distance))
    return ((points[0][index[closest]] + points[1][closest]) / 2).tolist()


def check_connection(vol, struct_a: str, struct_b: str):
    value = atom(vol, "inspect_interface_contact", {"struct_a": struct_a, "struct_b": struct_b}, lambda: contact(vol, struct_a, struct_b))
    observations, images = [{"tool": "inspect_interface_contact", **value}], []
    center = value.get("center_vox")
    nearest = None
    if center is not None:
        zoom = render_local_zoom_strip(vol, center, struct_a, struct_b)
        observations.append(zoom); images.append(zoom)
    elif value.get("contact_faces") == 0:
        nearest = closest_pair(vol, struct_a, struct_b)
        if nearest:
            center = np.mean(nearest["points_vox"], axis=0).tolist()
            for point in nearest["points_vox"]:
                images.append(render_slice_view(vol, "axial", round(point[2]), overlay=True))
    return result(vol, "check_connection", f"{struct_a}-{struct_b}：接触面积{value.get('contact_area_mm2')}mm²；接触与灰度相近均需原图核实",
        observations, images, center, status=value["state"], pair=[struct_a, struct_b], nearest_surface=nearest,
        contact_area_mm2=value.get("contact_area_mm2"), relative_z_in_heart=value.get("relative_z_in_heart"))


def principal_axis_curve(vol, structure, min_voxels):
    mask, box = structure_mask(vol, structure)
    if mask is None:
        return {"state": "unevaluable", "reason": "结构掩膜未识别", "samples": []}
    vol.resources.check(mask.size * 32)
    labels, _ = ndimage.label(mask)
    sizes = np.bincount(labels.ravel()); sizes[0] = 0
    lid = int(np.argmax(sizes))
    if sizes[lid] < min_voxels:
        return {"state": "unknown", "reason": "有效血管体素不足", "samples": []}
    points = np.column_stack(np.nonzero(labels == lid)).astype(float) + [s.start for s in box]
    sampled = points[::max(1, len(points)//50000)]
    scale = vol.spacing if vol.spacing is not None else np.ones(3)
    _, vectors = np.linalg.eigh(np.cov((sampled * scale).T))
    direction = vectors[:, -1]
    projection = (points * scale) @ direction
    low, high = np.percentile(projection, [5, 95])
    if high <= low:
        return {"state": "unknown", "reason": "主轴长度退化", "samples": []}
    bounds = np.linspace(low, high, 17)
    samples = []
    for index in range(16):
        local = points[(projection >= bounds[index]) & (projection <= bounds[index + 1])]
        if not len(local):
            continue
        target = local.mean(axis=0)
        point = local[np.argmin(np.linalg.norm((local-target)*scale, axis=1))]
        section = orthogonal_section(vol, structure, point.tolist(), (direction / scale).tolist())
        samples.append({"path_index": len(samples), "distance": float((bounds[index]+bounds[index+1])/2-low), **section})
    valid = [row for row in samples if row["state"] == "supported" and row["equivalent_diameter_mm"] > 0]
    if not valid:
        return {"state": "unknown", "samples": samples, "reason": "无有效毫米正交截面", "method": "principal_axis_binned_connected_sections"}
    reference = float(np.percentile([row["equivalent_diameter_mm"] for row in valid], 75))
    narrow = min(valid, key=lambda row: row["equivalent_diameter_mm"])
    below = [row["equivalent_diameter_mm"] < load_thresholds()["arch_diameter_ratio"] * reference for row in valid]
    run, longest = 0, 0
    for small in below:
        run = run + 1 if small else 0
        longest = max(longest, run)
    step = float((high-low)/16)
    return {"state": "supported", "samples": samples, "reference_diameter_mm": reference,
        "minimum_diameter_mm": narrow["equivalent_diameter_mm"], "diameter_ratio": narrow["equivalent_diameter_mm"] / reference,
        "narrowest_center_vox": narrow["center_vox"], "method": "principal_axis_binned_connected_sections",
        "narrow_run_length_mm": longest * step, "reference_length_mm": sum(not small for small in below) * step,
        "anatomical_segments_verified": False, "length_unit": "mm", "reference_method": "valid_sections_75th_percentile"}


def check_vessel(vol, structure: str):
    if structure not in {"AO", "PA", "SVC", "IVC", "PV"}:
        raise ValueError("血管结构不属于当前病例字典")
    if structure not in vol.names:
        return result(vol, "check_vessel", f"当前数据集缺少{structure}结构类别", [], [], status="unevaluable", structure=structure)
    t = load_thresholds()
    comp = components(vol, structure, t["min_component_voxels"])
    curve = principal_axis_curve(vol, structure, t["min_component_voxels"])
    observations = [{"tool": "components", **comp}, {"tool": "principal_axis_curve", "structure": structure, **curve}]
    profile = vol.profile()["structures"][structure]
    center = curve.get("narrowest_center_vox", profile.get("centroid_vox"))
    break_candidate = None
    if structure == "AO":
        records = aortic_arch(vol)["components"]
        if len(records) >= 2 and not any(row["touches_scan_boundary"] for row in records[:2]):
            break_candidate = discontinuity_center(vol, structure, t["min_component_voxels"])
            center = break_candidate
    images = []
    if center is not None:
        companion = "PA" if structure == "AO" else "AO"
        zoom = render_local_zoom_strip(vol, center, structure, companion)
        images.append(zoom); observations.append(zoom)
    side = None
    if structure == "AO":
        arch = aortic_arch(vol)
        arch["automatic_curve"] = curve
        arch["discontinuity_candidate_vox"] = break_candidate
        if vol.calibration["patient_orientation_verified"] and profile["present"]:
            mid = vol.coordinates([(n-1)/2 for n in vol.ct.shape])[0]
            offset = profile["centroid_mm"][0] - mid
            side = {"side": "right" if offset > 0 else "left", "offset_mm": offset, "reference": "field_of_view_midline_proxy", "anatomical_midline_verified": False}
        arch["side_information"] = side
        observations.append(arch)
    if structure == "PA":
        observations.append({"tool": "automatic_pa_curve", **curve})
    return result(vol, "check_vessel", f"{structure}有效分量{comp.get('components')}；主轴最小/参考管径比{curve.get('diameter_ratio')}。主轴代理不自动确认弓段身份",
        observations, images, center, status=comp["state"], structure=structure, components=comp, diameter_curve=curve, arch_side=side)


def view_slice(vol, plane: str, target: int | str, overlay: bool = True):
    axes = {"sagittal": 0, "coronal": 1, "axial": 2}
    if plane not in axes:
        raise ValueError("plane必须为axial/coronal/sagittal")
    if isinstance(target, str):
        row = vol.profile()["structures"].get(target)
        if row is None or not row["present"]:
            raise ValueError("目标结构未识别")
        index = round(row["centroid_vox"][axes[plane]])
    else:
        index = target
    image = render_slice_view(vol, plane, index, overlay=overlay)
    center = [(s.start+s.stop)//2 for s in vol.bbox]; center[axes[plane]] = index
    return result(vol, "view_slice", f"{plane}层号{index}，目标{target}，自适应窗", [image], [image], center,
        plane=plane, slice_index=index, target=target, overlay=overlay)
