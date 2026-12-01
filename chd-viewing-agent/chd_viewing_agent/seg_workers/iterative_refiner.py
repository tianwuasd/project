# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 缺陷层巡检、邻层提示与无退化代理门控
import numpy as np
from scipy import ndimage

from .fusion import overlap_scores


def defects(labels, coarse, fine, names, settings):
    queue = []
    for i, name in enumerate(names, 1):
        areas = np.count_nonzero(labels == i, axis=(0, 1))
        for z in range(labels.shape[2]):
            a, b = coarse[i-1, :, :, z].astype(bool), fine[i-1, :, :, z].astype(bool)
            current = labels[:, :, z] == i
            if not (a.any() or b.any() or current.any()):
                continue
            dice = overlap_scores(a, b)["dice"]
            neighbors = [areas[k] for k in (z-1, z+1) if 0 <= k < len(areas)]
            reference = float(np.mean(neighbors)) if neighbors else float(areas[z])
            jump = abs(areas[z]-reference)/max(reference, 1)
            _, components = ndimage.label(current)
            holes = bool((ndimage.binary_fill_holes(current) & ~current).any()) if name != "Myo" else False
            overlap = bool((fine[:, :, :, z].sum(axis=0) > 1)[b].any()) if b.any() else False
            if dice < settings.slice_dice_threshold or jump > settings.neighbor_area_jump_ratio or components > 1 or holes or overlap:
                queue.append({"structure": name, "slice_idx": z, "dice": dice, "area_jump_ratio": float(jump),
                    "components": components, "holes": holes, "overlap": overlap,
                    "severity": (1-dice)+min(jump, 2)+int(components > 1)+int(holes)+int(overlap)})
    return sorted(queue, key=lambda row: (-row["severity"], row["slice_idx"], row["structure"]))[:settings.max_defect_slices_per_iter]


def neighbor_prior(labels, class_id, z):
    nearby = [labels[:, :, k] == class_id for k in (z-1, z+1) if 0 <= k < labels.shape[2]]
    if not nearby:
        return None
    prior = np.logical_and.reduce(nearby)
    if not prior.any():
        return None
    points = np.nonzero(prior)
    return {"box_xyxy": [int(points[0].min()), int(points[1].min()), int(points[0].max()+1), int(points[1].max()+1)],
        "pos_points": [[float(x) for x in ndimage.center_of_mass(prior)]], "source": "same_case_neighbor_prediction"}


def revisions_for(queue, labels, names, settings):
    revisions = []
    for defect in queue:
        name, z = defect["structure"], defect["slice_idx"]
        prior = neighbor_prior(labels, names.index(name)+1, z)
        revisions.append({"structure": name, "slice_idx": z, "action": "propagate_from_neighbors" if prior else "adjust_box",
            "delta_mm": settings.box_adjust_step_mm, **(prior or {})})
    return revisions


def continuity(mask, labels, class_id, z):
    values = []
    for k in (z-1, z+1):
        if 0 <= k < labels.shape[2]:
            neighbor = labels[:, :, k] == class_id
            union = np.count_nonzero(mask | neighbor)
            values.append(np.count_nonzero(mask & neighbor)/union if union else 1.)
    return float(np.mean(values)) if values else 1.


def revision_gate(old, candidate, ct_slice, labels, class_id, z):
    if candidate.shape != old.shape or not np.isfinite(ct_slice).all():
        raise ValueError("精修切片必须与原图同形状且强度有限")
    before, after = continuity(old, labels, class_id, z), continuity(candidate, labels, class_id, z)
    old_area, new_area = int(old.sum()), int(candidate.sum())
    baseline = old_area or int(np.mean([np.count_nonzero(labels[:, :, k] == class_id) for k in (z-1, z+1) if 0 <= k < labels.shape[2]]))
    new_conflict = int(np.count_nonzero(candidate & (labels[:, :, z] != 0) & (labels[:, :, z] != class_id)))
    old_conflict = int(np.count_nonzero(old & (labels[:, :, z] != 0) & (labels[:, :, z] != class_id)))
    old_std = float(ct_slice[old].std()) if old_area else None
    new_std = float(ct_slice[candidate].std()) if new_area else None
    accepted = bool(new_area and baseline and new_area <= 2*baseline and after >= before and new_conflict <= old_conflict
        and (old_std is None or new_std <= old_std) and not np.array_equal(old, candidate))
    return {"accepted": accepted, "neighbor_iou_before": before, "neighbor_iou_after": after,
        "old_area": old_area, "new_area": new_area, "old_intensity_std": old_std, "new_intensity_std": new_std,
        "new_overlap_pixels": new_conflict, "gate_basis": "unsupervised_proxy_not_clinical_non_degradation"}
