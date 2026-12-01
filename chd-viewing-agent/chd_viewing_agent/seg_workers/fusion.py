# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 预测掩膜一致性与显式冲突裁决
import numpy as np


def overlap_scores(a, b):
    na, nb = int(np.count_nonzero(a)), int(np.count_nonzero(b))
    intersection = int(np.count_nonzero(a & b))
    union = na + nb - intersection
    return {"dice": 2*intersection/(na+nb) if na+nb else 1., "iou": intersection/union if union else 1.,
        "voxtell_voxels": na, "medsam3_voxels": nb, "volume_ratio": nb/na if na else None}


def fuse(voxtell, medsam, names, settings, spacing):
    if voxtell.shape != medsam.shape or voxtell.ndim != 4 or voxtell.shape[0] != len(names):
        raise ValueError("双模型掩膜必须具有相同类别顺序与源CT网格")
    result = np.zeros(voxtell.shape[1:], dtype=np.uint8)
    occupied = np.zeros(result.shape, dtype=bool)
    rows, conflicts = {}, []
    priority = sorted(range(len(names)), key=lambda i: (names[i] != "Myo", names[i] in {"AO", "PA", "SVC", "IVC", "PV"}, -i))
    for i in priority:
        a, b = voxtell[i].astype(bool, copy=False), medsam[i].astype(bool, copy=False)
        metrics = overlap_scores(a, b)
        chosen = a if not metrics["medsam3_voxels"] else b if metrics["dice"] >= settings.low_agreement_dice_threshold else a | b
        overlap = occupied & chosen
        if overlap.any():
            conflicts.append({"structure": names[i], "voxel_count": int(overlap.sum()),
                "sample_vox": [int(v) for v in np.unravel_index(int(overlap.argmax()), overlap.shape)]})
        different = a ^ b
        center = None if not different.any() else [float(x) for x in np.unravel_index(int(different.argmax()), different.shape)]
        rows[names[i]] = {**metrics, "disagreement_center_vox": center,
            "source": "voxtell_only_needs_review" if not metrics["medsam3_voxels"] and metrics["voxtell_voxels"] else "dual_model_prediction",
            "needs_review": metrics["dice"] < settings.low_agreement_dice_threshold,
            "volume_ml_before_conflict_resolution": float(chosen.sum()*np.prod(spacing)/1000)}
        result[chosen] = i+1
        occupied |= chosen
    for i, name in enumerate(names):
        rows[name]["volume_ml"] = float(np.count_nonzero(result == i+1)*np.prod(spacing)/1000)
    return result, {"mask_source": "prediction", "structures": rows, "overlap_conflicts": conflicts,
        "conflict_policy": "explicit_vessel_then_chamber_then_myocardium_priority", "quality_reference": "inter_model_agreement_not_ground_truth"}
