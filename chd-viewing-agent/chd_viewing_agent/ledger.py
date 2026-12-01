# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 四态证据、诊断引用及私有恢复文件
import hashlib
import json
from pathlib import Path

from .contracts import Contract, Judgment
from .diagnosis import PrototypeDiagnosis, validate_prototype_submission
from .knowledge import SPECS, unmet_requirements
from .toolbox import without_images


class Submission(Contract):
    judgments: tuple[Judgment, ...] = ()
    overall_status: str | None = None
    diagnoses: tuple[PrototypeDiagnosis, ...] = ()
    unevaluable_diseases: tuple[str, ...] = ()


class Ledger:
    def __init__(self):
        self.entries = []

    def append(self, action, result, cache_hit, view_key, elapsed):
        entry = {"evidence_id": f"EV_{len(self.entries) + 1:04d}", "tool": action.tool_name,
                 "arguments": action.arguments, "result": without_images(result),
                 "cache_hit": cache_hit, "view_key": view_key, "elapsed_sec": elapsed}
        self.entries.append(entry)
        return entry

    def validate_submission(self, raw, vol):
        submission = Submission.model_validate(raw)
        if submission.overall_status is not None:
            canonical = validate_prototype_submission({"overall_status": submission.overall_status,
                "diagnoses": [row.model_dump(mode="json") for row in submission.diagnoses],
                "unevaluable_diseases": list(submission.unevaluable_diseases)}, self.entries,
                vol.metadata()["data_calibration_summary"], None if getattr(vol, "ct_only", False) else vol.names)
            if getattr(vol, "prediction_only", False):
                unavailable = {code: "本次数据集分割词表缺少所需结构" for code, spec in SPECS.items() if set(spec[0])-set(vol.names)}
                if not vol.calibration["patient_orientation_verified"]:
                    unavailable["RAA"] = "患者方向尚未核实"
                canonical["unevaluable_diseases"] = sorted(set(canonical["unevaluable_diseases"]) | set(unavailable))
                canonical["unevaluable_reasons"] = unavailable
                canonical["diagnosis_basis"] = "frozen_prediction_assisted_visual"
            from .knowledge import baseline_judgments

            judgments = ([{"code": code, "state": "unevaluable" if code in canonical["unevaluable_diseases"] else "unknown",
                "evidence_ids": [], "reason": "CT原图视觉判断；未提交的类别保留未知", "probability": None}
                for code in SPECS] if getattr(vol, "ct_only", False) else
                baseline_judgments(vol.case.dataset, {name for name, row in vol.profile()["structures"].items() if row["present"]}))
            positives = {row["code"]: row for row in canonical["diagnoses"] if row["code"] != "NO_ABNORMALITY"}
            for judgment in judgments:
                if judgment["code"] in positives:
                    item = positives[judgment["code"]]
                    judgment.update(state="supported", evidence_ids=item["evidence_ids"], reason=item["rationale"],
                        certainty_level=item["certainty_level"], certainty_score=item["certainty_score"],
                        anatomical_observation=item["rationale"], score_kind="uncalibrated_model")
            if getattr(vol, "ct_only", False):
                canonical["diagnosis_basis"] = "ct_only_visual"
                canonical["evaluated_rule_codes"] = [row["code"] for row in judgments if row["state"] in {"supported", "refuted"}]
            return {"judgments": judgments, "prototype_submission": canonical}
        if submission.diagnoses or submission.unevaluable_diseases:
            raise ValueError("诊断列表需要同时提供overall_status")
        judgments = submission.judgments
        if getattr(vol, "ct_only", False):
            raise ValueError("CT独立推理请使用finish_diagnosis的整体诊断合同")
        if len(judgments) != len(SPECS) or {j.code for j in judgments} != set(SPECS):
            raise ValueError("必须逐一提交18类四态结论")
        entries = {entry["evidence_id"]: entry for entry in self.entries}
        profile = vol.profile()
        for judgment in judgments:
            if not set(judgment.evidence_ids) <= entries.keys():
                raise ValueError("诊断引用了不存在的证据编号")
            if judgment.state not in {"supported", "refuted"}:
                continue
            required, _ = SPECS[judgment.code]
            if any(s not in vol.names for s in required):
                raise ValueError("当前数据集掩膜缺少所需类别，该项单列为不可评价")
            reasons = unmet_requirements(judgment.code, vol.metadata()["data_calibration_summary"])
            if reasons:
                raise ValueError("；".join(reasons))
            if judgment.state == "refuted" and (vol.case.roi_vox is not None or any(profile["structures"].get(s, {}).get("touches_scan_boundary") for s in required)):
                raise ValueError("局部或截断范围不能作为完整病种反证")
            landmark_requirements = {
                "PDA": {"aortic_isthmus", "pulmonary_bifurcation", "duct_aortic_opening", "duct_pulmonary_opening"},
                "RAA": {"arch", "airway", "spine"},
                "DORV": {"aortic_valve", "pulmonary_valve"},
                "TGA": {"aortic_valve", "pulmonary_valve"},
                "ToF": {"aortic_valve", "pulmonary_valve", "septal_opening", "rv_outflow"},
            }
            if not landmark_requirements.get(judgment.code, set()) <= judgment.landmarks_vox.keys():
                raise ValueError("缺少该病种核查所需的可定位解剖标志")
            for point in judgment.landmarks_vox.values():
                if any(value < 0 or value >= vol.ct.shape[i] for i, value in enumerate(point)):
                    raise ValueError("诊断解剖标志超出扫描范围")
            if judgment.code == "RAA" and vol.case.geometry != "verified_nifti_ras":
                raise ValueError("主动脉弓侧别判断需要可信患者方向")
            if not judgment.anatomical_observation.strip() or (judgment.state == "refuted" and not judgment.coverage_complete):
                raise ValueError("需要可识别的解剖观察；反证还需完整核查范围")
            views = []
            for evidence_id in judgment.evidence_ids:
                result = entries[evidence_id]["result"]
                views.extend(result.get("views", [result]))
            raw_views = [v for v in views if v.get("raw_image") and v.get("state") == "supported"]
            if not raw_views:
                raise ValueError("疾病结论必须引用原图证据；几何接触不能单独支持疾病")
            if judgment.code == "PDA" and not any(v.get("tool") in {"render_local_zoom_strip", "render_cpr"} for v in raw_views):
                raise ValueError("PDA需要局部原图追踪导管及两个开口")
        return submission.model_dump(mode="json")


def write_checkpoint(path: Path, payload: dict, max_bytes=256 * 1024**2):
    content = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    if len(content) > max_bytes:
        raise ValueError("恢复文件超过256MiB上限")
    envelope = {"sha256": hashlib.sha256(content).hexdigest(), "payload": payload}
    pending = path.with_suffix(path.suffix + ".pending")
    path.parent.mkdir(parents=True, exist_ok=True)
    pending.write_text(json.dumps(envelope, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def read_checkpoint(path: Path):
    envelope = json.loads(path.read_text(encoding="utf-8"))
    content = json.dumps(envelope["payload"], ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    if hashlib.sha256(content).hexdigest() != envelope["sha256"]:
        raise ValueError("恢复文件摘要不一致")
    return envelope["payload"]
