# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 最终报告与未校准确定性语义
from .knowledge import SPECS, unmet_requirements
from .contracts import Contract, Judgment
from pydantic import Field, model_validator
from typing import Literal


# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 原型最终诊断合同
class PrototypeDiagnosis(Contract):
    code: str
    certainty_level: Literal["high", "medium", "low"]
    certainty_score: float = Field(ge=0, le=1)
    rationale: str
    evidence_ids: tuple[str, ...]
    subtype_hint: str | None = None


class PrototypeSubmission(Contract):
    overall_status: Literal["abnormality_detected", "no_abnormality"]
    diagnoses: tuple[PrototypeDiagnosis, ...] = Field(min_length=1)
    unevaluable_diseases: tuple[str, ...] = ()

    @model_validator(mode="after")
    def diagnosis_contract(self):
        codes = [row.code for row in self.diagnoses]
        if len(codes) != len(set(codes)) or not set(codes) <= set(SPECS) | {"NO_ABNORMALITY"}:
            raise ValueError("诊断代码必须来自18类词表或NO_ABNORMALITY，且不重复")
        if self.overall_status == "no_abnormality" and codes != ["NO_ABNORMALITY"]:
            raise ValueError("无异常结论必须只含NO_ABNORMALITY")
        if self.overall_status == "abnormality_detected" and "NO_ABNORMALITY" in codes:
            raise ValueError("异常诊断不能同时包含NO_ABNORMALITY")
        if not set(self.unevaluable_diseases) <= set(SPECS) or set(codes) & set(self.unevaluable_diseases):
            raise ValueError("不可评价项必须属于18类且不能与诊断重复")
        return self


def validate_prototype_submission(raw, evidence, calibration, available_structures=None):
    result = PrototypeSubmission.model_validate(raw).model_dump(mode="json")
    indexed = {row["evidence_id"]: row for row in evidence}
    for diagnosis in result["diagnoses"]:
        code = diagnosis["code"]
        if not diagnosis["evidence_ids"] or not set(diagnosis["evidence_ids"]) <= indexed.keys():
            raise ValueError("最终诊断必须引用真实存在的证据")
        if code != "NO_ABNORMALITY":
            missing = set(SPECS[code][0]) - set(available_structures) if available_structures is not None else set()
            if missing:
                raise ValueError("当前数据集缺少该诊断所需结构类别")
            reasons = unmet_requirements(code, calibration)
            if reasons:
                raise ValueError("；".join(reasons))
        diagnosis["certainty_rationale"] = diagnosis["rationale"]
        diagnosis["supporting_evidence"] = []
        for identifier in diagnosis["evidence_ids"]:
            entry = indexed[identifier]
            details = entry.get("result", entry)
            if "metrics" in details:
                details = {**details, "center_mm": details["coords_mm"], "center_vox": details["key_slices_xyz"],
                    "contact_area_mm2": details["metrics"].get("contact_area_mm2"), "pair": details["metrics"].get("pair"),
                    "view_hashes": [row["view_hash"] for row in details.get("images", [])]}
            diagnosis["supporting_evidence"].append({"evidence_id": identifier,
                **{key: details[key] for key in ("tool", "pair", "center_vox", "center_mm", "contact_area_mm2", "key_slices_xyz", "axial_slices", "slice_index", "axis", "indices", "view_hash", "view_hashes", "file") if key in details}})
    result["certainty_score_source"] = "uncalibrated_model"
    return result


class SliceRequest(Contract):
    axis: int = Field(ge=0, le=2)
    index: int = Field(ge=0)


class VisualLandmark(Contract):
    name: Literal["aortic_isthmus", "pulmonary_bifurcation", "duct_aortic_opening", "duct_pulmonary_opening", "arch", "airway", "spine", "aortic_valve", "pulmonary_valve", "septal_opening", "rv_outflow"]
    voxel: tuple[float, float, float]


class VisualJudgment(Judgment):
    landmarks: tuple[VisualLandmark, ...] = ()


class VisualAssessment(Contract):
    action: Literal["submit_diagnosis"]
    findings: tuple[str, ...]
    impression: tuple[str, ...]
    differential: tuple[str, ...]
    limitations: tuple[str, ...]
    state: str
    requests: tuple[SliceRequest, ...] = Field(max_length=3)
    judgments: tuple[VisualJudgment, ...] = Field(min_length=18, max_length=18)
    no_more_useful_info: bool


class ExplorationAssessment(Contract):
    action: Literal["inspect_slices", "stop_inspection"]
    findings: tuple[str, ...]
    reason: str
    requests: tuple[SliceRequest, ...] = Field(max_length=3)


def validate_visual_assessment(raw, evidence, calibration, final=False):
    if "overall_status" in raw:
        canonical = validate_prototype_submission({key: raw[key] for key in ("overall_status", "diagnoses", "unevaluable_diseases")}, evidence, calibration)
        if raw.get("action") != "submit_diagnosis" or raw.get("requests"):
            raise ValueError("最终阶段只允许提交诊断且不能追加切片")
        positive = {row["code"]: row for row in canonical["diagnoses"] if row["code"] != "NO_ABNORMALITY"}
        judgments = []
        for code in SPECS:
            item = positive.get(code)
            judgments.append({"code": code, "state": "supported" if item else "unevaluable" if code in canonical["unevaluable_diseases"] else "unknown",
                "reason": item["rationale"] if item else "参见最终诊断、已检查范围与不可评价项",
                "evidence_ids": item["evidence_ids"] if item else [], "certainty_score": item["certainty_score"] if item else None,
                "certainty_level": item["certainty_level"] if item else "unspecified", "coverage_complete": False})
        return {**raw, "prototype_submission": canonical, "judgments": judgments,
            "state": "supported" if positive else "refuted"}
    result = VisualAssessment.model_validate(raw).model_dump(mode="json")
    if result["state"] not in {"supported", "refuted", "unknown", "unevaluable"}:
        raise ValueError("影像判断状态无效")
    diagnosis_summary(result["judgments"], "validation", calibration)
    identifiers = {row["evidence_id"] for row in evidence}
    for judgment in result["judgments"]:
        landmarks = judgment.pop("landmarks")
        if len({row["name"] for row in landmarks}) != len(landmarks):
            raise ValueError("解剖标志名称重复")
        judgment["landmarks_vox"] = {row["name"]: row["voxel"] for row in landmarks}
        for point in judgment["landmarks_vox"].values():
            if any(value < 0 or value >= calibration.get("local_shape", calibration["source_shape"])[i] for i, value in enumerate(point)):
                raise ValueError("解剖标志超出源图体素范围")
        if not set(judgment["evidence_ids"]) <= identifiers:
            raise ValueError("判断引用了未观察的证据编号")
        if judgment["certainty_score"] is not None and not judgment["evidence_ids"]:
            raise ValueError("候选信心需要引用真实视图证据")
        if judgment["state"] in {"supported", "refuted"}:
            if not judgment["evidence_ids"] or not judgment["anatomical_observation"].strip():
                raise ValueError("肯定或反证判断需要原图证据和可识别解剖")
            reasons = unmet_requirements(judgment["code"], calibration)
            if reasons:
                raise ValueError("；".join(reasons))
            if judgment["code"] == "RAA" and not calibration["patient_orientation_verified"]:
                raise ValueError("主动脉弓侧别需要可信患者方向")
            required = {"PDA": {"aortic_isthmus", "pulmonary_bifurcation", "duct_aortic_opening", "duct_pulmonary_opening"},
                        "RAA": {"arch", "airway", "spine"}, "DORV": {"aortic_valve", "pulmonary_valve"},
                        "TGA": {"aortic_valve", "pulmonary_valve"}, "ToF": {"aortic_valve", "pulmonary_valve", "septal_opening", "rv_outflow"}}
            if not required.get(judgment["code"], set()) <= judgment["landmarks_vox"].keys():
                raise ValueError("疾病判断缺少所需的可定位解剖标志")
            if judgment["code"] == "PDA" and not any(len(row.get("indices", [])) >= 5 and "detail" in row.get("file", "") for row in evidence if row["evidence_id"] in judgment["evidence_ids"]):
                raise ValueError("PDA需要引用局部连续原图，不能仅引用概览或接触")
            if judgment["state"] == "refuted" and not judgment["coverage_complete"]:
                raise ValueError("抽样未见异常不能作为完整病种反证")
            if judgment["state"] == "refuted" and calibration.get("local_shape") != calibration.get("source_shape"):
                raise ValueError("局部输入不能作为完整病例的反证")
    if final and result["requests"]:
        raise ValueError("最终阶段不能请求追加切片")
    if result["state"] == "supported" and not any(row["state"] == "supported" for row in result["judgments"]):
        raise ValueError("总体supported需要至少一项受到支持的病种判断")
    return result


def diagnosis_summary(judgments, termination_reason, calibration, evidence=()):
    if len(judgments) != len(SPECS) or {row["code"] for row in judgments} != set(SPECS):
        raise ValueError("最终报告需要18类完整四态")
    indexed = {row["evidence_id"]: row for row in evidence}
    annotated = [{**row, "certainty_rationale": row.get("certainty_rationale") or row["reason"],
                  "supporting_evidence": [{key: value for key, value in indexed[identifier].items() if key not in {"result", "elapsed_sec"}}
                   for identifier in row.get("evidence_ids", []) if identifier in indexed]} for row in judgments]
    positive = [row for row in annotated if row["state"] == "supported"]
    normal = all(row["state"] == "refuted" and row.get("coverage_complete") for row in judgments)
    return {"termination_reason": termination_reason,
            "overall_status": "abnormality_detected" if positive else "no_abnormality" if normal else "indeterminate",
            "diagnoses": positive,
            "diagnostic_candidates": [row for row in annotated if row["state"] == "unknown" and row.get("certainty_score") is not None],
            "unevaluable_diseases": [{"code": row["code"], "reason": row["reason"]} for row in judgments if row["state"] == "unevaluable"],
            "unresolved_diseases": [row["code"] for row in judgments if row["state"] == "unknown"],
            "certainty_interpretation": "模型或规则自报信心，未经概率校准；不作为诊断准确率",
            "data_calibration_summary": calibration}
