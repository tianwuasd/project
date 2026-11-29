# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 最终报告与未校准确定性语义
from .knowledge import SPECS
from .contracts import Contract, Judgment
from pydantic import Field
from typing import Literal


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
            if not calibration.get("spacing_mm") or not calibration.get("hu_verified"):
                raise ValueError("尚未核实毫米尺度或HU，候选应保留unknown")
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
            if calibration.get("local_shape") != calibration.get("source_shape"):
                raise ValueError("局部输入只允许候选与不可评价状态，不能提交完整病例肯定或反证")
    if final and result["requests"]:
        raise ValueError("最终阶段不能请求追加切片")
    if result["state"] == "supported" and not any(row["state"] == "supported" for row in result["judgments"]):
        raise ValueError("总体supported需要至少一项受到支持的病种判断")
    return result


def diagnosis_summary(judgments, termination_reason, calibration, evidence=()):
    if len(judgments) != len(SPECS) or {row["code"] for row in judgments} != set(SPECS):
        raise ValueError("最终报告需要18类完整四态")
    indexed = {row["evidence_id"]: row for row in evidence}
    annotated = [{**row, "supporting_evidence": [{key: value for key, value in indexed[identifier].items() if key not in {"result", "elapsed_sec"}}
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
