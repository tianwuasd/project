# 2026-12-09，N1：预测来源去重、实际JSON保存预算与完整结果复用。
from copy import deepcopy
import math
from pathlib import Path

from .records import identity, json_payload, read_json, write_json


def compact_prediction_report(report):
    result = deepcopy(report)
    provenances = result.setdefault("member_provenance", {})
    for case in result["results"]:
        for member in case["members"]:
            if "provenance" in member:
                provenance = member.pop("provenance")
                key = identity(provenance)
                if key in provenances and provenances[key] != provenance:
                    raise ValueError("预测成员来源标识冲突")
                provenances[key] = provenance
                member["provenance_ref"] = key
    result["prediction_storage_version"] = 2
    return result


def prediction_budget(settings, *, case_count, member_count, metadata, provenances=()):
    explicit = settings.get("artifact_budget_bytes")
    if explicit is not None and (type(explicit) is not int or explicit <= 0):
        raise ValueError("显式产物预算须为正整数字节数")
    # 来源只保存一次；预留逐例数值、指标、阈值及覆盖原结果时的原子提交共存量。
    metadata_bytes = len(json_payload(dict(metadata=metadata, member_provenance=list(provenances))))
    estimated_peak = 2 * (metadata_bytes + case_count * member_count * 1024 + 65536)
    budget = explicit if explicit is not None else max(2 * 2**20, estimated_peak)
    if estimated_peak > budget:
        raise OSError(f"模型前预测保存预算不足：元数据{metadata_bytes}B，预计提交峰值{estimated_peak}B，预算{budget}B")
    return budget


def reuse_prediction(directory, *, run_identity, source_contract, case_ids, member_indices, budget):
    directory = Path(directory)
    if not directory.exists() or not any(directory.iterdir()):
        return None
    if directory.is_symlink() or any(item.is_symlink() or not item.is_file() or item.name not in
            {"predictions.json", "calibration.json"} for item in directory.iterdir()):
        raise FileExistsError("预测目录含部分或未知产物，拒绝覆盖")
    path = directory / "predictions.json"
    if not path.is_file():
        raise FileExistsError("预测目录缺完整结果，拒绝用普通日志恢复")
    report = read_json(path)
    if (report.get("identity") != run_identity or report.get("source_contract") != source_contract
            or report.get("prediction_storage_version") != 2):
        raise ValueError("已有预测不属于当前权重、输入、标签及评价合同")
    if report.get("content_sha256") != identity({key: value for key, value in report.items() if key != "content_sha256"}):
        raise ValueError("已有预测内容摘要不同")
    if [row["case_id"] for row in report["results"]] != case_ids:
        raise ValueError("已有预测病例顺序或覆盖不同")
    for row in report["results"]:
        if row.get("state") != "completed" or [item["member_index"] for item in row["members"]] != member_indices:
            raise ValueError("已有预测缺少完整初始化成员")
        for item in row["members"]:
            probability = item["probability"]
            if type(probability) not in (int, float) or not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("已有成员概率无效")
            provenance = report["member_provenance"][item["provenance_ref"]]
            if identity(provenance) != item["provenance_ref"]:
                raise ValueError("已有成员来源内容发生变化")
            expected = source_contract["weights"][member_indices.index(item["member_index"])]
            if provenance["descriptor"] != expected[0] or provenance["file_stat"] != expected[1]:
                raise ValueError("已有成员来源与当前权重不同")
        mean = sum(item["probability"] for item in row["members"]) / len(member_indices)
        if row["probability"] != mean or row["predicted_label"] != int(mean > report["decision_threshold"]):
            raise ValueError("已有预测融合概率或阈值判定不同")
    if sum(item.stat().st_size for item in directory.iterdir()) > budget:
        raise OSError("已有预测产物超过显式保存预算")
    return report


def save_prediction(path, report, *, budget):
    value = compact_prediction_report(report)
    value["content_sha256"] = identity({key: item for key, item in value.items() if key != "content_sha256"})
    write_json(path, value, artifact_budget_bytes=budget)
    return value
