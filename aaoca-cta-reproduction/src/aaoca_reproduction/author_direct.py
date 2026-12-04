from copy import deepcopy
import gc
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import torch

from .classification import build_model, load_weights, prediction_direction, validate_descriptor
from .direct_prediction import direct_array, direct_contract
from .experiments import author_members
from .intensity_calibration import read_calibrations
from .labels import validate_manifest
from .preprocessing import network_tensor
from .records import admit_stage, event, identity, signature, write_json
from .resources import configure_cpu, memory_guard, model_resource_plan


# 2026-12-03，GPT-6，先心代码助手4：作者检测五成员的独立有界重试。
def archive_members(config):
    path = Path(config["author_archive"]).resolve(strict=True)
    members = author_members(config)
    with ZipFile(path) as archive:
        for member in members:
            name = f"classification_models/anomaly_detection/model_{member['member_index'] + 1}/best_val_model.pt"
            entry = archive.getinfo(name)
            member.update(path=str(path), archive_entry=name, archive_entry_bytes=entry.file_size,
                          archive_entry_crc=entry.CRC, memory_map=False)
            validate_descriptor(member, "aaoca_present")
    return members


def predict_author_direct(config, manifest, requested, *, variant="calibrated", calibration_file=None,
                          output=None, device="cpu", check=False):
    if not requested or not 1 <= len(requested) <= 2 or len(set(requested)) != len(requested):
        raise ValueError("作者重试仅接受1至2个明确且不重复的真实病例")
    if variant not in {"original_values", "calibrated"} or device != "cpu":
        raise ValueError("作者有界重试须明确原值基线或校准变体，仅使用CPU")
    if variant == "original_values" and config.get("classification_recipe") == "canonical_ras_explicit_HU_v1":
        raise ValueError("显式HU配置不能冒充原值基线，请使用保留的旧数值配置")
    if config.get("run_purpose") == "smoke" or config["classification"].get("smoke_input_shape"):
        raise ValueError("本入口固定215×215×85，不能静默改为小输入")
    indexed = {row["case_id"]: row for row in validate_manifest(manifest)}
    cases = [indexed[key] for key in requested]
    members = archive_members(config)
    local = deepcopy(config)
    local["max_memory_bytes"] = min(local["max_memory_bytes"], 8 * 2**30)
    local["host_memory_fraction"] = min(local["host_memory_fraction"], 0.8)
    local["classification"].update(task="aaoca_present", device="cpu", gpu_count=1)
    calibrations = read_calibrations(calibration_file, cases) if calibration_file else {}
    if variant == "original_values" and calibration_file:
        raise ValueError("原值基线不能同时指定校准文件")
    ready = variant == "original_values" or bool(calibrations)
    contracts = [direct_contract(local, calibrations.get(row["case_id"])) for row in cases]
    model_plan = model_resource_plan(local, training=False)
    directory = Path(output).resolve() if output else None
    if directory is not None and (directory.exists() or directory == Path(config["course_root"]).resolve()
                                  or not directory.is_relative_to(Path(config["course_root"]).resolve())):
        raise ValueError("作者重试输出须为course_root内尚不存在的独立目录")
    plan = {"experiment": "author_five_member_direct_retry", "variant": variant, "check_only": check,
        "requested_cases": len(cases), "members": 5, "planned_forwards": len(cases) * 5,
        "archive": signature(config["author_archive"]), "archive_member_bytes": [m["archive_entry_bytes"] for m in members],
        "weights_metadata_ready": True, "ready_for_requested_variant": ready,
        "preprocessing_correction_ready": variant == "calibrated" and ready,
        "missing_requirements": [] if ready else ["actual_per_input_reader_to_HU_calibration_contract"],
        "execution_contracts": contracts, "model_resource_plan": model_plan,
        "additional_archive_buffer_bound": max(m["archive_entry_bytes"] for m in members) * 3,
        "preprocessing_files_written": 0, "extracted_weight_files": 0,
        "planned_result_files": 1 if directory else 0, "result_budget_bytes": 2 * 2**20,
        "output": str(directory) if directory else "stdout", "device": "cpu", "model_forwards_validated": False}
    plan["window_correction_effect_verified"] = False
    if check:
        return plan
    if not ready:
        raise ValueError("校准作者重试缺实际来源合同；原值基线必须显式选择，不能冒充窗口修复")
    configure_cpu(local)
    started = perf_counter()
    results, arrays, provenances = [], [], []
    with memory_guard(local) as memory:
        for case in cases:
            array, receipt = direct_array(case, local, calibrations.get(case["case_id"]))
            if array is None:
                raise ValueError("明确选择的作者重试病例缺少定位，停止且不自动替换")
            direction = prediction_direction(local, [receipt])
            arrays.append(array)
            results.append({"case_id": case["case_id"], "dataset": case["dataset"], "preprocessing": receipt,
                            "direction": direction, "member_probabilities": []})
        for member in members:
            admit_stage(local, "author_archive_member_and_inference", {
                "archive_read_and_state_buffer_bound": member["archive_entry_bytes"] * 3,
                "model_and_inference_estimate": model_plan["estimated_host_working_bytes"]})
            model = build_model("aaoca_present")
            provenance = load_weights(model, member, "aaoca_present")
            provenances.append(provenance)
            model.eval()
            with torch.no_grad():
                for array, result in zip(arrays, results, strict=True):
                    tensor = network_tensor(array)
                    logit = model(tensor).reshape(-1)
                    if logit.numel() != 1 or not torch.isfinite(logit).all():
                        raise ValueError("作者成员未产生有限单logit")
                    probability = float(torch.sigmoid(logit).item())
                    result["member_probabilities"].append({"member_index": member["member_index"], "probability": probability})
                    event("author_direct_member_completed", member_index=member["member_index"], dataset=result["dataset"], probability=probability)
                    del tensor, logit
            del model
            gc.collect()
        for result in results:
            result["ensemble_probability"] = sum(item["probability"] for item in result["member_probabilities"]) / 5
        if signature(config["author_archive"]) != plan["archive"]:
            raise ValueError("作者ZIP在本次运行期间发生变化")
        report = {**plan, "check_only": False, "results": results, "memory": memory,
            "member_provenance": provenances,
            "seconds": perf_counter() - started, "model_forwards_validated": True, "actual_forwards": len(results) * 5,
            "metrics": None, "scope": "one_or_two_case_mechanism_not_cohort_performance", "training_updates": 0,
            "identity": identity({"archive": plan["archive"], "members": members, "inputs": [r["preprocessing"]["identity"] for r in results], "variant": variant})}
        if len(json.dumps(report, ensure_ascii=False).encode("utf-8")) * 2 > plan["result_budget_bytes"]:
            raise OSError("作者有界重试报告超过2MiB预算")
        if directory:
            write_json(directory / "author-direct.json", report)
    return report
