from collections import Counter
from pathlib import Path
import json
from time import perf_counter

import nibabel as nib
import numpy as np
import torch

from .classification import build_model, coverage_reviews, load_weights, prediction_direction
from .labels import read_label_rows, reviewed_labels, validate_manifest
from .prediction import metrics
from .prepare import crop_in_memory
from .preprocessing import TARGET, method, network_tensor, preprocessing_identity, resample_crop
from .records import admit_stage, event, identity, read_json, signature, write_json
from .resources import admit_model, classification_device, configure_cpu, memory_guard
from .intensity_calibration import CALIBRATED_RECIPE, apply_calibration, configured_calibration


# 2026-12-03，GPT-6，先心代码助手4：原始CT直接供数，不写旧缓存。
def direct_contract(config, calibration=None):
    recipe = method(config)
    if recipe["recipe"] not in {"canonical_ras_v1", CALIBRATED_RECIPE}:
        raise ValueError("直接分类推断须明确使用统一RAS本地适配配方")
    result = {"execution": "direct_in_memory_v1", "numerical_method": recipe,
            "calibration_scale_applied": 1, "calibration_offset_applied": 0,
            "HU_calibration_verified_by_this_path": False, "preprocessing_files_written": 0}
    if calibration is not None:
        result.update(execution="direct_explicit_HU_v1", calibration_scale_applied=calibration["scale"],
                      calibration_offset_applied=calibration["offset"])
        result["numerical_method"] = {**recipe, "recipe": "canonical_ras_explicit_HU_v1", "intensity_mapping": calibration}
    return result


def direct_array(case, config, calibration=None):
    if config.get("localization_source_policy") == "model_predictions_only" and case.get("localization_prediction") is None:
        return None, {"case_id": case["case_id"], "reason": "missing_localization_prediction"}
    configured = configured_calibration(case, config)
    if configured is not None:
        if calibration is not None and configured != calibration:
            raise ValueError("同一输入不能同时声明不同HU映射")
        calibration = configured
    if calibration is not None:
        from .intensity_calibration import calibration_for_case
        calibration = calibration_for_case(case, calibration)
    contract = direct_contract(config, calibration)
    if case.get("intensity_mapping") is not None:
        raise ValueError("本直接基线未采用额外HU映射，须先核定有来源的新数值合同")
    if signature(case["image"]) != case["source_stat"]["image"]:
        raise ValueError("直接供数的源影像状态发生变化")
    if not Path(case["label"]).exists():
        return None, {"case_id": case["case_id"], "reason": "missing_label_file"}
    started = perf_counter()
    crop, record = crop_in_memory(case, config, config["course_root"], allow_missing=True, create_directory=False)
    if crop is None:
        return None, {"case_id": case["case_id"], **record}
    header = nib.load(case["image"])
    before_window = {"reader_scale": float(header.dataobj.slope), "reader_offset": float(header.dataobj.inter),
        "minimum": float(crop.min()), "maximum": float(crop.max()),
        "fraction_below_minus1024": float(np.count_nonzero(crop < -1024) / crop.size),
        "fraction_above_1024": float(np.count_nonzero(crop > 1024) / crop.size),
        "scope": "selected_ROI_before_resampling_reader_scaled_values",
        "declared_intensity_policy": case.get("spatial_binding", {}).get("intensity_policy", "source_metadata_not_verified_here")}
    mapped_statistics = None
    if calibration is not None:
        admit_stage(config, "explicit_reader_to_HU_mapping", {"fresh_float32_ROI_buffers": int(crop.nbytes) * 3})
        # 新建内存数组，保护可能由读取器共享的原始存储。
        crop = apply_calibration(crop, header, calibration)
        mapped_statistics = {"minimum": float(crop.min()), "maximum": float(crop.max()),
            "fraction_below_minus1024": float(np.count_nonzero(crop < -1024) / crop.size),
            "fraction_above_1024": float(np.count_nonzero(crop > 1024) / crop.size), "mapping_applications": 1}
    admission = admit_stage(config, "direct_resample_and_quantization", {
        "crop_and_bspline_working_buffers": int(crop.nbytes) * 8, "target_buffers": int(np.prod(TARGET)) * 80})
    normalized, geometry = resample_crop(crop, np.asarray(record["crop_affine"]), reference_affine=record["target_affine"])
    receipt = {"identity": identity({"source_method": preprocessing_identity(case, contract["numerical_method"]), "direct": contract}),
        "case_id": case["case_id"], "method": contract["numerical_method"], "execution": contract,
        "crop": record, "geometry": geometry, "before_window": before_window, "admission": admission,
        "mapped_before_window": mapped_statistics,
        "seconds": perf_counter() - started, "normalized_zero_fraction": float(np.count_nonzero(normalized == 0) / normalized.size),
        "normalized_one_fraction": float(np.count_nonzero(normalized == 1) / normalized.size)}
    return normalized, receipt


def predict_direct(config, manifest, training_record):
    settings = config["classification"]
    contract = direct_contract(config)
    if settings["ensemble_mode"] != "single_model" or len(settings["weights"]) != 1 or settings["task"] != "aaoca_present":
        raise ValueError("本入口只运行已训练的单个AAOCA检测best")
    policy = config.get("label_policy")
    if policy not in {"independent_ct_diagnosis", "reused_patient_research"}:
        raise ValueError("直接评价须明确独立CT或已批准的旧研究病例复用策略")
    cases = {case["case_id"]: case for case in validate_manifest(manifest) if case["role"] == "predict"}
    rows = [cases[key] for key in settings["prediction_case_ids"]]
    truths = reviewed_labels(read_label_rows(config["diagnoses"], config.get("diagnosis_sheet")), manifest, policy)
    directory = Path(settings["prediction_directory"]).resolve()
    course = Path(config["course_root"]).resolve()
    if directory == course or not directory.is_relative_to(course) or directory.exists():
        raise ValueError("直接预测须使用course_root内尚不存在的独立目录")
    configure_cpu(config)
    admission = admit_model(config, training=False)
    device = classification_device(config, settings.get("estimated_gpu_working_bytes", admission["plan"]["estimated_gpu_working_bytes"]))
    budget = settings.get("artifact_budget_bytes", 32 * 2**20)
    if type(budget) is not int or budget <= 0:
        raise ValueError("直接预测输出预算须为正整数字节数")
    directory.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    results, skipped = [], []
    total = len(rows)
    event("classification_direct_started", requested=total, preprocessing_files=0, device=str(device))
    with memory_guard(config) as memory:
        model = build_model("aaoca_present")
        provenance = load_weights(model, settings["weights"][0], "aaoca_present")
        if (set(provenance["training_patient_keys"]) != set(training_record["train_patients"])
                or set(provenance["validation_patient_keys"]) != set(training_record["validation_patients"])):
            raise ValueError("best检查点与原run记录的实际训练／验证患者不符")
        forbidden = set(provenance["training_patient_keys"]) | set(provenance["validation_patient_keys"])
        if policy != "reused_patient_research" and forbidden.intersection(row["patient_key"] for row in rows):
            raise ValueError("直接预测与实际best训练或选模患者重叠")
        model = model.to(device).eval()
        with torch.no_grad():
            for index, case in enumerate(rows):
                event("classification_direct_case_started", index=index + 1, total=total, case_id=case["case_id"])
                array, receipt = direct_array(case, config)
                if array is None:
                    skipped.append({"case_id": case["case_id"], "reason": receipt["reason"]})
                else:
                    direction = prediction_direction(config, [receipt])
                    coverage = coverage_reviews(config, [case], [receipt])
                    tensor = network_tensor(array).to(device)
                    logit = model(tensor).reshape(-1)
                    if logit.numel() != 1 or not torch.isfinite(logit).all():
                        raise ValueError("旧best未产生有限单logit")
                    probability = float(torch.sigmoid(logit).item())
                    reference = truths.get(case["patient_key"], {})
                    results.append({"case_id": case["case_id"], "patient_key": case["patient_key"], "dataset": case["dataset"],
                        "truth": reference.get("labels", {}).get("aaoca_present"), "probability": probability,
                        "predicted_label": int(probability > settings["decision_threshold"]), "preprocessing": receipt,
                        "previous_exposure": {"actual_training": case["patient_key"] in provenance["training_patient_keys"] or case.get("previous_exposure", {}).get("actual_training", False),
                            "actual_validation": case["patient_key"] in provenance["validation_patient_keys"] or case.get("previous_exposure", {}).get("actual_validation", False),
                            "old_holdout": case.get("previous_exposure", {}).get("old_holdout")},
                        "direction_review": direction, "coverage_review": coverage, "reference_provenance": reference})
                    del array, tensor, logit
                event("classification_direct_progress", completed_count=len(results), skipped_count=len(skipped),
                      remaining=total - index - 1, seconds=perf_counter() - started)
        del model
        known = [result for result in results if result["truth"] is not None]
        report = {"task": "aaoca_present", "results": results, "metrics": metrics([r["truth"] for r in known],
            [r["probability"] for r in known], settings["decision_threshold"]),
            "decision_threshold": settings["decision_threshold"], "unknown_or_inapplicable": len(results) - len(known),
            "decision_rule": "AAOCA sigmoid probability > threshold; equality is negative",
            "localization_exclusions": skipped, "completed_count": len(results), "skipped_count": len(skipped),
            "requested_count": total, "actual_source_counts": dict(Counter(r["dataset"] for r in results)),
            "known_truth_source_counts": dict(Counter(r["dataset"] for r in known)),
            "source_metrics": {source: metrics([r["truth"] for r in known if r["dataset"] == source],
                [r["probability"] for r in known if r["dataset"] == source], settings["decision_threshold"])
                for source in sorted({r["dataset"] for r in results})},
            "cohort_plan": read_json(config["evaluation_plan"]), "initialization_members": 1, "test_only": False,
            "model_provenance": provenance, "execution": contract, "preprocessing_files_written": 0,
            "training_input_recipe": training_record["resolved_config"].get("classification_recipe"),
            "training_input_parameter_comparison": {key: {"training": training_record["resolved_config"].get(key),
                "evaluation": config.get(key), "same_recorded_value": training_record["resolved_config"][key] == config[key]
                    if key in training_record["resolved_config"] and key in config else None}
                for key in ("classification_recipe", "roi_mm", "offset_index_mm", "offset_ras_mm", "imagechd_orientation_policy")},
            "training_input_numerical_equivalence_verified": False, "input_distribution_equivalence_verified": False,
            "training_updates": 0, "memory": memory, "seconds": perf_counter() - started}
        sensitivity, specificity = report["metrics"]["sensitivity"], report["metrics"]["specificity"]
        report["metrics"]["balanced_accuracy"] = (sensitivity + specificity) / 2 if sensitivity is not None and specificity is not None else None
        report["successful_processing_coverage"] = len(results) / total if total else None
        report["case_control_sampling"] = {"interpretation": "PPV_and_accuracy_conditional_on_this_sample", "requested_counts": report["cohort_plan"].get("sampling_contract")}
        report["identity"] = identity({"evaluation": report["cohort_plan"]["evaluation_identity"],
            "weight": provenance["file_stat"], "execution": contract,
            "inputs": [result["preprocessing"]["identity"] for result in results], "skipped": skipped})
        report["evaluation_scope"] = "reused_patient_research_not_independent_generalization" if policy == "reused_patient_research" else "independent_CT_reference_subset"
        report["previous_exposure_metrics"] = {}
        for name, subset in {"actual_train_or_validation": [r for r in known if r["previous_exposure"]["actual_training"] or r["previous_exposure"]["actual_validation"]],
                "not_in_actual_train_or_validation": [r for r in known if not r["previous_exposure"]["actual_training"] and not r["previous_exposure"]["actual_validation"]]}.items():
            report["previous_exposure_metrics"][name] = metrics([r["truth"] for r in subset], [r["probability"] for r in subset], settings["decision_threshold"])
        if len(json.dumps(report, ensure_ascii=False).encode("utf-8")) * 2 > budget:
            raise OSError("直接预测报告超过获准产物预算")
        write_json(directory / "predictions.json", report)
    return report
