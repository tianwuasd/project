from copy import deepcopy
import csv
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np

from .records import read_json, signature


def xu_original_binding(case, registered, source, root, original_root, copies=None):
    from .multisource import _resolve_source

    relative = Path(source["image"]).relative_to(Path(original_root))
    if (case["case_id"].removeprefix("chd1282_") != registered["case_id"]
            or relative.name != registered["source_key"] + "_image.nii.gz"
            or case["source_image_sha256"] != registered["sha256"]["image"]
            or case["source_stat"]["image"]["bytes"] != registered["source_bytes"]["image"]):
        raise ValueError("Xu原件与已登记研究副本缺少精确来源对应")
    result = {"binding": "registered_source_key_SHA_and_original_filename",
            "registered_image_sha256": registered["sha256"]["image"],
            "original_relative_path": relative.as_posix(), "new_full_file_hash_computed": False}
    if Path(case["image"]).resolve() != (Path(root) / relative).resolve():
        copy_manifest = Path(root) / "manifest.json"
        if copies is None:
            copies = {row["case_id"]: row for row in read_json(copy_manifest)}
        copied = copies[registered["case_id"]]
        outputs = [row for row in copied["outputs"] if Path(row["path"]).resolve() == Path(case["image"]).resolve()]
        original = Path(copied["images"][0]).resolve()
        source_stat = next(row for row in copied["source_signatures"] if Path(row["path"]).resolve() == original)
        if (Path(case["image"]).resolve() != _resolve_source(root, registered, "image") or len(outputs) != 1
                or copied["source_key"] != registered["source_key"] or original.name != relative.name
                or outputs[0]["sha256"] != registered["sha256"]["image"]
                or source_stat["bytes"] != registered["source_bytes"]["image"]
                or signature(case["image"]) != {"path": str(Path(outputs[0]["path"]).resolve()),
                    "bytes": outputs[0]["bytes"], "mtime_ns": outputs[0]["mtime_ns"]}):
            raise ValueError("历史原件复制来源或当前输入状态不符")
        result.update(binding="copy_verified_source_digest_to_registered_output", copy_manifest=signature(copy_manifest),
                      original_source_signature_at_copy=source_stat, original_raw_current_stat_checked=False)
    return result


# 2026-12-03，GPT-6，先心代码助手4：仅绑定当前CT的已完成模型定位结果。
def bind_prediction_localizations(manifest, registry, predictions_only=False):
    if registry["schema"] != "localization-predictions-v1":
        raise ValueError("定位预测清单版本不符")
    result = deepcopy(manifest)
    for case in result["cases"]:
        value = registry["cases"].get(case["case_id"])
        if value is None:
            if predictions_only:
                case["previous_localization"] = {key: case[key] for key in ("label", "localization")}
                case["localization"] = "missing_model_prediction"
            continue
        if (value["source_type"] != "model_prediction" or value["source_image"] != signature(case["image"])
                or not value["model"] or not value["reference"]):
            raise ValueError("定位预测与当前原CT或真实模型来源不符")
        label = Path(value["mask"]).resolve(strict=True)
        if signature(label) != value["mask_stat"]:
            raise ValueError("定位预测文件状态发生变化")
        case["previous_localization"] = {key: case[key] for key in ("label", "localization")}
        case.update(label=str(label), localization="completed_model_prediction",
                    localization_prediction=deepcopy(value))
        case["source_stat"]["label"] = signature(label)
    return result


def collect_corrected_contracts(config, manifest, xu_results, xu_source_root, stu_predictions, imagechd_state):
    from .intensity_calibration import calibration_for_case
    from .prepare import effective_affine
    from .labels import validate_manifest

    if imagechd_state not in {"HU", "HU_plus_1024"}:
        raise ValueError("须显式选择当前ImageCHD原输入域")
    cases = validate_manifest(manifest)
    xu_results, stu_predictions = Path(xu_results).resolve(strict=True), Path(stu_predictions).resolve(strict=True)
    xu_run = read_json(xu_results / "run.json")
    registered_chd = {case["case_id"]: case for case in read_json(config["chd1282_manifest"])["cases"]}
    copy_manifest = Path(config["chd1282_root"]) / "manifest.json"
    copies = {row["case_id"]: row for row in read_json(copy_manifest)} if copy_manifest.is_file() else None
    stu = read_json(stu_predictions)
    with Path(config["aaoca_pairs"]).open(encoding="utf-8-sig", newline="") as stream:
        aaoca = {}
        for row in csv.DictReader(stream):
            key = (str(Path(row["ct"]).resolve()), str(Path(row["label"]).resolve()))
            if key in aaoca:
                raise ValueError("AAOCA预测来源表有重复影像/标签对")
            aaoca[key] = row
    hu, masks = {"schema": "reader-to-HU-v1", "cases": {}}, {"schema": "localization-predictions-v1", "cases": {}}
    for case in cases:
        image = nib.load(case["image"])
        if signature(case["image"]) != case["source_stat"]["image"]:
            raise ValueError("校正合同的原CT与冻结输入不符")
        dataset = case["dataset"]
        state = "HU_plus_1024" if dataset == "chd1282" else imagechd_state if dataset == "imagechd" else "HU"
        if state == "HU_plus_1024" and (float(image.dataobj.slope), float(image.dataobj.inter)) != (1, 0):
            raise ValueError("偏移原域合同仅消费当前1/0头缩放，其他转换链须另行明确")
        reference = {"date": "2026-12-03", "dataset": dataset,
            "source": "user_confirmed_CHD1282_reader_plus1024" if dataset == "chd1282" else
                      "explicit_ImageCHD_research_input_selection" if dataset == "imagechd" else "AAOCA_project_HU_conversion",
            "scope": "research_input_contract_not_provider_calibration_certificate"}
        mapping = {"input_domain": "nifti_reader_scaled", "output_unit": "HU", "status": "research_approved",
            "input": signature(case["image"]), "source_value_state": state, "scale": 1,
            "offset": -1024 if state == "HU_plus_1024" else 0,
            "reader_scaling": {"slope": float(image.dataobj.slope), "intercept": float(image.dataobj.inter)}, "reference": [reference]}
        hu["cases"][case["case_id"]] = calibration_for_case(case, mapping)
        original = case["case_id"].removeprefix(dataset + "_")
        value = None
        if dataset == "chd1282" and original in xu_run["cases"]:
            source = xu_run["cases"][original]
            binding_root = case["source_path_binding"]["root"] if case.get("source_path_binding", {}).get("binding") == "registered_Xu_raw" else config["chd1282_root"]
            binding = xu_original_binding(case, registered_chd[original], source, binding_root, xu_source_root, copies)
            mask = xu_results / "cases" / (original + ".nii.gz")
            value = {"model": {"family": "Xu_sixway_paper_marginal", "run": signature(xu_results / "run.json")},
                "space": "shared_index_excel_mm", "format": "nifti", "label_values": {"LV": 1, "AO": 5}, "original_CT_binding": binding}
        elif dataset == "imagechd" and original in stu["cases"]:
            entry = stu["cases"][original]
            if entry["case_id"] != original or entry["export_space"] != "source":
                raise ValueError("STU定位输出编号或空间不符")
            # 导出索引随结果目录迁移；精确沿用记录的输出文件名。
            mask = stu_predictions.parent / Path(entry["file"]).name
            value = {"model": {"family": "STU_Net", "checkpoint_file": entry["checkpoint_file"],
                               "checkpoint_sha256": entry["checkpoint_sha256"], "data_identity": entry["data_identity"]},
                "space": "source", "format": "nifti", "label_values": {"LV": 1, "AO": 6},
                "source_index": signature(config["imagechd_manifest"])}
        elif dataset == "aaoca":
            key = (str(Path(case["image"]).resolve()), str(Path(case["label"]).resolve()))
            if key in aaoca and case["localization"] == "existing_totalsegmentator_2.18.0":
                row = aaoca[key]
                mask = Path(case["label"])
                value = {"model": {"family": row["model"], "source_result": row["source_result"], "tasks": row["tasks"]},
                    "space": "source", "format": "slicer_seg", "source_index": signature(config["aaoca_pairs"])}
        if value is None or not mask.is_file():
            continue
        if value["format"] == "nifti":
            label = nib.load(mask)
            affine = effective_affine(image, case) if dataset == "chd1282" else image.affine
            if label.shape != image.shape or not np.allclose(label.affine, affine, atol=1e-5, rtol=0):
                raise ValueError("定位预测头与所选CT/共享索引合同不符")
            if dataset == "imagechd" and (list(label.shape) != entry["shape_xyz"]
                                          or not np.allclose(label.affine, entry["affine"], atol=1e-5, rtol=0)):
                raise ValueError("STU实际预测头与原导出记录不一致")
        value.update(mask=str(mask.resolve()), mask_stat=signature(mask), source_type="model_prediction",
            source_image=signature(case["image"]), training_exposure="unknown",
            reference=[{"source": str(xu_results / "run.json") if dataset == "chd1282" else str(stu_predictions) if dataset == "imagechd" else str(config["aaoca_pairs"]),
                        "binding": "existing_exact_case_key_and_original_CT_reference"}])
        masks["cases"][case["case_id"]] = value
    return hu, masks


def build_corrected_contracts(config, manifest, output, xu_results, xu_source_root, stu_predictions,
                              imagechd_state, check=False):
    from .inputs import save_frozen

    hu, masks = collect_corrected_contracts(config, manifest, xu_results, xu_source_root, stu_predictions, imagechd_state)
    output = Path(output).resolve()
    payloads = {output / "reader-to-HU.json": hu, output / "localization-predictions.json": masks}
    size = sum(len(json.dumps(v, ensure_ascii=False, indent=2).replace("\n", os.linesep).encode("utf-8")) for v in payloads.values())
    if size > 5 * 2**20:
        raise ValueError("两份来源合同超过5MiB正式预算")
    for path, value in payloads.items():
        if path.exists() and read_json(path) != value:
            raise FileExistsError("已有来源合同不同，拒绝覆盖")
    if not check:
        for path, value in payloads.items():
            save_frozen(path, value)
    return {"check_only": check, "files": [str(path) for path in payloads], "bytes_estimated": size,
        "HU_contracts": len(hu["cases"]), "prediction_masks_bound": len(masks["cases"]),
        "source_headers_only": True, "arrays_read": 0, "organs_validated": False, "model_forwards": 0}
