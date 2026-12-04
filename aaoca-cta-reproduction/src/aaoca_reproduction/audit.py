import csv
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import random

from .records import RELEASE, read_json, signature, write_json
from .exclusions import usable_cases


TASKS = ("aaoca_present", "origin_left", "high_risk")


def read_ct_registry(config):
    with config["aaoca_pairs"].open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(row["status"] != "completed" for row in rows):
        raise ValueError("需要已完成的AAOCA CT登记")
    patients, folders = {}, {}
    for row in rows:
        folder = row["folder_id"]
        if folder not in folders:
            info = read_json(config["aaoca_root"] / folder / "编号信息.json")
            key = str(info["registered_patient_id"])
            aliases = set(json.loads(info["source_patient_row"]["aliases"])) | {key, str(folder)}
            folders[folder] = key, aliases
        key, aliases = folders[folder]
        patient = patients.setdefault(key, {"patient_key": key, "dataset": "aaoca", "aliases": set(), "volumes": []})
        patient["aliases"].update(aliases)
        patient["volumes"].append({"image": row["ct"], "label": row["label"],
                                   "original_volume_id": row["original_volume_id"]})
    return [{**patient, "aliases": sorted(patient["aliases"])} for patient in patients.values()]


def load_frozen(config):
    manifest = read_json(config.get("input_manifest", config["project_root"] / "private" / "manifest.json"))
    if manifest["schema"] != 1 or manifest["author_release"] != RELEASE:
        raise ValueError("冻结清单格式或作者发布版本不匹配")
    if config.get("embedded_common_cohort"):
        from .common_cohort import validate_common
        from .localization_predictions import bind_prediction_localizations

        validate_common(manifest)
        if config["common_scientific_identity"] != manifest["scientific_identity"]:
            raise ValueError("实验配置不属于当前冻结共同队列")
        config["_reader_to_HU"] = manifest["intensity_calibration"]
        return bind_prediction_localizations(manifest, manifest["localization_predictions"], predictions_only=True)
    if config.get("localization_predictions_file"):
        from .localization_predictions import bind_prediction_localizations

        manifest = bind_prediction_localizations(manifest, read_json(config["localization_predictions_file"]),
            predictions_only=config.get("localization_source_policy") == "model_predictions_only")
    return manifest


def imagechd_cases(config):
    imagechd = read_json(config["imagechd_manifest"])
    if imagechd["dataset"] != "imagechd":
        raise ValueError("输入必须是ImageCHD，不能使用CHD1282替代")
    cases = []
    attestation = config.get("imagechd_negative_attestation")
    if attestation is not None:
        stamp = signature(config["imagechd_manifest"])
        if (len(imagechd["cases"]) != attestation["case_count"] or stamp["bytes"] != attestation["manifest_bytes"]
                or stamp["mtime_ns"] != attestation["manifest_mtime_ns"] or attestation["patient_split_authorized"] is not True):
            raise ValueError("用户阴性确认不属于当前ImageCHD登记或未授权监督划分")
    for row in imagechd["cases"]:
        image = config["imagechd_root"] / row["image"]
        label = config["imagechd_root"] / row["label"]
        evidence = row["spacing_evidence"]
        if evidence["source"] != "author_excel" or evidence["array_axis_mapping"] != "J,K,M -> original x,y,z":
            raise ValueError("ImageCHD缺少已登记的作者间距与数组轴证据")
        cases.append({"case_id": "imagechd_" + row["case_id"], "dataset": "imagechd",
                      "patient_key": "imagechd:" + row["case_id"], "aliases": [], "role": "predict",
                      "image": str(image), "label": str(label),
                      "source_stat": {"image": signature(image), "label": signature(label)},
                      "spacing_xyz": row["spacing_xyz"], "spacing_evidence": evidence,
                      "localization": "existing_imagechd_anatomical_annotation",
                      "diagnosis": dict.fromkeys(TASKS), "excluded_sibling_volumes": []})
        if attestation is not None:
            cases[-1]["label_attestation"] = {**attestation, "case_id": cases[-1]["case_id"],
                                               "image_bytes": cases[-1]["source_stat"]["image"]["bytes"]}
            cases[-1]["diagnosis"]["aaoca_present"] = 0
    return cases


def build_manifest(config):
    with config["aaoca_pairs"].open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(row["status"] != "completed" for row in rows):
        raise ValueError("需要已完成的AAOCA CT与定位标签登记")

    @lru_cache(None)
    def patient(folder):
        info = read_json(config["aaoca_root"] / folder / "编号信息.json")
        key = str(info["registered_patient_id"])
        aliases = set(json.loads(info["source_patient_row"]["aliases"])) | {key, str(folder)}
        return key, aliases

    patients = {}
    for row in rows:
        key, aliases = patient(row["folder_id"])
        patients.setdefault(key, {"aliases": set(), "volumes": []})
        patients[key]["aliases"].update(aliases)
        patients[key]["volumes"].append(row)
    keys = sorted(patients)
    hold_count = config["holdout_prediction"]
    held = keys[:hold_count]
    remaining = keys[hold_count:]
    random.Random(config["seed"]).shuffle(remaining)
    ntrain, nval = config["candidate_train"], config["candidate_validation"]
    if len(remaining) < ntrain + nval:
        raise ValueError("AAOCA患者数不足候选分组")
    groups = {"predict": held, "candidate_train": remaining[:ntrain],
              "candidate_validation": remaining[ntrain:ntrain + nval]}
    seen_aliases = {}
    cases = []
    for role, selected in groups.items():
        for key in selected:
            person = patients[key]
            for alias in person["aliases"]:
                if alias in seen_aliases and seen_aliases[alias] != key:
                    raise ValueError("候选患者存在未解决的编号别名冲突")
                seen_aliases[alias] = key
            row = min(person["volumes"], key=lambda x: x["original_volume_id"])
            image, label = Path(row["ct"]), Path(row["label"])
            cases.append({"case_id": "aaoca_" + key, "dataset": "aaoca", "patient_key": key,
                          "aliases": sorted(person["aliases"]), "role": role,
                          "image": str(image), "label": str(label),
                          "source_stat": {"image": signature(image), "label": signature(label)},
                          "spacing_xyz": None, "localization": "existing_totalsegmentator_2.18.0",
                          "diagnosis": dict.fromkeys(TASKS),
                          "excluded_sibling_volumes": [x["original_volume_id"] for x in person["volumes"]
                                                       if x is not row]})
    cases.extend(imagechd_cases(config))
    if len({row["case_id"] for row in cases}) != len(cases):
        raise ValueError("病例编号重复")
    return {"schema": 1, "author_release": RELEASE, "seed": config["seed"],
            "source": {"aaoca": signature(config["aaoca_pairs"]),
                       "imagechd": signature(config["imagechd_manifest"])},
            "aaoca_available_volumes": len(rows), "aaoca_available_patients": len(patients),
            "groups": dict(Counter(row["role"] for row in cases)), "cases": cases,
            "status": "candidates_with_unknown_diagnosis", "patient_aliases_disjoint": True}


def save_audit(config):
    manifest = build_manifest(config)
    root = config["project_root"]
    target = root / "private" / "manifest.json"
    if target.exists() and read_json(target) != manifest:
        raise ValueError("候选清单已冻结，输入或分组变化时须明确建立新任务")
    if not target.exists():
        write_json(target, manifest)
    template = root / "private" / "diagnosis-template.csv"
    if not template.exists():
        with template.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["patient_key", *TASKS, "reviewer", "reference", "review_status", "ct_matched"])
            writer.writeheader()
            writer.writerows({"patient_key": row["patient_key"]} for row in manifest["cases"]
                             if row["dataset"] == "aaoca")
    summary = {k: manifest[k] for k in ("aaoca_available_volumes", "aaoca_available_patients", "groups",
                                       "patient_aliases_disjoint", "author_release", "status")}
    summary.update(imagechd_cases=sum(row["dataset"] == "imagechd" for row in manifest["cases"]),
                   aaoca_holdout_patients=config["holdout_prediction"],
                   confirmed_diagnostic_labels=dict.fromkeys(TASKS, 0), confirmed_normal_controls=0,
                   training_updates=0, full_classification_prediction=False)
    write_json(root / "reports" / "audit.json", summary)
    return manifest, summary


def check_training(config, manifest):
    path = config["diagnoses"]
    if path is None:
        return {"ready": False, "reason": "尚未通过diagnoses绑定诊断表；已有整理成果需指定实际路径",
                "confirmed_diagnostic_labels": dict.fromkeys(TASKS, 0), "training_updates": 0}
    from .labels import read_label_rows, reviewed_labels

    policy = config.get("label_policy", "confirmed")
    reviews = reviewed_labels(read_label_rows(path, config.get("diagnosis_sheet")), manifest, policy,
                               aaoca_root=config["aaoca_root"])
    usable, exclusions = usable_cases(manifest["cases"], config)
    patients = {row["patient_key"]: row for row in usable}
    counts = {task: {role: Counter() for role in ("candidate_train", "candidate_validation")} for task in TASKS}
    for key, review in reviews.items():
        if key not in patients:
            continue
        for task in TASKS:
            value = review["labels"][task]
            if value is None:
                continue
            role = patients[key]["role"]
            if role in counts[task]:
                counts[task][role][value] += 1
    ready = {task: all(set(counts[task][role]) == {0, 1} for role in counts[task]) for task in TASKS}
    active = config.get("active_tasks", list(TASKS))
    if not isinstance(active, list) or not active or not set(active).issubset(TASKS):
        raise ValueError("active_tasks须为非空且已知的任务列表")
    research = {task: {role: {"0": 0, "1": 0, "unknown": 0, "conflict": 0,
                              "ct_unmatched_labeled": 0} for role in ("candidate_train", "candidate_validation", "predict")}
                for task in TASKS}
    for key, case in patients.items():
        review = reviews.get(key)
        for task in TASKS:
            record = research[task][case["role"]]
            value = review["research_labels"][task] if review else None
            certainty = review["certainty"].get(task) if review else None
            record[str(value) if value is not None else "conflict" if certainty == "conflict" else "unknown"] += 1
            if value is not None and not review["ct_bindings"][task]["ct_matched"]:
                record["ct_unmatched_labeled"] += 1
    missing = {task: {role: sorted({0, 1} - set(counts[task][role])) for role in counts[task]}
               for task in TASKS}
    return {"ready": all(ready[task] for task in active), "active_tasks": active, "ready_by_task": ready, "counts": counts,
            "localization_exclusions": exclusions,
            "ct_binding_states": dict(Counter(review["ct_binding_state"] for review in reviews.values())),
            "ct_binding_states_by_task": {task: dict(Counter(review["ct_bindings"][task]["ct_binding_state"]
                                                             for review in reviews.values())) for task in TASKS},
            "label_policy": policy, "research_label_counts": research, "missing_classes": missing,
            "reason": "各任务独立判定；所选策略的训练和验证须各有CT匹配的0/1，不因其他任务未知而阻止该任务"}
