from collections import Counter, defaultdict
from copy import deepcopy
import csv
import hashlib
import json
import os
from pathlib import Path
import random

from openpyxl import load_workbook

from .records import RELEASE, identity, read_json, signature


POLICY = "common_research_sources"
ROLES = ("candidate_train", "candidate_validation", "predict")


# 2026-12-04，GPT-6，先心代码助手4：标签与HU/定位同存一份私有共同引用，两个模型消费同一科学身份。
def validate_common(manifest):
    if manifest.get("common_cohort_schema") != 1:
        raise ValueError("共同研究队列版本不符")
    if manifest["scientific_identity"] != identity({k: v for k, v in manifest.items() if k != "scientific_identity"}):
        raise ValueError("共同队列的患者、标签、来源、划分或校正合同发生变化")
    from .labels import validate_manifest

    cases = validate_manifest(manifest)
    for case in cases:
        review = manifest["research_references"][case["patient_key"]]
        if (review["labels"]["aaoca_present"] not in (0, 1) or not review["reference"]
                or review["selected_ct_image"] != case["image"] or review["label_policy"] != POLICY):
            raise ValueError("共同标签缺少实际所选CT或研究来源")
        if case["history"]["old_planned_role"] == "candidate_train" and case["role"] != "candidate_train":
            raise ValueError("旧训练患者只能进入新训练组")
        if case["history"]["old_planned_role"] in {"candidate_validation", "predict"}:
            raise ValueError("本次新增队列不得吸收受保护旧验证或测试患者")
    return cases


def clinical_exclusions(formal, clinical, source_audit):
    book = load_workbook(clinical, read_only=True, data_only=True)
    try:
        rows = list(book["English_GT"].iter_rows(values_only=True))
    finally:
        book.close()
    headers = [str(x).strip() if x is not None else "" for x in rows[0]]
    records = [dict(zip(headers, values), excel_row=i) for i, values in enumerate(rows[1:], 2)]
    by_ct = defaultdict(list)
    for row in records:
        key = str(row["CT"]).strip() if row["CT"] is not None else ""
        if key:
            by_ct[key].append(row)
    patient_to_clinical, clinical_to_patient = defaultdict(set), defaultdict(set)
    reasons, evidence = defaultdict(set), {}
    for case in formal["cases"]:
        key = case["source_key"].split("_")[1]
        matched = by_ct.get(key, [])
        patient = str(case["patient"]).strip()
        clinical_patients = {str(row["Patient ID"]).strip() for row in matched if row["Patient ID"] is not None and str(row["Patient ID"]).strip()}
        patient_to_clinical[patient].update(clinical_patients)
        for item in clinical_patients:
            clinical_to_patient[item].add(patient)
        texts = [str(row.get(name) or "").strip().lower() for row in matched
                 for name in [*("Diagnosis " + str(i) for i in range(1, 10)), "Normalized diagnoses"]]
        if any("anomalous aortic origin of a coronary artery" in text or "aaoca" in text for text in texts):
            reasons[patient].add("AAOCA_text_candidate")
        if len({tuple(str(row.get(name) or "").strip() for name in headers if name != "CT") for row in matched}) > 1:
            reasons[patient].add("conflicting_clinical_CT_rows")
        evidence[case["case_id"]] = {"clinical_rows": [row["excel_row"] for row in matched],
            "binding": "project_existing_exact_key_rule", "provider_identity_verified": False}
    conflicts = {key for key, values in patient_to_clinical.items() if len(values) > 1}
    conflicts.update(patient for values in clinical_to_patient.values() if len(values) > 1 for patient in values)
    for patient in conflicts:
        reasons[patient].add("cross_key_patient_identity_conflict")
    for link in source_audit["demographic_candidate_links"]:
        reasons[str(link["chd_patient"])].add("existing_cross_source_demographic_candidate")
    # 候选别名闭包整体排除，避免同一已知临床身份的另一扫描被赋研究阴性。
    changed = True
    while changed:
        before = set(reasons)
        clinical_keys = set().union(*(patient_to_clinical[p] for p in before)) if before else set()
        for key in clinical_keys:
            for patient in clinical_to_patient[key]:
                if patient not in reasons:
                    reasons[patient].add("candidate_clinical_identity_closure")
        changed = set(reasons) != before
    excluded = {case["case_id"]: sorted(reasons[str(case["patient"]).strip()]) for case in formal["cases"] if str(case["patient"]).strip() in reasons}
    return excluded, evidence


def build_common_cohort(config, old_config, base_path, output, data_root, course_root, xu_results, xu_source_root,
                        stu_predictions, clinical, source_audit, imagechd_state, check=False, seed=20261203):
    from .audit import load_frozen
    from .author_direct import archive_members
    from .inputs import save_frozen
    from .intensity_calibration import CALIBRATED_RECIPE
    from .labels import read_label_rows, reviewed_labels, validate_manifest
    from .localization_predictions import collect_corrected_contracts
    from .workflow import generate_run_configs

    source = load_frozen({key: value for key, value in config.items() if key != "localization_predictions_file"})
    old = load_frozen(old_config)
    existing = {case["case_id"]: case for case in source["cases"]}
    old_roles = {case["patient_key"]: case["role"] for case in old["cases"]}
    old_aliases = {alias: case["patient_key"] for case in old["cases"] for alias in (case["patient_key"], *case["aliases"])}
    formal = read_json(config["chd1282_manifest"])
    registered = {case["case_id"]: case for case in formal["cases"]}
    xu_results = Path(xu_results).resolve(strict=True)
    xu = read_json(xu_results / "run.json")
    excluded, evidence = clinical_exclusions(formal, clinical, read_json(source_audit))
    chd_template = next(case for case in source["cases"] if case["dataset"] == "chd1282")
    candidates, excluded_xu = [], {}
    for key, entry in sorted(xu["cases"].items()):
        if key in excluded:
            excluded_xu[key] = excluded[key]
            continue
        row = registered[key]
        case_id = "chd1282_" + key
        if case_id in existing:
            case = deepcopy(existing[case_id])
        else:
            image = Path(config["xu_raw_root"]) / Path(entry["image"]).relative_to(Path(xu_source_root))
            case = {"case_id": case_id, "patient_key": "chd1282:" + str(row["patient"]), "aliases": [], "dataset": "chd1282",
                "image": str(image.resolve(strict=True)), "label": str((xu_results / "cases" / (key + ".nii.gz")).resolve(strict=True)),
                "spacing_xyz": row["spacing_xyz"], "spacing_evidence": row["spacing_evidence"],
                "spatial_binding": deepcopy(chd_template["spatial_binding"]), "source_image_sha256": row["sha256"]["image"],
                "source_registered_patient": str(row["patient"]), "localization": "pending_Xu_binding", "role": "predict"}
            case["source_path_binding"] = {"binding": "registered_Xu_raw", "root": str(Path(config["xu_raw_root"]).resolve())}
            case["source_stat"] = {kind: signature(case[kind]) for kind in ("image", "label")}
            if case["source_stat"]["image"]["bytes"] != row["source_bytes"]["image"]:
                raise ValueError("新增Xu病例原CT大小与正式登记不符")
        case["patient_research_reference"] = {"source_type": "user_attestation", "confirmed_by": "user", "confirmed_on": "2026-12-03",
            "patient_key": case["patient_key"], "aaoca_present": 0, "research_status": "research_negative",
            "reference": "用户确认本次CHD1282采用研究阴性；已排除项目已知/可疑AAOCA与身份冲突", "clinical_binding": evidence[key]}
        case["diagnosis"] = {"aaoca_present": 0, "origin_left": None, "high_risk": None}
        candidates.append(case)
    existing_masks = read_json(config["localization_predictions_file"])["cases"]
    old_train = [case for case in old["cases"] if case["role"] == "candidate_train" and case["case_id"] in existing_masks]
    if Counter(case["dataset"] for case in old_train) != {"aaoca": 24, "imagechd": 22}:
        raise ValueError("旧102定位候选与已审核24/22分母不符")
    for case in old_train:
        current = deepcopy(existing[case["case_id"]])
        if current["image"] != case["image"] or current["patient_key"] != case["patient_key"]:
            raise ValueError("旧训练患者或所选CT与当前来源冲突")
        candidates.append(current)
    fixed_positive = [case for case in candidates if case["dataset"] == "aaoca"]
    negatives = [case for case in candidates if case["dataset"] != "aaoca"]
    desired = round(len(negatives) / 9)
    if desired < len(fixed_positive):
        raise ValueError("当前阴性人数不足以保留旧阳性且达到约10%")
    used = {case["patient_key"] for case in candidates}
    pool = []
    for case in source["cases"]:
        if case["dataset"] != "aaoca" or case["patient_key"] in used or case["case_id"] not in existing_masks:
            continue
        protected = {old_aliases[a] for a in (case["patient_key"], *case["aliases"]) if a in old_aliases}
        if any(old_roles[p] in {"candidate_validation", "predict"} for p in protected):
            continue
        pool.append(deepcopy(case))
    rng = random.Random(seed)
    rng.shuffle(pool)
    need = desired - len(fixed_positive)
    if len(pool) < need:
        raise ValueError("排除受保护患者后AAOCA阳性不足")
    selected = candidates + pool[:need]
    image_hashes = {"imagechd_" + row["case_id"]: row["sha256"]["image"] for row in read_json(config["imagechd_manifest"])["cases"]}
    with Path(config["aaoca_pairs"]).open(encoding="utf-8-sig", newline="") as stream:
        aaoca_hashes = {str(Path(row["ct"]).resolve()): row["ct_sha256"] for row in csv.DictReader(stream)}
    hashes = set()
    for case in selected:
        digest = (case["source_image_sha256"] if case["dataset"] == "chd1282" else image_hashes[case["case_id"]]
                  if case["dataset"] == "imagechd" else aaoca_hashes[str(Path(case["image"]).resolve())])
        if not digest or digest in hashes:
            raise ValueError("共同队列的既存CT摘要缺失或重复")
        hashes.add(digest)
        case["source_image_sha256"] = digest
        case["history"] = {"old_planned_role": old_roles.get(case["patient_key"]), "actual_old_run_exposure": "unknown",
            "segmentation_training_exposure": "unknown", "cross_source_clinical_identity": "not_provider_certified"}
    for positive in (False, True):
        group = sorted((case for case in selected if (case["dataset"] == "aaoca") == positive), key=lambda case: case["case_id"])
        fixed = [case for case in group if case["history"]["old_planned_role"] == "candidate_train"]
        free = [case for case in group if case not in fixed]
        rng.shuffle(free)
        nval, ntest = round(len(group) * 0.15), round(len(group) * 0.15)
        if len(free) < nval + ntest or min(nval, ntest) < 1:
            raise ValueError("患者角色约束下无法形成两类验证和测试")
        for index, case in enumerate(free):
            case["role"] = "candidate_validation" if index < nval else "predict" if index < nval + ntest else "candidate_train"
        for case in fixed:
            case["role"] = "candidate_train"
    manifest = {"schema": 1, "author_release": RELEASE, "common_cohort_schema": 1,
        "implementation_date": "2026-12-04", "implementation_identity": "GPT-6/先心代码助手4", "seed": seed,
        "cases": sorted(selected, key=lambda case: case["case_id"]), "exclusions": excluded_xu,
        "label_scope": "user_attested_research_negative_and_curated_AAOCA_research_positive",
        "identity_scope": "unique_registered_research_patients_not_provider_certified_cross_source_identities"}
    validate_manifest(manifest)
    hu, masks = collect_corrected_contracts(config, manifest, xu_results, xu_source_root, stu_predictions, imagechd_state)
    if len(masks["cases"]) != len(selected):
        raise ValueError("共同候选缺少当前原CT的真实预测定位")
    references = reviewed_labels(read_label_rows(config["diagnoses"]), manifest, "patient_research")
    for case in manifest["cases"]:
        reference = references[case["patient_key"]]
        reference.update(label_policy=POLICY, selected_ct_image=case["image"])
        if case["dataset"] == "chd1282":
            reference.update(review_status="research_negative", source_type="user_attestation")
    manifest.update(intensity_calibration=hu, localization_predictions=masks, research_references=references,
        source_evidence={"clinical": {**signature(clinical), "sha256": hashlib.sha256(Path(clinical).read_bytes()).hexdigest()},
            "source_audit": {**signature(source_audit), "sha256": hashlib.sha256(Path(source_audit).read_bytes()).hexdigest()},
            "previous_manifest": signature(old_config["input_manifest"]), "source_manifest": signature(config["input_manifest"])})
    manifest["scientific_identity"] = identity(manifest)
    validate_common(manifest)
    output, data_root, course_root = map(lambda p: Path(p).resolve(), (output, data_root, course_root))
    if data_root == Path(config["data_root"]).resolve() or course_root == Path(config["course_root"]).resolve():
        raise ValueError("共同实验须使用独立data/course目录")
    local = deepcopy(config)
    for key in ("_reader_to_HU", "intensity_calibration_file", "localization_predictions_file", "diagnosis_sheet"):
        local.pop(key, None)
    local.update(input_manifest=str(output / "cohort.json"), embedded_common_cohort=True, label_policy=POLICY,
        localization_source_policy="model_predictions_only",
        classification_recipe=CALIBRATED_RECIPE, prepared_input_policy="calibrated", training_policy="local_adaptation",
        data_root=str(data_root), state_root=str(course_root), course_root=str(course_root),
        host_memory_fraction=0.95, implementation_date="2026-12-04", seed=seed, prepared_inputs={},
        common_scientific_identity=manifest["scientific_identity"])
    local["classification"] = {"task": "aaoca_present", "prediction_case_ids": [], "precision": "float32"}
    planned = generate_run_configs(local, base_path, output, device="cuda:0", epochs=300, check=True)
    payloads = {output / name: value for name, value in planned["configurations"].items()}
    train = payloads[output / "project.aaoca_present.train.json"]
    train["classification"].update(precision="float32")
    for split in ("validation", "test"):
        author = deepcopy(payloads[output / "project.aaoca_present.preprocess.json"])
        author["classification"].update(device="cpu", gpu_count=1, batch_size=1, author_members=archive_members(config),
            strategy="author_pretrained", experiment_group="author", ensemble_mode="five_initializations", run_directory=str(course_root / "experiments/author"))
        payloads[output / ("project.author." + split + ".json")] = author
    payloads[output / "cohort.json"] = manifest
    total_bytes = sum(len(json.dumps(value, ensure_ascii=False, indent=2).replace("\n", os.linesep).encode("utf-8")) for value in payloads.values())
    if len(payloads) > 6 or total_bytes > 5 * 2**20:
        raise ValueError("共同引用和配置超过6文件/5MiB")
    for path, value in payloads.items():
        if path.exists() and read_json(path) != value:
            raise ValueError("已冻结共同引用/配置不同，拒绝覆盖：" + str(path))
    counts = {role: dict(Counter("positive" if c["dataset"] == "aaoca" else "negative" for c in selected if c["role"] == role)) for role in ROLES}
    if not check:
        for path, value in payloads.items():
            save_frozen(path, value)
    return {"check_only": check, "files": [str(path) for path in payloads], "bytes_estimated": total_bytes,
        "patients": len(selected), "positive": desired, "negative": len(negatives), "counts": counts,
        "old_train_retained": len(old_train), "Xu_candidates": len(xu["cases"]), "Xu_excluded": len(excluded_xu),
        "scientific_identity": manifest["scientific_identity"],
        "Xu_exclusions_sha256": hashlib.sha256(json.dumps(sorted(excluded_xu), ensure_ascii=False, separators=(",", ":")).encode()).hexdigest(),
        "arrays_read": 0, "model_calls": 0,
        "organ_ROI_validated": False, "cross_source_identity_provider_verified": False}
