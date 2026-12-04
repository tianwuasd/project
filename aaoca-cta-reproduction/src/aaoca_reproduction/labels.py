import csv
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path, PurePosixPath

from .exclusions import usable_cases


TASKS = ("aaoca_present", "origin_left", "high_risk")
COLUMNS = ("patient_key", *TASKS, "reviewer", "reference", "review_status", "ct_matched")
CERTAINTY_COLUMNS = dict(zip(TASKS, ("aaoca_certainty", "origin_certainty", "risk_certainty")))
POLICIES = ("confirmed", "document_explicit", "research_sources", "patient_research", "independent_ct_diagnosis", "reused_patient_research", "corrected_research_sources", "common_research_sources")
TASK_PREFIXES = dict(zip(TASKS, ("aaoca", "origin", "risk")))


def _text(value):
    return "" if value is None else str(value).strip()


def _table(headers, values):
    headers = [_text(value) for value in headers]
    if len(headers) != len(set(headers)) or not set(COLUMNS).issubset(headers):
        raise ValueError("诊断表需要唯一的完整canonical列名")
    result = []
    for values_row in values:
        if not any(_text(value) for value in values_row):
            continue
        if len(values_row) != len(headers):
            raise ValueError("诊断表行宽与列名数量不一致")
        row = dict(zip(headers, values_row))
        if _text(row.get("source_type")) and not set(CERTAINTY_COLUMNS.values()).issubset(headers):
            raise ValueError("研究标签表须提供三个任务各自的确定程度")
        result.append(row)
    return result


def read_label_rows(path, sheet=None):
    path = Path(path)
    if path.suffix.lower() == ".json":
        from .common_cohort import validate_common
        from .records import read_json

        if sheet is not None:
            raise ValueError("共同队列JSON不支持工作表参数")
        validate_common(read_json(path))
        return []
    if path.suffix.lower() == ".csv":
        if sheet is not None:
            raise ValueError("CSV不支持工作表参数")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            headers = next(reader)
            if {"patient_id", "Admission Num", "Inpatient Num", "aaoca_status", "aaoca_subtype",
                    "comorbidity_exclusion", "CT_status"}.issubset(headers):
                if len(headers) != len(set(headers)):
                    raise ValueError("患者级研究CSV列名重复")
                result = []
                for values in reader:
                    if len(values) != len(headers):
                        raise ValueError("患者级研究CSV行宽不匹配")
                    result.append(dict(zip(headers, values)))
                return result
            return _table(headers, reader)
    if path.suffix.lower() not in {".xlsx", ".xlsm"}:
        raise ValueError("诊断表仅支持CSV、XLSX或XLSM")
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=False)
    if sheet is None and {"data", "evidence", "definitions"}.issubset(workbook.sheetnames):
        sheet = "data"
    if sheet is None and len(workbook.sheetnames) != 1:
        workbook.close()
        raise ValueError("多工作表诊断文件必须明确指定diagnosis_sheet")
    try:
        worksheet = workbook[sheet] if sheet is not None else workbook.active
        values = worksheet.iter_rows(values_only=True)
        return _table(next(values), values)
    finally:
        workbook.close()


def imagechd_attestation(case):
    value = case.get("label_attestation")
    if value is None:
        return None
    if (case["dataset"] != "imagechd" or value["source_type"] != "user_attestation"
            or value["task"] != "aaoca_present" or value["value"] != 0
            or value["case_id"] != case["case_id"] or value["confirmed_by"] != "user"
            or value["patient_split_authorized"] is not True
            or value["image_bytes"] != case["source_stat"]["image"]["bytes"]
            or not _text(value["reference"]) or not _text(value["statement"]) or not _text(value["confirmed_on"])):
        raise ValueError("ImageCHD用户阴性确认须具备实际病例、输入大小及明确来源")
    return value


def validate_manifest(manifest):
    cases = manifest["cases"]
    patients, aliases, case_ids = set(), {}, set()
    for case in cases:
        patient = _text(case["patient_key"])
        if not patient or patient in patients or case["case_id"] in case_ids:
            raise ValueError("冻结清单必须患者唯一且病例标识唯一")
        patients.add(patient)
        case_ids.add(case["case_id"])
        if case["role"] not in {"candidate_train", "candidate_validation", "predict"}:
            raise ValueError("冻结清单含未知角色")
        if case["dataset"] not in {"aaoca", "imagechd", "chd1282"}:
            raise ValueError("冻结清单含未知数据集")
        if case["dataset"] == "imagechd" and case["role"] != "predict" and not case.get("patient_research_reference") and imagechd_attestation(case) is None:
            raise ValueError("ImageCHD监督角色须有显式用户阴性确认")
        independent = (case["role"] == "predict" and case.get("evaluation_reference", {}).get("schema") == "independent-ct-diagnosis-v1")
        if case["dataset"] == "chd1282" and not case.get("patient_research_reference") and not independent:
            raise ValueError("CHD1282须有本次患者级研究参考来源")
        for alias in [patient, *case["aliases"]]:
            alias = _text(alias)
            if not alias or (alias in aliases and aliases[alias] != patient):
                raise ValueError("冻结清单存在空别名或患者别名冲突")
            aliases[alias] = patient
    return cases


def ct_volume_binding(row, case, aaoca_root, task=None):
    prefix = TASK_PREFIXES[task] if task is not None else None
    task_columns = prefix is not None and (prefix + "_ct_matched" in row or prefix + "_matched_ct_images" in row)
    declared = _text(row[prefix + "_ct_matched"] if task_columns else row["ct_matched"]).lower() in {"true", "1"}
    raw = _text(row[prefix + "_matched_ct_images"] if task_columns else row.get("matched_ct_images"))
    images = json.loads(raw) if raw else []
    if not isinstance(images, list) or any(not isinstance(item, str) or not item for item in images):
        raise ValueError("matched_ct_images须为具体CT相对路径的JSON数组")
    normalized = []
    for item in images:
        path = PurePosixPath(item)
        if path.is_absolute() or ".." in path.parts or ":" in item or "\\" in item:
            raise ValueError("配对CT必须使用AAOCA数据根内的正斜杠相对路径")
        normalized.append(path.as_posix())
    selected = None
    available = set()
    if aaoca_root is not None:
        root = Path(aaoca_root).resolve()
        if case.get("image"):
            selected = Path(case["image"]).resolve().relative_to(root).as_posix()
            available.add(selected)
        for volume in case.get("volumes", []):
            available.add(Path(volume["image"]).resolve().relative_to(root).as_posix())
    reference = _text(row.get("ct_match_reference"))
    if task_columns:
        references = json.loads(reference)
        if not isinstance(references, dict) or prefix not in references:
            raise ValueError("逐任务ct_match_reference须包含aaoca/origin/risk键")
        value = references[prefix]
        if not isinstance(value, list):
            raise ValueError("逐任务CT参考须为JSON数组")
        reference = json.dumps(value, ensure_ascii=False) if value else ""
    legacy_schema = set(COLUMNS).issubset(row) and set(row).issubset({*COLUMNS, "source_type"})
    if legacy_schema and not _text(row.get("source_type")) and declared and _text(row["review_status"]) == "confirmed":
        if not _text(row["reviewer"]) or not _text(row["reference"]):
            raise ValueError("旧confirmed标签必须提供真实reviewer及reference")
        if case.get("image"):
            return {"ct_match_declared": True, "ct_matched": True, "available_ct_matched": True,
                    "selected_ct_image": selected if aaoca_root is not None else str(case["image"]),
                    "matched_ct_images": [selected] if selected is not None else [],
                    "ct_match_reference": "legacy_confirmed_attestation: " + _text(row["reference"]),
                    "ct_binding_state": "legacy_confirmed_attestation"}
    valid = declared and bool(reference) and bool(normalized) and aaoca_root is not None
    current = valid and selected is not None and selected in normalized
    state = ("not_declared_matched" if not declared else "missing_volume_binding" if not normalized
             else "missing_pairing_reference" if not reference else "missing_dataset_root" if aaoca_root is None
             else "no_selected_volume" if selected is None else "selected_volume_matched" if current
             else "selected_volume_not_matched")
    return {"ct_match_declared": declared, "ct_matched": current,
            "available_ct_matched": valid and bool(available.intersection(normalized)),
            "selected_ct_image": selected, "matched_ct_images": normalized,
            "ct_match_reference": reference, "ct_binding_state": state}


def reviewed_labels(rows, manifest, policy="confirmed", registry=None, aaoca_root=None):
    if policy not in POLICIES:
        raise ValueError("未知分类标签策略")
    if policy == "common_research_sources":
        result = deepcopy(manifest["research_references"])
        for case in validate_manifest(manifest):
            review = result[case["patient_key"]]
            if review["label_policy"] != policy or review["selected_ct_image"] != case["image"]:
                raise ValueError("共同研究真值与当前患者/CT不符")
        return result
    if policy == "patient_research":
        return patient_research_labels(rows, manifest)
    if policy == "corrected_research_sources":
        # 新校正实验只复用已核AAOCA研究标签和ImageCHD确认，CHD来源不自动赋阴性。
        selected = {**manifest, "cases": [case for case in manifest["cases"] if case["dataset"] in {"aaoca", "imagechd"}]}
        result = patient_research_labels(rows, selected)
        for review in result.values():
            review["label_policy"] = policy
        return result
    if policy == "reused_patient_research":
        if any(case["dataset"] not in {"aaoca", "imagechd"} for case in manifest["cases"]):
            raise ValueError("复用研究队列仅采用已有明确AAOCA研究阳性和ImageCHD用户确认阴性")
        result = patient_research_labels(rows, manifest)
        for reference in result.values():
            reference["label_policy"] = policy
        return result
    if policy == "independent_ct_diagnosis":
        return independent_ct_labels(rows, manifest)
    aliases = {}
    cases = validate_manifest(manifest) if registry is None else registry
    seen = set()
    for case in cases:
        if case["dataset"] == "aaoca":
            if not _text(case["patient_key"]) or case["patient_key"] in seen:
                raise ValueError("患者登记主编号为空或重复")
            seen.add(case["patient_key"])
            for alias in (case["patient_key"], *case["aliases"]):
                if _text(alias) in aliases and aliases[_text(alias)] != case["patient_key"]:
                    raise ValueError("患者登记别名冲突")
                aliases[_text(alias)] = case["patient_key"]
    result = {}
    patients = {case["patient_key"]: case for case in cases if case["dataset"] == "aaoca"}
    for row in rows:
        patient = aliases.get(_text(row["patient_key"]))
        if patient is None:
            continue
        if patient in result:
            raise ValueError("诊断表存在重复患者标识")
        status = _text(row["review_status"])
        binding = ct_volume_binding(row, patients[patient], aaoca_root)
        bindings = {task: ct_volume_binding(row, patients[patient], aaoca_root, task) for task in TASKS}
        reviewer, reference = _text(row["reviewer"]), _text(row["reference"])
        source_type = _text(row.get("source_type"))
        confirmed_raw = dict.fromkeys(TASKS)
        if status == "confirmed" and any(item["ct_matched"] for item in bindings.values()) and source_type in {"", "clinical_review"}:
            if not reviewer or not reference:
                raise ValueError("确认标签必须提供reviewer及reference")
            for task in TASKS:
                value = _text(row[task])
                if value and value not in {"0", "1"}:
                    raise ValueError("确认标签仅允许空白、0或1")
                confirmed_raw[task] = int(value) if value else None
            if confirmed_raw["aaoca_present"] != 1 and any(confirmed_raw[task] is not None for task in TASKS[1:]):
                raise ValueError("起源及风险标签仅允许用于已确认AAOCA阳性病例")
        research = dict.fromkeys(TASKS)
        certainty = {}
        if source_type:
            if source_type not in {"document_explicit", "clinical_review", "unknown"}:
                raise ValueError("未知标签来源类型")
            if _text(row["ct_matched"]).lower() not in {"true", "false", "1", "0", "unknown", ""}:
                raise ValueError("研究表ct_matched须为true/false/unknown或空白")
            for task, column in CERTAINTY_COLUMNS.items():
                level = _text(row[column])
                if level not in {"explicit", "uncertain", "unknown", "conflict"}:
                    raise ValueError("任务确定程度须为explicit/uncertain/unknown/conflict")
                certainty[task] = level
                value = _text(row[task])
                if value.lower() in {"", "unknown"}:
                    continue
                if value not in {"0", "1"} or level != "explicit" or source_type == "unknown" or not reference:
                    raise ValueError("任务0/1须有明确原文确定程度及可追溯来源")
                if source_type == "document_explicit":
                    research[task] = int(value)
            if research["aaoca_present"] != 1 and any(research[task] is not None for task in TASKS[1:]):
                raise ValueError("起源及风险研究标签仅适用于文书明确AAOCA阳性")
            if any(value is not None for value in research.values()):
                references = json.loads(reference)
                if not isinstance(references, list) or not references or any(
                        not isinstance(item, dict) or not item for item in references):
                    raise ValueError("文书来源reference须为非空JSON对象数组")
            if _text(row.get("coronary_artery")) in {"multiple", "conflict"} and research["origin_left"] is not None:
                raise ValueError("多支或冲突异常冠脉不能强行编码单侧起源")
        selected = research if policy in {"document_explicit", "research_sources"} and source_type == "document_explicit" else confirmed_raw
        labels = {task: selected[task] if bindings[task]["ct_matched"] else None for task in TASKS}
        confirmed = {task: confirmed_raw[task] if bindings[task]["ct_matched"] else None for task in TASKS}
        result[patient] = {"labels": labels, "confirmed_labels": confirmed, "confirmed_raw_labels": confirmed_raw, "research_labels": research,
                           "reviewer": reviewer, "reference": reference,
                           "ct_match_status": row.get("ct_match_status", row["ct_matched"]),
                           "review_status": status, "source_type": source_type, "certainty": certainty,
                           "label_policy": policy, "source_fields": dict(row), "ct_bindings": bindings,
                           "reference_positive_aaoca": selected["aaoca_present"] == 1,
                           "confirmed_positive_aaoca": confirmed_raw["aaoca_present"] == 1, **binding}
    if policy == "research_sources":
        for case in cases:
            if case["dataset"] != "imagechd":
                continue
            attestation = imagechd_attestation(case)
            if attestation is None:
                continue
            labels = {"aaoca_present": 0, "origin_left": None, "high_risk": None}
            reference = json.dumps(attestation, ensure_ascii=False)
            bindings = {task: {"ct_match_declared": task == "aaoca_present", "ct_matched": task == "aaoca_present",
                        "available_ct_matched": task == "aaoca_present", "selected_ct_image": case["image"],
                        "matched_ct_images": [case["image"]] if task == "aaoca_present" else [],
                        "ct_match_reference": reference,
                        "ct_binding_state": "user_attested_frozen_input" if task == "aaoca_present" else "not_applicable"}
                        for task in TASKS}
            result[case["patient_key"]] = {"labels": labels, "research_labels": labels,
                "confirmed_labels": dict.fromkeys(TASKS), "confirmed_raw_labels": dict.fromkeys(TASKS),
                "reviewer": "", "reference": reference, "ct_match_status": "user_attested_dataset_case",
                "review_status": "user_attested", "source_type": "user_attestation",
                "certainty": {"aaoca_present": "explicit", "origin_left": "not_applicable", "high_risk": "not_applicable"},
                "label_policy": policy, "source_fields": deepcopy(attestation), "ct_bindings": bindings,
                "reference_positive_aaoca": False, "confirmed_positive_aaoca": False, **bindings["aaoca_present"]}
    return result


def independent_ct_labels(rows, manifest):
    cases = validate_manifest(manifest)
    if any(case["role"] != "predict" for case in cases):
        raise ValueError("独立CT诊断策略仅允许用于预测评价")
    indexed = {}
    for row in rows:
        key = _text(row["patient_key"])
        if not key or key in indexed:
            raise ValueError("独立诊断表患者标识为空或重复")
        indexed[key] = row
    result = {}
    for case in cases:
        row = indexed.get(case["patient_key"])
        if row is None:
            continue
        if _text(row["case_id"]) != case["case_id"]:
            raise ValueError("独立诊断表病例与所选CT病例不符")
        value = _text(row["aaoca_present"])
        if value not in {"", "unknown", "0", "1"}:
            raise ValueError("独立诊断值只允许0、1或未知")
        certainty = _text(row["aaoca_certainty"])
        if certainty not in {"explicit", "uncertain", "unknown", "conflict"}:
            raise ValueError("独立诊断须保留实际确定程度")
        matched = json.loads(_text(row["matched_ct_images"]) or "[]")
        if not isinstance(matched, list) or any(not isinstance(name, str) or not name or PurePosixPath(name).is_absolute()
                or ".." in PurePosixPath(name).parts or ":" in name or "\\" in name for name in matched):
            raise ValueError("独立诊断CT对应须为所属数据根内的相对路径数组")
        source = _text(row.get("source_type"))
        reference = _text(row["reference"])
        ct_reference = _text(row["ct_match_reference"])
        status = _text(row["ct_matched"]).lower()
        if status not in {"true", "1", "false", "0", "unknown", ""}:
            raise ValueError("独立诊断CT对应状态无效")
        selected = case["evaluation_reference"]["selected_relative_ct"]
        bound = status in {"true", "1"} and selected in matched and bool(ct_reference)
        known = value in {"0", "1"} and certainty == "explicit" and source in {"clinical_review", "document_explicit"} and bound
        if known:
            for text_reference in (reference, ct_reference):
                evidence = json.loads(text_reference)
                if not isinstance(evidence, list) or not evidence or any(not isinstance(item, dict) or not item for item in evidence):
                    raise ValueError("适用诊断及CT配对须各有非空来源对象数组")
            if source == "clinical_review" and not _text(row["reviewer"]):
                raise ValueError("临床复核诊断须保留实际复核者")
        labels = {"aaoca_present": int(value) if known else None, "origin_left": None, "high_risk": None}
        confirmed = labels if known and source == "clinical_review" and _text(row["review_status"]) == "confirmed" else dict.fromkeys(TASKS)
        binding = {"ct_matched": bound, "selected_ct_image": case["image"], "matched_ct_images": matched,
                   "ct_match_reference": ct_reference, "ct_binding_state": "selected_volume_matched" if bound else "unverified"}
        result[case["patient_key"]] = {"labels": labels, "confirmed_labels": confirmed,
            "label_policy": "independent_ct_diagnosis", "source_type": source, "reference": reference,
            "certainty": {"aaoca_present": certainty}, "review_status": row["review_status"],
            "reference_positive_aaoca": labels["aaoca_present"] == 1, "confirmed_positive_aaoca": confirmed["aaoca_present"] == 1,
            "ct_match_status": status, "ct_bindings": {"aaoca_present": binding}, **binding}
    return result


def patient_research_labels(rows, manifest):
    indexed = {}
    for row in rows:
        key = _text(row["patient_id"])
        if not key or key in indexed:
            raise ValueError("新CSV的patient_id为空或重复")
        indexed[key] = row
    result = {}
    for case in validate_manifest(manifest):
        reference = case["patient_research_reference"]
        source_type = reference["source_type"]
        if not _text(reference["reference"]) or reference["patient_key"] != case["patient_key"]:
            raise ValueError("患者级研究来源缺少参考或病例对应")
        labels = dict.fromkeys(TASKS)
        if case["dataset"] == "aaoca":
            if source_type != "curated_patient_csv":
                raise ValueError("AAOCA阳性须来自新患者级研究CSV")
            row = indexed[reference["source_row_id"]]
            if (row["aaoca_status"] != "confirmed" or row["comorbidity_exclusion"] != "not_flagged"
                    or row["CT_status"] != "Performed"
                    or not set((_text(row["Admission Num"]), _text(row["Inpatient Num"]))).intersection(case["aliases"])):
                raise ValueError("新CSV状态或实际患者映射不满足已批准的研究纳入条件")
            labels.update(aaoca_present=1, origin_left={"R-AAOCA": 0, "L-AAOCA": 1}.get(row["aaoca_subtype"]))
        else:
            if (source_type != "user_attestation" or reference["confirmed_by"] != "user"
                    or reference["aaoca_present"] != 0 or not reference["confirmed_on"]):
                raise ValueError("阴性来源须保留用户对相应数据集的明确确认")
            labels["aaoca_present"] = 0
        bindings = {task: {"ct_matched": False, "available_ct_matched": False,
                    "selected_ct_image": case["image"], "matched_ct_images": [],
                    "ct_match_reference": None,
                    "ct_binding_state": "patient_level_research_selected_scan_same_study_unverified"}
                    for task in TASKS}
        result[case["patient_key"]] = {"labels": labels, "research_labels": labels,
            "confirmed_labels": dict.fromkeys(TASKS), "confirmed_raw_labels": dict.fromkeys(TASKS),
            "label_policy": "patient_research", "source_type": source_type,
            "reference": reference["reference"], "review_status": "patient_level_research", "reviewer": "",
            "certainty": {task: "explicit" if value is not None else "unknown" for task, value in labels.items()},
            "source_fields": deepcopy(reference), "ct_bindings": bindings,
            "supervision_scope": "patient_level_label_on_selected_scan_not_study_confirmed",
            "reference_positive_aaoca": labels["aaoca_present"] == 1, "confirmed_positive_aaoca": False,
            "ct_match_status": "same_study_unverified", **bindings["aaoca_present"]}
    return result


def summarize_registry_labels(rows, registry, manifest, aaoca_root=None):
    selected = {case["patient_key"]: case["image"] for case in validate_manifest(manifest) if case["dataset"] == "aaoca"}
    candidates = [{**patient, **({"image": selected[patient["patient_key"]]} if patient["patient_key"] in selected else {})}
                  for patient in registry]
    reviews = reviewed_labels(rows, manifest, "document_explicit", registry=candidates, aaoca_root=aaoca_root)
    frozen_roles = {case["patient_key"]: case["role"] for case in validate_manifest(manifest)
                    if case["dataset"] == "aaoca"}
    groups = {}
    for patient in registry:
        key = patient["patient_key"]
        role = frozen_roles.get(key, "outside_existing_freeze")
        counts = groups.setdefault(role, {task: {"0": 0, "1": 0, "unknown": 0, "conflict": 0,
                                               "ct_matched_0": 0, "ct_matched_1": 0,
                                               "available_ct_labeled": 0,
                                               "available_ct_0": 0, "available_ct_1": 0,
                                               "ct_unmatched_labeled": 0} for task in TASKS})
        review = reviews.get(key)
        for task in TASKS:
            value = review["research_labels"][task] if review else None
            level = review["certainty"].get(task) if review else None
            counts[task][str(value) if value is not None else "conflict" if level == "conflict" else "unknown"] += 1
            if value is not None:
                task_binding = review["ct_bindings"][task]
                counts[task]["available_ct_labeled"] += int(task_binding["available_ct_matched"])
                counts[task]["available_ct_" + str(value)] += int(task_binding["available_ct_matched"])
                counts[task]["ct_matched_" + str(value) if task_binding["ct_matched"] else "ct_unmatched_labeled"] += 1
    return {"ct_patients": len(registry), "matched_label_patients": len(reviews),
            "ct_binding_states": dict(Counter(review["ct_binding_state"] for review in reviews.values())),
            "ct_binding_states_by_task": {task: dict(Counter(review["ct_bindings"][task]["ct_binding_state"]
                                                             for review in reviews.values())) for task in TASKS},
            "unmatched_registry_patients": len(registry) - len(reviews), "groups": groups,
            "scope": "all registered CT patients; existing freeze unchanged; no new split assigned"}


def task_partitions(config, manifest, task):
    if task not in TASKS:
        raise ValueError("未知分类任务")
    if config.get("diagnoses") is None:
        raise ValueError("分类需要明确提供diagnoses诊断表")
    cases, _ = usable_cases(validate_manifest(manifest), config)
    policy = config.get("label_policy", "confirmed")
    reviewed = reviewed_labels(read_label_rows(config["diagnoses"], config.get("diagnosis_sheet")), manifest, policy,
                               aaoca_root=config["aaoca_root"])
    partitions = {"candidate_train": [], "candidate_validation": []}
    for case in cases:
        review = reviewed.get(case["patient_key"])
        if case["role"] not in partitions or review is None:
            continue
        target = review["labels"][task]
        if (policy in {"patient_research", "corrected_research_sources", "common_research_sources"} or review["ct_bindings"][task]["ct_matched"]) and target in (0, 1):
            item = deepcopy(case)
            item["target"] = target
            if policy in {"document_explicit", "research_sources", "patient_research", "corrected_research_sources", "common_research_sources"} or review["ct_binding_state"] == "legacy_confirmed_attestation":
                item["label_provenance"] = {key: review[key] for key in
                    ("label_policy", "source_type", "reference", "certainty", "review_status", "reviewer", "ct_matched", "ct_match_status",
                     "selected_ct_image", "matched_ct_images", "ct_match_reference", "ct_binding_state")}
                item["label_provenance"]["task_ct_binding"] = review["ct_bindings"][task]
            partitions[case["role"]].append(item)
    for partition in partitions.values():
        if config.get("run_purpose") == "smoke":
            case_limit = config.get("smoke_case_limit", 2)
            if case_limit not in (2, 3) or not partition or len(cases) > case_limit or not 1 <= config["classification"].get("max_update_attempts", 0) <= 2:
                raise ValueError("小测须在明确的两例或三例范围及最多两次更新内，训练和验证均需真实病例")
            continue
        if {item["target"] for item in partition} != {0, 1}:
            raise ValueError("任务" + task + "按" + policy + "策略的训练集与验证集须各有CT匹配的0/1两类")
    return partitions["candidate_train"], partitions["candidate_validation"]


def export_confirmed_labels(config, manifest, output):
    source = config.get("diagnoses")
    if source is None:
        raise ValueError("需先指定含明确人工复核字段的canonical CSV或Excel表")
    reviewed = reviewed_labels(read_label_rows(source, config.get("diagnosis_sheet")), manifest,
                               aaoca_root=config["aaoca_root"])
    output = Path(output).resolve()
    private = (Path(config["project_root"]) / "private").resolve()
    if output == private or not output.is_relative_to(private):
        raise ValueError("确认标签表必须存于本任务private目录")
    if output.exists():
        raise FileExistsError("确认标签输出已经存在，拒绝覆盖")
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(COLUMNS)
    for item in reviewed.values():
        for field in item["source_fields"]:
            if field not in fields:
                fields.append(field)
    with output.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for patient, item in reviewed.items():
            writer.writerow({**item["source_fields"], "patient_key": patient, **item["confirmed_raw_labels"]})
    return {"path": str(output), "patients": len(reviewed),
            "confirmed_by_task": {task: sum(v["confirmed_labels"][task] is not None for v in reviewed.values()) for task in TASKS}}
