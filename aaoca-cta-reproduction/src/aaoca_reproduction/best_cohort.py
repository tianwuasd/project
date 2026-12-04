from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from .inputs import save_frozen
from .labels import independent_ct_labels, read_label_rows, reviewed_labels, validate_manifest
from .records import identity, read_json, signature


# 2026-12-02，GPT-6，先心代码助手4：旧模型的新独立评价集合。
def identity_evidence(row):
    status = row["identity_status"]
    if status not in {"verified", "unknown", "conflict"}:
        raise ValueError("患者身份状态须为verified、unknown或conflict")
    aliases = json.loads(row["identity_aliases"] or "[]")
    if not isinstance(aliases, list) or any(not isinstance(item, str) or not item.strip() for item in aliases):
        raise ValueError("身份别名须为明确患者标识的JSON字符串数组")
    if status == "verified":
        references = json.loads(row["identity_reference"])
        if not isinstance(references, list) or not references or any(not isinstance(item, dict) or not item for item in references):
            raise ValueError("已核实患者身份须有实际来源对象数组")
    return status, set(aliases)


def content_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluation_identity(manifest, selected, threshold, exclusion_basis):
    if type(threshold) not in {float, int} or not 0 <= threshold <= 1:
        raise ValueError("独立评价阈值须为0到1之间的有限值")
    return identity({"schema": "best-evaluation-inputs-v1", "author_release": manifest["author_release"],
        "cases": [{**case, "aliases": sorted(case["aliases"])} for case in manifest["cases"]],
        "prediction_case_ids": list(selected), "decision_threshold": threshold,
        "task": "aaoca_present", "evaluation_role": "test", "exclusion_basis": exclusion_basis})


def prediction_input_contract(config, mode):
    if mode not in {"prepared", "direct"}:
        raise ValueError("预测输入方式须为prepared或direct")
    result = {"mode": mode}
    if mode == "direct":
        if config["classification_recipe"] != "canonical_ras_v1":
            raise ValueError("直接旧best评价须采用明确的统一RAS本地适配")
        result.update(execution="direct_in_memory_v1", calibration_scale=1, calibration_offset=0,
            parameters={key: config.get(key) for key in ("classification_recipe", "roi_mm", "offset_index_mm",
                "offset_ras_mm", "imagechd_orientation_policy", "training_policy", "prepared_input_policy")})
    return result


def validate_evaluation(config, manifest, plan, run, best):
    settings = config["classification"]
    if plan["schema"] != "best-new-cohort-v2" or settings["task"] != "aaoca_present" or settings["evaluation_role"] != "test":
        raise ValueError("独立评价计划版本或任务范围不符")
    if settings["decision_threshold"] != plan["decision_threshold"]:
        raise ValueError("独立评价配置与冻结计划的阈值不同")
    if Path(config["diagnoses"]).resolve() != Path(plan["diagnoses"]["path"]).resolve():
        raise ValueError("独立评价诊断文件路径发生变化")
    if (run / "run.json").resolve() != Path(plan["prior_run"]["path"]).resolve() or signature(best) != plan["best"]:
        raise ValueError("独立评价旧模型或训练记录路径发生变化")
    basis = plan["exclusion_basis"]
    if bool(basis.get("allow_previous_patients", False)) != (config.get("label_policy") == "reused_patient_research"):
        raise ValueError("旧病例复用策略与冻结评价合同不一致")
    if "prediction_input_contract" in basis and prediction_input_contract(config, settings.get("prediction_input_mode", "prepared")) != basis["prediction_input_contract"]:
        raise ValueError("直接或缓存输入方式及数值参数与冻结合同不符")
    actual = {**basis, "best": signature(best), "previous_manifest_sha256": content_sha256(plan["previous_manifest"]["path"]),
        "prior_run_sha256": content_sha256(run / "run.json"), "diagnoses_sha256": content_sha256(config["diagnoses"])}
    if actual != basis:
        raise ValueError("独立评价诊断、旧清单或旧训练记录的内容发生变化")
    current = evaluation_identity(manifest, settings["prediction_case_ids"], settings["decision_threshold"], actual)
    if current != plan["evaluation_identity"] or current != manifest["evaluation_identity"]:
        raise ValueError("独立评价的病例、患者别名、CT、阈值或排除依据发生变化")
    return current


def image_tokens(case):
    tokens = {("path", str(Path(case["image"]).resolve()))}
    if case.get("source_image_sha256"):
        tokens.add(("sha256", case["source_image_sha256"]))
    return tokens


def select_candidates(cases, previous, run_patients, rows, *, ratio=10, seed=20261202):
    if ratio is not None and (type(ratio) is not int or ratio < 1):
        raise ValueError("CHD1282与AAOCA来源比例须为正整数")
    indexed = {}
    all_cases = {}
    for case in [*previous, *cases]:
        known = all_cases.get(case["case_id"])
        if known is not None and any(known[key] != case[key] for key in ("patient_key", "dataset")):
            raise ValueError("旧新清单的同一case_id对应不同患者或来源")
        if known is not None and known.get("source_image_sha256") and case.get("source_image_sha256") and known["source_image_sha256"] != case["source_image_sha256"]:
            raise ValueError("旧新清单的同一case_id有不同的已知源CT内容")
        all_cases.setdefault(case["case_id"], case)
    for row in rows:
        key = row["patient_key"]
        if not key or key in indexed:
            raise ValueError("独立诊断表患者为空或重复")
        case = all_cases[row["case_id"]]
        if case["patient_key"] != key:
            raise ValueError("身份表与实际病例患者标识不符")
        indexed[key] = row
        identity_evidence(row)
    previous_keys = {case["patient_key"] for case in previous}
    if set(run_patients) - previous_keys:
        raise ValueError("旧冻结清单未覆盖本模型实际训练或选模患者，须提供完整旧清单")
    tokens = {}
    neighbours = {}
    for case in [*previous, *cases]:
        values = {case["patient_key"], *case["aliases"]}
        if case["patient_key"] in indexed:
            values.update(identity_evidence(indexed[case["patient_key"]])[1])
        tokens.setdefault(case["case_id"], set()).update(values)
        for value in values:
            neighbours.setdefault(value, set()).update(values)
    forbidden = set(run_patients) | previous_keys
    pending = list(forbidden)
    while pending:
        for value in neighbours.get(pending.pop(), ()):
            if value not in forbidden:
                forbidden.add(value)
                pending.append(value)
    counts = Counter()
    previous_ids = {case["case_id"] for case in previous}
    previous_images = {token for case in previous for token in image_tokens(case)}
    eligible = {source: [] for source in (("aaoca", "chd1282", "imagechd") if ratio is None else ("aaoca", "chd1282"))}
    claimed = set()
    order = lambda case: hashlib.sha256(f"{seed}:{case['case_id']}".encode()).hexdigest()
    for case in sorted(cases, key=order):
        if case["dataset"] not in eligible:
            counts["other_source"] += 1
            continue
        if case["case_id"] in previous_ids or image_tokens(case) & previous_images:
            counts["previous_case_or_ct"] += 1
            continue
        values = tokens[case["case_id"]]
        if values & forbidden:
            counts["previous_patient_or_alias"] += 1
            continue
        row = indexed.get(case["patient_key"])
        if row is None or row["case_id"] != case["case_id"] or identity_evidence(row)[0] != "verified":
            counts["identity_pending"] += 1
            continue
        component, frontier = set(values), list(values)
        while frontier:
            for value in neighbours.get(frontier.pop(), ()):
                if value not in component:
                    component.add(value)
                    frontier.append(value)
        if component & claimed:
            counts["same_patient_other_scan"] += 1
            continue
        claimed.update(component)
        eligible[case["dataset"]].append(case)
    if ratio is None:
        selected = [case for group in eligible.values() for case in group]
    else:
        n = min(len(eligible["aaoca"]), len(eligible["chd1282"]) // ratio)
        selected = eligible["aaoca"][:n] + eligible["chd1282"][:n * ratio]
    return selected, {"eligible_by_source": {key: len(value) for key, value in eligible.items()},
                      "excluded_or_pending": dict(counts), "selected_by_source": dict(Counter(case["dataset"] for case in selected)),
                      "requested_source_ratio_chd1282_to_aaoca": ratio, "seed": seed,
                      "selection_order": "sha256(seed:case_id), one verified patient, no prediction scores"}


def sample_diagnosis_counts(cases, labels, seed=20261203):
    groups = {0: [], 1: []}
    for case in sorted(cases, key=lambda row: hashlib.sha256(f"{seed}:{row['case_id']}".encode()).hexdigest()):
        value = labels.get(case["patient_key"], {}).get("labels", {}).get("aaoca_present")
        if value in (0, 1):
            groups[value].append(case)
    enough = len(groups[0]) >= 90 and len(groups[1]) >= 10
    return (groups[0][:90] + groups[1][:10] if enough else []), {
        "mode": "diagnosis_counts", "negative": 90, "positive": 10, "seed": seed,
        "available_negative": len(groups[0]), "available_positive": len(groups[1]),
        "unknown_or_inapplicable": len(cases) - len(groups[0]) - len(groups[1]), "enough": enough}


def reuse_cohort_candidates(config, manifest, diagnoses=None):
    diagnoses = Path(diagnoses or config["diagnoses"]).resolve(strict=True)
    cases = [case for case in validate_manifest(manifest) if case["dataset"] in {"aaoca", "imagechd"}]
    labels = reviewed_labels(read_label_rows(diagnoses), {"cases": cases}, "reused_patient_research")
    selected, sampling = sample_diagnosis_counts(cases, labels)
    return selected, labels, {"sampling_contract": sampling, "selected_by_source": dict(Counter(case["dataset"] for case in selected)),
        "previous_roles": dict(Counter(case.get("prior_role", case["role"]) for case in selected)),
        "actual_training_overlap": "not_checked_without_real_run", "evaluation_scope": "reused_patient_research_not_independent_generalization",
        "source_diagnoses": signature(diagnoses), "pixel_arrays_read": 0, "model_forwards": 0, "new_files": 0}


def previous_patient_tokens(previous, patients):
    result = set(patients)
    while True:
        before = len(result)
        for case in previous:
            tokens = {case["patient_key"], *case["aliases"]}
            if tokens & result:
                result.update(tokens)
        if len(result) == before:
            return result


def build_best_cohort(config, manifest, previous_run, previous_manifest, diagnoses, output, *, threshold=0.5, check=False,
                      case_control=False, input_mode="prepared", reuse_previous=False):
    if type(threshold) not in {float, int} or not 0 <= threshold <= 1:
        raise ValueError("独立评价阈值须预先指定为0到1之间的有限值")
    run = Path(previous_run).resolve(strict=True)
    best = (run / "best.pt").resolve(strict=True)
    record_path = (run / "run.json").resolve(strict=True)
    record = read_json(record_path)
    if record["model"]["task"] != "aaoca_present" or record["settings"]["strategy"] != "local_from_scratch":
        raise ValueError("本实验要求既有本地从头训练的AAOCA检测best")
    if record["resolved_config"].get("run_purpose") == "smoke" or record["settings"].get("smoke_input_shape"):
        raise ValueError("正式评价不能使用小输入测试模型")
    if previous_manifest is None:
        previous_manifest = record["resolved_config"].get("input_manifest")
        if not previous_manifest:
            raise ValueError("旧run未记录input_manifest，请显式指定真实--previous-manifest")
    previous_path = Path(previous_manifest).resolve(strict=True)
    old = read_json(previous_path)
    if old["author_release"] != manifest["author_release"] or record["model"]["author_release"] != manifest["author_release"]:
        raise ValueError("旧模型、旧清单与新候选的作者基础版本不一致")
    validate_manifest(old)
    validate_manifest(manifest)
    diagnoses = Path(diagnoses or config["diagnoses"]).resolve(strict=True)
    rows = read_label_rows(diagnoses)
    if reuse_previous:
        if not case_control:
            raise ValueError("本轮旧病例复用仅用于明确90阴性＋10阳性的研究队列")
        selected, _, plan = reuse_cohort_candidates(config, manifest, diagnoses)
        plan.update(seed=20261203, requested_source_ratio_chd1282_to_aaoca=None,
                    selection_order="sha256(seed:case_id), one existing research patient, no prediction scores")
    else:
        selected, plan = select_candidates(manifest["cases"], old["cases"],
            [*record["train_patients"], *record["validation_patients"]], rows, ratio=None if case_control else 10)
    output = Path(output).resolve()
    course = Path(config["course_root"]).resolve()
    if output == course or not output.is_relative_to(course):
        raise ValueError("新集合须放在当前course_root的独立评价目录")
    if output == run or output.is_relative_to(run) or run.is_relative_to(output):
        raise ValueError("新集合目录必须与旧训练目录相互独立")
    if output.exists():
        raise FileExistsError("新集合目录已存在，保留原件并指定独立目录")
    cases = deepcopy(selected)
    exposure_tokens = {"actual_training": previous_patient_tokens(old["cases"], record["train_patients"]),
        "actual_validation": previous_patient_tokens(old["cases"], record["validation_patients"]),
        "old_holdout": previous_patient_tokens(old["cases"], [case["patient_key"] for case in old["cases"] if case["role"] == "predict"])}
    for case in cases:
        case["role"] = "predict"
        if not reuse_previous:
            case.pop("patient_research_reference", None)
            case.pop("label_attestation", None)
            case.pop("diagnosis", None)
            row = next(row for row in rows if row["patient_key"] == case["patient_key"])
            case["aliases"] = sorted(set(case["aliases"]) | identity_evidence(row)[1])
            case["evaluation_reference"] = {"schema": "independent-ct-diagnosis-v1",
                "selected_relative_ct": Path(case["image"]).resolve().relative_to(Path(config[case["dataset"] + "_root"]).resolve()).as_posix(),
                "identity_status": "verified", "intensity_policy": "unchanged_source_values_calibration_not_established_by_this_cohort"}
        else:
            tokens = {case["patient_key"], *case["aliases"]}
            case["previous_exposure"] = {key: bool(tokens & values) for key, values in exposure_tokens.items()}
    frozen = {"schema": manifest["schema"], "author_release": manifest["author_release"], "cases": cases}
    policy = "reused_patient_research" if reuse_previous else "independent_ct_diagnosis"
    labels = reviewed_labels(rows, frozen, policy)
    if case_control and not reuse_previous:
        cases, plan["sampling_contract"] = sample_diagnosis_counts(cases, labels)
        frozen["cases"] = cases
        plan["selected_by_source"] = dict(Counter(case["dataset"] for case in cases))
    known = [case for case in cases if labels.get(case["patient_key"], {}).get("labels", {}).get("aaoca_present") in (0, 1)]
    truth = Counter(labels[case["patient_key"]]["labels"]["aaoca_present"] for case in known)
    known_sources = Counter(case["dataset"] for case in known)
    plan.update(schema="best-new-cohort-v2", implementation_date="2026-12-03" if case_control or reuse_previous or input_mode == "direct" else "2026-12-02",
        model="GPT-6", author="先心代码助手4",
        check_only=check, ready_to_freeze=bool(cases), selected_cases=len(cases),
        known_truth_by_source=dict(known_sources),
        known_truth_source_ratio_chd1282_to_aaoca=known_sources["chd1282"] / known_sources["aaoca"] if known_sources["aaoca"] else None,
        known_truth_counts={str(key): truth[key] for key in (0, 1)}, unknown_truth=len(cases) - len(known),
        known_truth_positive_fraction=truth[1] / len(known) if known else None, auc_available=set(truth) == {0, 1},
        patient_independence_basis="unique_research_patients_reused_with_exposure_from_actual_run_and_known_aliases" if reuse_previous
            else "verified_identity_references_and_previous_patient_alias_closure",
        prior_run=signature(record_path), best=signature(best), previous_manifest=signature(previous_path),
        diagnoses=signature(diagnoses),
        previous_manifest_all_patients_excluded=not reuse_previous, decision_threshold=threshold,
        pixel_arrays_read=0, model_forwards=0, training_updates=0, output=str(output),
        planned_new_files=3, new_files=0 if check else 3)
    settings = deepcopy(config)
    settings.update(project_root=output, state_root=str(output), course_root=output, input_manifest=str(output / "manifest.json"),
                    label_policy=policy, diagnoses=str(diagnoses), diagnosis_sheet=None,
                    evaluation_plan=str(output / "cohort-plan.json"))
    settings["classification"] = deepcopy(record["settings"])
    settings["classification"].update(task="aaoca_present", run_directory=str(run), device="cpu", gpu_count=1,
        prediction_case_ids=[case["case_id"] for case in cases], evaluation_role="test", decision_threshold=threshold,
        prediction_input_mode=input_mode)
    settings["classification"].pop("gpu_ids", None)
    plan["exclusion_basis"] = {"previous_manifest_sha256": content_sha256(previous_path),
        "prior_run_sha256": content_sha256(record_path), "diagnoses_sha256": content_sha256(diagnoses),
        "best": signature(best), "selection_seed": plan["seed"],
        "source_ratio": plan["requested_source_ratio_chd1282_to_aaoca"], "selection_order": plan["selection_order"],
        "sampling_contract": {key: plan["sampling_contract"][key] for key in ("mode", "negative", "positive", "seed")} if case_control else None,
        "prediction_input_contract": prediction_input_contract(settings, input_mode),
        "previous_manifest_all_patients_excluded": not reuse_previous, "allow_previous_patients": reuse_previous}
    plan["evaluation_identity"] = evaluation_identity(frozen, settings["classification"]["prediction_case_ids"], threshold, plan["exclusion_basis"])
    frozen["evaluation_identity"] = plan["evaluation_identity"]
    serialized = json.loads(json.dumps(settings, default=str))
    payloads = {"manifest.json": frozen, "cohort-plan.json": plan, "project.best-evaluation.json": serialized}
    plan["estimated_formal_bytes"] = sum(len(json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8")) for value in payloads.values()) + 1024
    if plan["estimated_formal_bytes"] > 5 * 2**20:
        raise OSError("新集合的三个引用文件超过5MiB，需要重新核定正式产物范围")
    if not check:
        if not cases:
            raise ValueError("已核实身份及适用真值不足本次选样要求，不写出新集合")
        for name, value in payloads.items():
            save_frozen(output / name, value)
    return plan
