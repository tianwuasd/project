import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest import TestCase

import psutil


# 2026-12-02，GPT-6，先心代码助手4：两例真实登记的零产物检查。
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aaoca_reproduction.audit import load_frozen
from aaoca_reproduction.best_cohort import content_sha256, evaluation_identity, select_candidates
from aaoca_reproduction.labels import independent_ct_labels
from aaoca_reproduction.records import load_config, read_json, signature


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--previous-manifest", required=True)
    parser.add_argument("--case", action="append", required=True)
    args = parser.parse_args()
    if len(args.case) != 2 or len(set(args.case)) != 2:
        parser.error("须明确指定两个不重复的真实病例，只读检查不运行模型")
    started = perf_counter()
    config = load_config(args.config)
    paths = [config["input_manifest"], Path(args.previous_manifest).resolve(strict=True)]
    before = [signature(path) for path in paths]
    manifest, previous = load_frozen(config), read_json(paths[1])
    cases = [next(row for row in manifest["cases"] if row["case_id"] == key) for key in args.case]
    if {case["dataset"] for case in cases} != {"aaoca", "chd1282"}:
        parser.error("本检查须为AAOCA、CHD1282各一例")
    old_tokens = {token for row in previous["cases"] for token in (row["patient_key"], *row["aliases"])}
    overlapping = sum(bool({case["patient_key"], *case["aliases"]} & old_tokens) for case in cases)
    if overlapping != 1:
        parser.error("本检查需要一例真实旧患者和一例未核实新身份候选")
    selected, plan = select_candidates(cases, previous["cases"], [], [])
    assert selected == []
    assert plan["excluded_or_pending"] == {"previous_case_or_ct": 1, "identity_pending": 1}
    projected = deepcopy(cases)
    for case in projected:
        case["role"] = "predict"
        case.pop("patient_research_reference", None)
        case.pop("label_attestation", None)
        case.pop("diagnosis", None)
        case["evaluation_reference"] = {"schema": "independent-ct-diagnosis-v1"}
    assert independent_ct_labels([], {"cases": projected}) == {}
    bound = {"author_release": manifest["author_release"], "cases": projected}
    ids = [case["case_id"] for case in projected]
    basis = {"previous_manifest_sha256": content_sha256(paths[1])}
    initial = evaluation_identity(bound, ids, 0.5, basis)
    changed = deepcopy(bound)
    changed.update(check_only=True, estimated_formal_bytes=before[0]["bytes"])
    assert evaluation_identity(changed, ids, 0.5, basis) == initial
    changed.update(check_only=False, estimated_formal_bytes=before[1]["bytes"])
    assert evaluation_identity(changed, ids, 0.5, basis) == initial
    assert evaluation_identity(bound, ids[:1], 0.5, basis) != initial
    assert evaluation_identity(bound, ids, 1.0, basis) != initial
    assert evaluation_identity(bound, ids, 0.5, {"previous_manifest_sha256": content_sha256(paths[0])}) != initial
    for key in ("patient_key", "dataset", "image"):
        changed = deepcopy(bound)
        changed["cases"][0][key] = bound["cases"][1][key]
        assert evaluation_identity(changed, ids, 0.5, basis) != initial
    changed = deepcopy(bound)
    index = next(i for i, case in enumerate(projected) if case["aliases"])
    changed["cases"][index]["aliases"].pop()
    assert evaluation_identity(changed, ids, 0.5, basis) != initial
    a = next(case for case in cases if case["dataset"] == "aaoca")
    c = next(case for case in cases if case["dataset"] == "chd1282")
    for key in ("patient_key", "dataset"):
        conflicting = deepcopy(a)
        conflicting[key] = c[key]
        with TestCase().assertRaises(ValueError):
            select_candidates([conflicting, c], previous["cases"], [], [])
    same_ct = deepcopy(c)
    same_ct["image"] = a["image"]
    _, duplicate_plan = select_candidates([a, same_ct], previous["cases"], [], [])
    assert duplicate_plan["excluded_or_pending"] == {"previous_case_or_ct": 2}
    assert before == [signature(path) for path in paths]
    print(json.dumps({"real_metadata_cases": 2, "previous_patient_excluded": True,
        "missing_identity_pending": True, "no_source_based_truth": True,
        "scientific_identity_sensitivity": True, "report_fields_do_not_change_identity": True,
        "same_case_identity_conflicts_rejected": True, "known_old_ct_excluded": True,
        "full_frozen_prediction_validation_tested": False,
        "explicit_diagnosis_branch_tested": False, "previous_checkpoint_tested": False,
        "model_forwards": 0, "training_updates": 0, "pixel_arrays_read": 0,
        "new_files": 0, "new_bytes": 0, "seconds": perf_counter() - started,
        "rss_after_bytes": psutil.Process().memory_info().rss, "peak_rss_measured": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
