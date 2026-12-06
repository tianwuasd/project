import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest import TestCase

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / ".deps/torchio0196")]

from aaoca_reproduction.common_cohort import validate_common
from aaoca_reproduction.exclusions import usable_cases
from aaoca_reproduction.experiments import validate_retrained_patients
from aaoca_reproduction.records import identity, load_config, read_json, signature


# 2026-12-06，GPT-6，先心代码助手4：两个实际研究患者，仅核元数据与归属，不构造训练run或排除回执。
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    started = perf_counter()
    config = load_config(args.config)
    manifest = read_json(config["input_manifest"])
    validate_common(manifest)
    original_identity = identity(manifest)
    rows = [next(row for row in manifest["cases"] if row["role"] == role)
            for role in ("candidate_validation", "candidate_train")]
    before = [signature(row[key]) for row in rows for key in ("image", "label")]
    usable, excluded = usable_cases(rows, config)
    checker = TestCase()
    checker.assertEqual(usable, rows)
    checker.assertEqual(excluded, [])
    train = [row["patient_key"] for row in manifest["cases"] if row["role"] == "candidate_train"]
    validation = [row["patient_key"] for row in manifest["cases"] if row["role"] == "candidate_validation"]
    validate_retrained_patients([usable[0]], train, validation, "validation")
    with checker.assertRaisesRegex(ValueError, "不属于本模型实际验证患者"):
        validate_retrained_patients([usable[1]], train, validation, "validation")
    for row in usable:
        with checker.assertRaisesRegex(ValueError, "训练/验证患者重叠"):
            validate_retrained_patients([row], train, validation, "test")
    checker.assertEqual(before, [signature(row[key]) for row in rows for key in ("image", "label")])
    checker.assertEqual(identity(manifest), original_identity)
    print(json.dumps({"state": "passed", "actual_metadata_cases": 2, "frozen_identity_unchanged": True,
        "source_stat_unchanged": True, "validation_membership_enforced": True, "test_leakage_refused": True,
        "reference": "actual_frozen_roles_not_a_training_run", "real_training_run_checked": False,
        "actual_exclusions_checked": 0, "server_79_to_76_reproduced": False,
        "model_loads": 0, "pixels_read": 0, "new_run_files": 0, "new_bytes": 0,
        "seconds": perf_counter() - started}, ensure_ascii=False))


if __name__ == "__main__":
    main()
