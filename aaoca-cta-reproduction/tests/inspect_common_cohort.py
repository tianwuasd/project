import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
import subprocess
from time import perf_counter
from unittest import TestCase

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / ".deps/torchio0196")]

from aaoca_reproduction.audit import load_frozen
from aaoca_reproduction.common_cohort import validate_common
from aaoca_reproduction.experiments import predict_ensemble
from aaoca_reproduction.intensity_calibration import configured_calibration
from aaoca_reproduction.labels import read_label_rows, reviewed_labels, task_partitions
from aaoca_reproduction.preprocessing import method
from aaoca_reproduction.records import load_config, read_json


# 2026-12-04，GPT-6，先心代码助手4：正式共同引用实读，两个真实病例仅核逐输入合同，不读体素/模型。
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    args = parser.parse_args()
    started = perf_counter()
    configs = [load_config(args.inputs / name) for name in ("project.aaoca_present.preprocess.json",
        "project.aaoca_present.train.json", "project.author.validation.json", "project.author.test.json")]
    manifests = [load_frozen(config) for config in configs]
    raw = read_json(configs[0]["input_manifest"])
    checker = TestCase()
    for manifest in manifests[1:]:
        checker.assertEqual(manifest, manifests[0])
    checker.assertEqual(len(raw["cases"]), 526)
    checker.assertEqual(len({case["source_image_sha256"] for case in raw["cases"]}), 526)
    checker.assertEqual(hashlib.sha256(json.dumps(sorted(raw["exclusions"]), ensure_ascii=False,
        separators=(",", ":")).encode()).hexdigest(), "41610c06b7d7cee173ce7bea64e622fd200e0c5fc4aa313eafe03a94ec93a26f")
    checker.assertEqual(sum(case["history"]["old_planned_role"] == "candidate_train" for case in raw["cases"]), 46)
    altered = deepcopy(raw)
    altered["cases"][0]["role"] = "predict" if altered["cases"][0]["role"] != "predict" else "candidate_train"
    with checker.assertRaises(ValueError):
        validate_common(altered)
    altered = deepcopy(raw)
    altered["research_references"][altered["cases"][0]["patient_key"]]["labels"]["aaoca_present"] ^= 1
    with checker.assertRaises(ValueError):
        validate_common(altered)
    config, manifest = configs[1], manifests[1]
    reviewed = reviewed_labels(read_label_rows(config["diagnoses"]), manifest, config["label_policy"])
    partitions = task_partitions(config, manifest, "aaoca_present")
    counts = {role: dict(Counter(row["target"] for row in rows))
              for role, rows in zip(("candidate_train", "candidate_validation"), partitions)}
    checker.assertEqual(counts, {"candidate_train": {0: 331, 1: 37}, "candidate_validation": {0: 71, 1: 8}})
    examples = []
    for dataset, offset in (("aaoca", 0), ("chd1282", -1024)):
        case = next(case for case in manifest["cases"] if case["dataset"] == dataset)
        mapping = configured_calibration(case, config)
        checker.assertEqual(mapping["offset"], offset)
        checker.assertEqual(reviewed[case["patient_key"]]["confirmed_labels"]["aaoca_present"], None)
        checker.assertTrue(method(config, case))
        examples.append({"dataset": dataset, "offset": offset})
    author = predict_ensemble(configs[2], manifests[2], split="validation", device="cpu", check=True)
    checker.assertEqual((author["members"], author["cases"], author["device"]), (5, 79, "cpu"))
    checker.assertEqual(configs[2]["classification"]["strategy"], "author_pretrained")
    refused = subprocess.run([sys.executable, "-B", str(PROJECT / "run.py"), "train", "--config",
        str((args.inputs / "project.author.validation.json").resolve())], capture_output=True, text=True,
        encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})
    checker.assertEqual(refused.returncode, 2)
    checker.assertIn("作者固定预测配置仅用于predict-ensemble", refused.stderr)
    print(json.dumps({"state": "passed", "configurations_read": 4, "same_frozen_manifest": True,
        "patients": len(raw["cases"]), "counts": counts, "calibration_metadata_examples": examples,
        "author_validation_check": author, "scientific_tampering_refused": True,
        "author_config_training_refused_before_execution": True,
        "arrays_read": 0, "model_forwards": 0, "new_files": 0, "seconds": perf_counter() - started}, ensure_ascii=False))


if __name__ == "__main__":
    main()
