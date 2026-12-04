import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest import TestCase

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / ".deps/torchio0196")]

from aaoca_reproduction.audit import check_training, load_frozen
from aaoca_reproduction.common_binding import bind_case, relative_source
from aaoca_reproduction.common_cohort import validate_common
from aaoca_reproduction.experiments import predict_ensemble
from aaoca_reproduction.labels import read_label_rows, task_partitions
from aaoca_reproduction.localization_predictions import bind_prediction_localizations
from aaoca_reproduction.records import identity, load_config, read_json, resolve_config, signature


# 2026-12-04，GPT-6，先心代码助手4：两例原件路径/头元数据检查，0像素、0模型、0新文件。
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    args = parser.parse_args()
    args.inputs = args.inputs.resolve(strict=True)
    started = perf_counter()
    profile_path = args.inputs / "project.aaoca_present.preprocess.json"
    profile = read_json(profile_path)
    source = read_json(args.inputs / "cohort.json")
    before = deepcopy(source)
    target = deepcopy(source)
    roots = {"aaoca": Path(profile["aaoca_root"]).resolve(), "imagechd": Path(profile["imagechd_root"]).resolve(),
             "chd1282": Path(profile["xu_raw_root"]).resolve()}
    xu = PROJECT.parents[3] / "result/chd_1282/prediction-sixway/cases"
    stu = PROJECT.parents[3] / "result/ImageCHD-STUNet-20261115_fold0/tests/internal/predictions"
    checker = TestCase()
    examples = []
    for dataset in ("aaoca", "chd1282"):
        original = next(c for c in source["cases"] if c["dataset"] == dataset)
        original_index = source["cases"].index(original)
        old_prediction = source["localization_predictions"]["cases"][original["case_id"]]
        case, hu, mask, review = bind_case(original, source, profile, roots, xu, stu)
        checker.assertEqual(signature(case["image"]), case["source_stat"]["image"])
        checker.assertEqual((hu["scale"], hu["offset"]), (1, 0 if dataset == "aaoca" else -1024))
        checker.assertEqual(mask["model"], old_prediction["model"])
        checker.assertEqual(review["labels"], source["research_references"][case["patient_key"]]["labels"])
        if dataset == "chd1282":
            relative = old_prediction["original_CT_binding"]["original_relative_path"]
            checker.assertEqual(relative_source(relative, roots[dataset]), Path(relative))
            checker.assertEqual(relative_source(str(roots[dataset] / relative), roots[dataset]), Path(relative))
            with checker.assertRaises(ValueError):
                relative_source("../outside.nii.gz", roots[dataset])
        target["cases"][original_index] = case
        target["intensity_calibration"]["cases"][case["case_id"]] = hu
        target["localization_predictions"]["cases"][case["case_id"]] = mask
        target["research_references"][case["patient_key"]] = review
        examples.append({"dataset": dataset, "HU_offset": hu["offset"], "header_pair": "passed"})
    checker.assertEqual(source, before)
    target["scientific_identity"] = identity({k: v for k, v in target.items() if k != "scientific_identity"})
    validate_common(target)
    local = deepcopy(profile)
    for key in ("aaoca_pairs", "imagechd_manifest", "chd1282_manifest", "author_archive"):
        local.pop(key, None)
    local.update(diagnoses=str(args.inputs / "cohort.json"), common_scientific_identity=target["scientific_identity"])
    config = resolve_config(local, profile_path, embedded_manifest=target)
    manifest = bind_prediction_localizations(target, target["localization_predictions"], predictions_only=True)
    checker.assertEqual(read_label_rows(config["diagnoses"]), [])
    readiness = check_training(config, manifest)
    checker.assertTrue(readiness["ready"])
    partitions = task_partitions(config, manifest, "aaoca_present")
    checker.assertEqual([len(rows) for rows in partitions], [368, 79])
    author = load_config(args.inputs / "project.author.validation.json")
    author.update(diagnoses=config["diagnoses"], common_scientific_identity=target["scientific_identity"],
                  _reader_to_HU=target["intensity_calibration"])
    plan = predict_ensemble(author, manifest, split="validation", device="cpu", check=True)
    checker.assertEqual((plan["cases"], plan["members"], plan["device"]), (79, 5, "cpu"))
    checker.assertEqual(len(load_frozen(load_config(profile_path))["cases"]), 526)
    print(json.dumps({"state": "passed", "examples": examples, "source_unchanged": True,
        "common_JSON_labels_consumed": True, "legacy_indexes_required": False,
        "check_training_ready": readiness["ready"], "train_validation_counts": [len(rows) for rows in partitions],
        "author_validation_check": plan, "pixels_read": 0, "models_loaded": 0, "new_files": 0,
        "seconds": perf_counter() - started}, ensure_ascii=False))


if __name__ == "__main__":
    main()
