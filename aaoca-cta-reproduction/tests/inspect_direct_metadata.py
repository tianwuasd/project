import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import psutil


# 2026-12-03，GPT-6，先心代码助手4：R5新增路径只读检查。
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aaoca_reproduction.audit import load_frozen
from aaoca_reproduction.best_cohort import prediction_input_contract, sample_diagnosis_counts
from aaoca_reproduction.direct_prediction import direct_contract
from aaoca_reproduction.records import load_config, signature


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--case", action="append", required=True)
    args = parser.parse_args()
    if len(args.case) != 2 or len(set(args.case)) != 2:
        parser.error("须指定两个真实病例，仅检查新增元数据合同")
    started = perf_counter()
    config = load_config(args.config)
    before = signature(config["input_manifest"])
    manifest = load_frozen(config)
    cases = [next(row for row in manifest["cases"] if row["case_id"] == key) for key in args.case]
    if {row["dataset"] for row in cases} != {"aaoca", "chd1282"}:
        parser.error("本检查为AAOCA、CHD各一例")
    direct = direct_contract(config)
    assert direct["preprocessing_files_written"] == 0
    assert direct["calibration_offset_applied"] == 0
    assert direct["numerical_method"]["recipe"] == config["classification_recipe"]
    assert prediction_input_contract(config, "direct") != prediction_input_contract(config, "prepared")
    selected, sampling = sample_diagnosis_counts(cases, {})
    assert selected == [] and not sampling["enough"]
    assert sampling["available_negative"] == sampling["available_positive"] == 0
    assert sampling["unknown_or_inapplicable"] == 2
    assert before == signature(config["input_manifest"])
    print(json.dumps({"real_metadata_cases": 2, "new_direct_contract": True, "input_modes_distinct": True,
        "no_guessed_HU_offset": True, "unknown_does_not_fill_90_10": True,
        "pixel_arrays_read": 0, "model_forwards": 0, "training_updates": 0, "new_files": 0, "new_bytes": 0,
        "voxel_and_old_best_path_tested": False, "seconds": perf_counter() - started,
        "rss_after_bytes": psutil.Process().memory_info().rss, "peak_rss_measured": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
