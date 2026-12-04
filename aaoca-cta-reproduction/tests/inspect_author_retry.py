import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest import TestCase


# 2026-12-03，GPT-6，先心代码助手4：作者重试的零文件真实目录检查。
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / ".deps" / "torchio0196")]

from aaoca_reproduction.audit import load_frozen
from aaoca_reproduction.author_direct import predict_author_direct
from aaoca_reproduction.best_cohort import reuse_cohort_candidates
from aaoca_reproduction.intensity_calibration import calibration_for_case
from aaoca_reproduction.records import load_config, signature


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    started = perf_counter()
    config = load_config(args.config)
    before = signature(config["author_archive"])
    selected, _, _ = reuse_cohort_candidates(config, load_frozen(config))
    cases = [next(case for case in selected if case["dataset"] == source) for source in ("aaoca", "imagechd")]
    plan = predict_author_direct(config, load_frozen(config), [case["case_id"] for case in cases], device="cpu", check=True)
    assert plan["members"] == 5 and plan["planned_forwards"] == 10
    assert not plan["ready_for_requested_variant"] and not plan["preprocessing_correction_ready"]
    for case in cases:
        with TestCase().assertRaises(ValueError):
            calibration_for_case(case, None)
    assert before == signature(config["author_archive"])
    print(json.dumps({"real_case_metadata": 2, "official_detection_entries": 5,
        "entry_bytes": plan["archive_member_bytes"], "missing_calibration_refused": True,
        "model_host_working_estimate": plan["model_resource_plan"]["estimated_host_working_bytes"],
        "extra_archive_buffer_bound": plan["additional_archive_buffer_bound"],
        "weight_tensors_loaded": 0, "actual_forwards": 0, "new_files": 0,
        "calibrated_path_tested": False, "seconds": perf_counter() - started}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
