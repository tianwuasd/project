import argparse
from copy import deepcopy
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from time import perf_counter, sleep, time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / ".deps/torchio0196")]

import nibabel as nib
import numpy as np
import psutil

from aaoca_reproduction.audit import load_frozen
from aaoca_reproduction.direct_prediction import direct_array
from aaoca_reproduction.intensity_calibration import CALIBRATED_RECIPE
from aaoca_reproduction.records import load_config, read_json, signature
from aaoca_reproduction.resources import configure_cpu, memory_guard


# 2026-12-03，GPT-6，先心代码助手4：每例最多一次真实prepare，零文件，不替换缺定位病例。
def worker(args):
    started = perf_counter()
    config = load_config(args.config)
    xu = Path(args.xu_results).resolve(strict=True)
    run = read_json(xu / "run.json")
    registered = {case["case_id"]: case for case in read_json(config["chd1282_manifest"])["cases"]}
    available = load_frozen(config)["cases"]
    cases = []
    for name in args.sources:
        eligible = (case for case in available if case["dataset"] == name)
        if name == "chd1282" and args.paired_xu:
            eligible = (case for case in eligible if case["case_id"].removeprefix("chd1282_") in run["cases"]
                        and (xu / "cases" / (case["case_id"].removeprefix("chd1282_") + ".nii.gz")).is_file())
        cases.append(deepcopy(next(eligible)))
    with Path(config["aaoca_pairs"]).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    selected, blocked = [], []
    for case in cases:
        if case["dataset"] == "chd1282":
            original = case["case_id"].removeprefix("chd1282_")
            mask = xu / "cases" / (original + ".nii.gz")
            if original not in run["cases"] or not mask.is_file():
                blocked.append({"dataset": "chd1282", "reason": "approved_case_has_no_existing_Xu_prediction"})
                continue
            from aaoca_reproduction.localization_predictions import xu_original_binding

            binding = xu_original_binding(case, registered[original], run["cases"][original], config["chd1282_root"],
                                           args.xu_source_root)
            case.update(label=str(mask), localization="completed_model_prediction",
                localization_prediction={"source_type": "model_prediction", "source_image": signature(case["image"]),
                    "model": {"family": "Xu_sixway", "run": signature(xu / "run.json")}, "reference": [str(xu / "run.json")],
                    "space": "shared_index_excel_mm", "label_values": {"LV": 1, "AO": 5}, "training_exposure": "unknown",
                    "original_CT_binding": binding})
            case["source_stat"]["label"] = signature(mask)
        else:
            matches = [row for row in rows if Path(row["ct"]).resolve() == Path(case["image"]).resolve()
                       and Path(row["label"]).resolve() == Path(case["label"]).resolve()]
            if len(matches) != 1 or case["localization"] != "existing_totalsegmentator_2.18.0":
                blocked.append({"dataset": "aaoca", "reason": "approved_case_model_localization_provenance_missing"})
                continue
            case["localization_prediction"] = {"source_type": "model_prediction", "source_image": signature(case["image"]),
                "model": {"name": matches[0]["model"], "source_result": matches[0]["source_result"]},
                "reference": [str(config["aaoca_pairs"])], "space": "source", "format": "slicer_seg", "training_exposure": "unknown"}
        selected.append(case)
    registry = {"schema": "reader-to-HU-v1", "cases": {}}
    for case in selected:
        image = nib.load(case["image"])
        shifted = case["dataset"] == "chd1282"
        registry["cases"][case["case_id"]] = {"input_domain": "nifti_reader_scaled", "output_unit": "HU",
            "input": signature(case["image"]), "status": "research_approved", "scale": 1, "offset": -1024 if shifted else 0,
            "source_value_state": "HU_plus_1024" if shifted else "HU",
            "reader_scaling": {"slope": float(image.dataobj.slope), "intercept": float(image.dataobj.inter)},
            "reference": [{"date": "2026-12-03", "source": "user_CHD1282_confirmation" if shifted else "AAOCA_HU_C1"}]}
    config.update(classification_recipe=CALIBRATED_RECIPE, prepared_input_policy="calibrated", training_policy="local_adaptation",
        localization_source_policy="model_predictions_only", _reader_to_HU=registry,
        cpu_threads=2, max_memory_bytes=min(config["max_memory_bytes"], 8 * 2**30), host_memory_fraction=0.8)
    configure_cpu(config)
    before = [[signature(case[key]) for key in ("image", "label")] for case in selected]
    results = []
    with memory_guard(config) as memory:
        for case in selected:
            array, receipt = direct_array(case, config)
            if array is None:
                blocked.append({"dataset": case["dataset"], "reason": receipt["reason"]})
                continue
            mapping = registry["cases"][case["case_id"]]
            actual = receipt["mapped_before_window"]
            original = receipt["before_window"]
            assert actual["mapping_applications"] == 1
            assert np.isclose(actual["minimum"], original["minimum"] + mapping["offset"], atol=1e-4)
            assert np.isclose(actual["maximum"], original["maximum"] + mapping["offset"], atol=1e-4)
            assert np.array_equal(receipt["crop"]["target_affine"], receipt["geometry"]["target_affine"])
            assert array.shape == (215, 215, 85) and np.isfinite(array).all()
            results.append({"dataset": case["dataset"], "before_window": original, "after_mapping": actual,
                "normalized_zero_fraction": receipt["normalized_zero_fraction"], "normalized_one_fraction": receipt["normalized_one_fraction"],
                "mapping_once": True, "geometry_preserved": True, "prepare_seconds": receipt["seconds"]})
            del array, receipt
    assert before == [[signature(case[key]) for key in ("image", "label")] for case in selected]
    print(json.dumps({"state": "passed" if not blocked else "partial_with_explicit_block", "results": results, "blocked": blocked,
        "memory": memory, "seconds": perf_counter() - started, "model_forwards": 0, "training_updates": 0,
        "new_files": 0, "new_bytes": 0, "sources_unchanged": True}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--xu-results", required=True)
    parser.add_argument("--xu-source-root", required=True)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--sources", choices=("chd1282", "aaoca"), nargs="+", default=["chd1282", "aaoca"])
    parser.add_argument("--paired-xu", action="store_true")
    parser.add_argument("--deadline-utc")
    args = parser.parse_args()
    if not 1 <= len(args.sources) <= 2 or len(set(args.sources)) != len(args.sources):
        raise ValueError("本次仅允许两个来源各最多1例")
    if args.worker:
        worker(args)
        return
    from windows_job_runner import WindowsJobRunner

    vm = psutil.virtual_memory()
    if vm.available < vm.total * 0.2:
        raise MemoryError("整机20%可用余量不足，不启动本轮")
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    command = [sys.executable, "-u", "-B", "-X", "utf8", str(Path(__file__).resolve()), "--config", str(Path(args.config).resolve()), "--worker"]
    command.extend(["--xu-results", args.xu_results, "--xu-source-root", args.xu_source_root])
    command.extend(["--sources", *args.sources])
    if args.paired_xu:
        command.append("--paired-xu")
    started = perf_counter()
    deadline = datetime.fromisoformat(args.deadline_utc.replace("Z", "+00:00")).timestamp() if args.deadline_utc else None
    if deadline is not None and time() >= deadline:
        raise RuntimeError("本批10分钟总期限已到，不启动")
    job = WindowsJobRunner(command, sys.stdout, ROOT, environment, 8 * 2**30)
    try:
        while job.poll() is None:
            vm = psutil.virtual_memory()
            if perf_counter() - started > 600 or vm.available < vm.total * 0.2 or (deadline is not None and time() > deadline):
                job.kill()
                raise RuntimeError("达到10分钟或整机20%余量边界，本轮停止")
            sleep(0.05)
        code = job.wait()
        print(json.dumps({"worker_exit_code": code, "peak_job_committed_bytes": job.memory(),
            "active_job_processes_after_exit": job.active(), "supervised_seconds": perf_counter() - started}), flush=True)
        if code != 0:
            raise RuntimeError("本轮真实校正机制未通过，不自动重试")
    finally:
        job.close()


if __name__ == "__main__":
    main()
