import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from time import perf_counter, sleep

import psutil

ROOT = Path(__file__).resolve().parents[1]


# 2026-12-03，GPT-6，先心代码助手4：两例五成员真实CPU前向，所有数组与权重只保留在内存。
def worker(args):
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / ".deps/torchio0196")]
    from aaoca_reproduction.audit import load_frozen
    from aaoca_reproduction.author_direct import predict_author_direct
    from aaoca_reproduction.intensity_calibration import CALIBRATED_RECIPE
    from aaoca_reproduction.records import load_config, read_json, signature

    config = load_config(args.config)
    config.update(classification_recipe=CALIBRATED_RECIPE, prepared_input_policy="calibrated", training_policy="local_adaptation",
        localization_source_policy="model_predictions_only", intensity_calibration_file=str(Path(args.calibration).resolve(strict=True)),
        localization_predictions_file=str(Path(args.localization_predictions).resolve(strict=True)),
        _reader_to_HU=read_json(args.calibration), max_memory_bytes=8 * 2**30, host_memory_fraction=0.8, cpu_threads=2)
    manifest = load_frozen(config)
    selected = [next(case for case in manifest["cases"] if case["dataset"] == name and case.get("localization_prediction"))
                for name in ("aaoca", "chd1282")]
    before = [[signature(case[key]) for key in ("image", "label")] for case in selected]
    report = predict_author_direct(config, manifest, [case["case_id"] for case in selected], device="cpu",
                                   variant="calibrated", calibration_file=args.calibration)
    if report["actual_forwards"] != 10 or report["training_updates"] != 0:
        raise ValueError("实际作者调用次数超出或未完成当前许可范围")
    if before != [[signature(case[key]) for key in ("image", "label")] for case in selected]:
        raise ValueError("本轮源输入状态发生变化")
    results = []
    for item in report["results"]:
        values = [member["probability"] for member in item["member_probabilities"]]
        if len(values) != 5 or abs(sum(values) / 5 - item["ensemble_probability"]) > 1e-7:
            raise ValueError("实际五成员融合均值不符")
        results.append({"dataset": item["dataset"], "member_probabilities": values,
            "ensemble_probability": item["ensemble_probability"], "preprocessing_seconds": item["preprocessing"]["seconds"]})
    print(json.dumps({"state": "passed", "results": results, "actual_forwards": 10,
        "members_strictly_loaded": len(report["member_provenance"]), "memory": report["memory"],
        "seconds": report["seconds"], "sources_unchanged": True, "training_updates": 0, "GPU": 0,
        "new_files": 0, "new_bytes": 0, "metrics": None,
        "scope": "two_case_technical_inference_not_clinical_performance"}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--localization-predictions", required=True)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return
    from windows_job_runner import WindowsJobRunner

    vm = psutil.virtual_memory()
    if vm.available < vm.total * 0.2:
        raise MemoryError("主机20%可用余量不足，不启动作者批次")
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1",
        OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2")
    command = [sys.executable, "-u", "-B", "-X", "utf8", str(Path(__file__).resolve()), "--worker",
        "--config", str(Path(args.config).resolve()), "--calibration", str(Path(args.calibration).resolve()),
        "--localization-predictions", str(Path(args.localization_predictions).resolve())]
    started = perf_counter()
    print(json.dumps({"started_utc": datetime.now(timezone.utc).isoformat(), "limit_seconds": 1800,
                      "worker_group_limit_bytes": 8 * 2**30, "CPU_threads": 2}), flush=True)
    job = WindowsJobRunner(command, sys.stdout, ROOT, environment, 8 * 2**30)
    try:
        while job.poll() is None:
            vm = psutil.virtual_memory()
            if perf_counter() - started > 1800 or vm.available < vm.total * 0.2:
                job.kill()
                raise RuntimeError("达到30分钟或整机20%余量边界，本轮终止")
            sleep(0.05)
        code = job.wait()
        print(json.dumps({"worker_exit_code": code, "peak_job_committed_bytes": job.memory(),
            "active_job_processes_after_exit": job.active(), "supervised_seconds": perf_counter() - started}), flush=True)
        if code != 0:
            raise RuntimeError("本轮作者真实前向未通过，不自动追加尝试或放宽预算")
    finally:
        job.close()


if __name__ == "__main__":
    main()
