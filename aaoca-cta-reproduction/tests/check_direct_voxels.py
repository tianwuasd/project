import argparse
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
from time import perf_counter, sleep

import psutil


# 2026-12-03，GPT-6，先心代码助手4：已获准两例内存机制检查，不写运行文件。
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def worker(args):
    sys.path.insert(0, str(ROOT / ".deps" / "torchio0196"))
    import numpy as np
    from aaoca_reproduction.audit import load_frozen
    from aaoca_reproduction.best_cohort import reuse_cohort_candidates
    from aaoca_reproduction.direct_prediction import direct_array
    from aaoca_reproduction.prepare import crop_in_memory
    from aaoca_reproduction.preprocessing import resample_crop
    from aaoca_reproduction.records import load_config, signature
    from aaoca_reproduction.resources import configure_cpu, memory_guard

    config = load_config(args.config)
    config.update(max_memory_bytes=8 * 2**30, host_memory_fraction=0.8, cpu_threads=2)
    configure_cpu(config)
    selected, _, _ = reuse_cohort_candidates(config, load_frozen(config))
    cases = [next(case for case in selected if case["dataset"] == source) for source in ("aaoca", "imagechd")]
    original = [{key: signature(case[key]) for key in ("image", "label")} for case in cases]
    started = perf_counter()
    reports = []
    with memory_guard(config) as measured:
        for case in cases:
            captured = io.StringIO()
            with redirect_stdout(captured):
                tic = perf_counter()
                array, record = direct_array(case, config)
                if array is None:
                    raise ValueError("已选实际队列病例缺少定位，本次检查终止，不自动替换")
                direct_seconds = perf_counter() - tic
                tic = perf_counter()
                crop, crop_record = crop_in_memory(case, config, config["course_root"], create_directory=False)
                reference, geometry = resample_crop(crop, np.asarray(crop_record["crop_affine"]), reference_affine=crop_record["target_affine"])
                reference_seconds = perf_counter() - tic
            difference = float(np.max(np.abs(array - reference)))
            assert np.array_equal(array, reference)
            assert np.allclose(record["geometry"]["target_affine"], geometry["target_affine"], atol=0, rtol=0)
            reports.append({"dataset": case["dataset"], "shape": list(array.shape), "dtype": str(array.dtype),
                "max_abs_diff": difference, "bitwise_equal_to_same_source_recipe": True,
                "direct_seconds": direct_seconds, "reference_seconds": reference_seconds,
                "before_window": record["before_window"], "old_best_numerical_equivalence_tested": False})
            del array, reference, crop
    assert original == [{key: signature(case[key]) for key in ("image", "label")} for case in cases]
    print(json.dumps({"state": "passed", "real_cases": 2, "reports": reports, "memory": measured,
        "seconds": perf_counter() - started, "original_input_stat_unchanged": True,
        "new_runtime_files": 0, "new_bytes": 0, "model_forwards": 0, "training_updates": 0,
        "GPU": False, "cleanup_files": 0}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return
    from windows_job_runner import WindowsJobRunner

    memory = psutil.virtual_memory()
    if memory.available < memory.total * 0.2:
        raise MemoryError("整机可用内存不足20%，不启动本次检查")
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    command = [sys.executable, "-u", "-B", "-X", "utf8", str(Path(__file__).resolve()), "--config", str(Path(args.config).resolve()), "--worker"]
    started = perf_counter()
    job = WindowsJobRunner(command, sys.stdout, ROOT, environment, 8 * 2**30)
    try:
        while job.poll() is None:
            memory = psutil.virtual_memory()
            if perf_counter() - started > 600 or memory.available < memory.total * 0.2:
                job.kill()
                raise RuntimeError("达到10分钟或整机20%余量边界，本批已终止")
            sleep(0.05)
        code = job.wait()
        print(json.dumps({"worker_exit_code": code, "peak_job_committed_bytes": job.memory(),
                          "active_job_processes_after_exit": job.active(), "supervised_seconds": perf_counter() - started}), flush=True)
        if code != 0:
            raise RuntimeError("真实两例机制检查未通过，按实际stdout诊断，不自动重试")
    finally:
        job.close()


if __name__ == "__main__":
    main()
