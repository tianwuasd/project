import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter, sleep

import psutil

PROJECT = Path(__file__).resolve().parents[1]
APPROVED_ROOT = (PROJECT.parents[1] / "t17/aaoca-assistant4/20261204-calibrated-training").resolve()
LIMIT_BYTES = 12 * 2**30


# 2026-12-04，GPT-6，先心代码助手4：两真实患者、总计两次尝试／成功更新、一次恢复。
def worker(args):
    sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / ".deps/torchio0196")]
    from aaoca_reproduction.audit import load_frozen
    from aaoca_reproduction.records import load_config, read_json, write_json

    config = load_config(args.phase_config)
    manifest = load_frozen(config)
    started = perf_counter()
    if args.phase == "prepare":
        from aaoca_reproduction.data import prepared_receipt
        from aaoca_reproduction.preprocessing_batch import prepare_dataset

        result = prepare_dataset(config, manifest)
        receipts = [prepared_receipt(case, config) for case in manifest["cases"]]
        if result["completed"] != 2 or any(receipt["intensity_conversion"]["mapping_applications"] != 1 for receipt in receipts):
            raise ValueError("真实校准生产／消费未完成两例")
        value = {"prepared": 2, "calibrated_receipts": 2, "seconds": perf_counter() - started}
    elif args.phase in {"first", "resume"}:
        from aaoca_reproduction.training import train

        result = train(config, manifest, resume=args.phase == "resume")
        expected = 1 if args.phase == "first" else 2
        state = result["state"]
        if state["attempted_updates"] != expected or state["successful_updates"] != expected or not state["test_only"]:
            raise ValueError("累计真实更新次数或test_only状态不符")
        if args.phase == "resume" and (state["epoch"] < 1 or not (Path(config["classification"]["run_directory"]) / "best.pt").is_file()):
            raise ValueError("一次恢复后未完成首轮真实验证及best保存")
        value = {key: state[key] for key in ("attempted_updates", "successful_updates", "epoch", "phase", "test_only", "best_loss")}
        if not math.isfinite(value["best_loss"]):
            value["best_loss"] = None
        value.update(memory=result["memory"], seconds=perf_counter() - started)
    else:
        from aaoca_reproduction.prediction import predict

        result = predict(config, manifest)
        if not result["test_only"] or len(result["results"]) != 1:
            raise ValueError("预测范围或test_only状态不符")
        value = {"predictions": 1, "test_only": True, "probability": result["results"][0]["probability"],
                 "memory": result["memory"], "seconds": perf_counter() - started}
    write_json(Path(args.root) / "phase-result.json", value)


def select_inputs(args):
    sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / ".deps/torchio0196")]
    from aaoca_reproduction.audit import load_frozen
    from aaoca_reproduction.labels import read_label_rows, reviewed_labels
    from aaoca_reproduction.records import load_config, signature

    base = load_config(args.base)
    base.update(diagnoses=str(Path(args.diagnoses).resolve(strict=True)),
        localization_predictions_file=str(Path(args.localization_predictions).resolve(strict=True)),
        localization_source_policy="model_predictions_only")
    bound = load_frozen(base)
    references = reviewed_labels(read_label_rows(base["diagnoses"], base.get("diagnosis_sheet")), bound,
                                 base["label_policy"], aaoca_root=base["aaoca_root"])
    selected = [next(case for case in bound["cases"] if case["dataset"] == dataset and case["role"] == role
                     and case.get("localization_prediction") and references[case["patient_key"]]["labels"]["aaoca_present"] == target)
                for dataset, role, target in (("aaoca", "candidate_train", 1), ("imagechd", "candidate_validation", 0))]
    original = load_frozen({key: value for key, value in base.items() if key != "localization_predictions_file"})
    keys = {case["case_id"] for case in selected}
    manifest = {**original, "cases": [case for case in original["cases"] if case["case_id"] in keys],
                "scope": "authorized_two_real_patient_technical_test"}
    manifest.pop("counts", None)
    sources = {str(Path(case[key]).resolve()) for case in selected for key in ("image", "label")}
    stamps = {path: signature(path) for path in sources}
    samples = [{"dataset": case["dataset"], "role": case["role"],
                "case_key_sha256": hashlib.sha256(case["case_id"].encode()).hexdigest()} for case in selected]
    return base, manifest, stamps, samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base")
    parser.add_argument("--diagnoses")
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--localization-predictions")
    parser.add_argument("--root", type=Path, default=APPROVED_ROOT)
    parser.add_argument("--phase", choices=("prepare", "first", "resume", "predict"))
    parser.add_argument("--phase-config")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.phase:
        worker(args)
        return
    if not all((args.base, args.diagnoses, args.localization_predictions)):
        parser.error("父检查需要原训练配置、原诊断备份、正式HU与定位合同")
    base, manifest, stamps, samples = select_inputs(args)
    root = args.root.resolve()
    if root != APPROVED_ROOT or root.exists() or root.is_symlink():
        raise ValueError("仅允许本批已批准且尚不存在的专目录")
    if args.check:
        print(json.dumps({"check_only": True, "samples": samples, "root": str(root), "max_files": 30,
            "max_bytes": LIMIT_BYTES, "worker_group_limit_bytes": 8 * 2**30, "max_seconds": 1800,
            "max_attempted_updates_total": 2, "max_successful_updates_total": 2, "resumes": 1,
            "preprocessing_xyz": [215, 215, 85], "test_only_model_xyz": [64, 64, 64], "new_files": 0}), flush=True)
        return
    from windows_job_runner import WindowsJobRunner
    from aaoca_reproduction.records import read_json, signature, write_json
    from aaoca_reproduction.workflow import generate_run_configs

    if psutil.virtual_memory().available < psutil.virtual_memory().total * 0.05:
        raise MemoryError("主机5%余量不足，不启动")
    root.mkdir()
    result = {"state": "failed", "samples": samples, "phases": [], "GPU": 0,
              "max_attempted_updates_total": 2, "peak_job_committed_bytes": 0}
    started = perf_counter()

    def phase(name, config):
        command = [sys.executable, "-u", "-B", "-X", "utf8", str(Path(__file__).resolve()), "--execute",
            "--phase", name, "--phase-config", str(config), "--calibration", str(Path(args.calibration).resolve()), "--root", str(root)]
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1",
                           OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2")
        before = perf_counter()
        with (root / "console.log").open("ab", buffering=0) as log:
            job = WindowsJobRunner(command, log, PROJECT, environment, 8 * 2**30)
            try:
                while job.poll() is None:
                    vm = psutil.virtual_memory()
                    if perf_counter() - started > 1800 or vm.available < vm.total * 0.05:
                        raise RuntimeError("达到总30分钟或主机5%余量边界")
                    if os.fstat(log.fileno()).st_size > 8 * 2**20 or sum(path.is_file() for path in root.rglob("*")) > 30:
                        raise OSError("本批日志或文件数量超限")
                    sleep(0.05)
            finally:
                if job.poll() is None:
                    job.kill()
                code = job.wait()
                peak = job.memory()
                active = job.active()
                job.close()
                result["peak_job_committed_bytes"] = max(result["peak_job_committed_bytes"], peak)
                result["phases"].append({"phase": name, "exit_code": code, "active_after_exit": active, "seconds": perf_counter() - before})
            if code != 0:
                print((root / "console.log").read_text(encoding="utf-8")[-5000:], flush=True)
                raise RuntimeError("真实子阶段失败：" + name)
        return read_json(root / "phase-result.json")

    try:
        (root / ".gitignore").write_text("*\n", encoding="ascii")
        write_json(root / "manifest.json", manifest)
        base.update(project_root=root / "course", state_root=str(root / "course"), course_root=str(root / "course"),
            data_root=str(root / "data"), input_manifest=str(root / "manifest.json"), prepared_inputs={},
            classification_recipe="canonical_ras_explicit_HU_v1", prepared_input_policy="calibrated", training_policy="local_adaptation",
            intensity_calibration_file=str(Path(args.calibration).resolve(strict=True)),
            max_memory_bytes=8 * 2**30, host_memory_fraction=0.95, max_work_bytes=LIMIT_BYTES, max_work_files=30, cpu_threads=2)
        write_json(root / "base.json", json.loads(json.dumps(base, default=str)))
        generate_run_configs(base, root / "base.json", root / "configs", device="cpu", epochs=2)
        prep = root / "configs/project.aaoca_present.preprocess.json"
        train = root / "configs/project.aaoca_present.train.json"
        result["preprocessing"] = phase("prepare", prep)
        config = read_json(train)
        config.update(run_purpose="smoke", smoke_case_limit=2)
        config["classification"].update(device="cpu", gpu_count=1, precision="float32", smoke_input_shape=[64, 64, 64],
            max_update_attempts=1, artifact_budget_bytes=LIMIT_BYTES - 128 * 2**20, checkpoint_interval_updates=1)
        write_json(train, config)
        result["first"] = phase("first", train)
        config["classification"]["max_update_attempts"] = 2
        write_json(train, config)
        result["resume"] = phase("resume", train)
        run = Path(config["classification"]["run_directory"])
        record = read_json(run / "run.json")
        validation = next(case["case_id"] for case in manifest["cases"] if case["role"] == "candidate_validation")
        descriptor = {key: record["model"][key] for key in ("task", "labels", "author_release")}
        descriptor.update(path=str(run / "best.pt"), source="authorized_calibrated_smoke_best", format="local_complete_checkpoint",
            strategy=record["settings"]["strategy"], member_index=record["settings"]["member_index"], test_only=True,
            training_patient_keys=record["train_patients"], validation_patient_keys=record["validation_patients"])
        config["classification"].update(weights=[descriptor], ensemble_mode="single_model", evaluation_role="validation",
            prediction_case_ids=[validation], prediction_directory=str(root / "course/prediction"))
        write_json(root / "predict.json", config)
        result["prediction"] = phase("predict", root / "predict.json")
        result["state"] = "passed"
    finally:
        result["error"] = str(sys.exc_info()[1]) if sys.exc_info()[1] else None
        result["seconds_total"] = perf_counter() - started
        result["sources_unchanged"] = stamps == {path: signature(path) for path in stamps}
        if not result["sources_unchanged"]:
            result.update(state="failed", error="本批原始输入状态发生变化")
        entries = list(root.rglob("*"))
        if root.resolve() != APPROVED_ROOT or any(path.is_symlink() or not path.resolve().is_relative_to(root) for path in entries):
            raise ValueError("专目录归属不符，拒绝清理")
        files = [path for path in entries if path.is_file()]
        result.update(cleaned_files=len(files), cleaned_bytes=sum(path.stat().st_size for path in files))
        if result["cleaned_files"] > 30 or result["cleaned_bytes"] > LIMIT_BYTES:
            result["budget_exceeded"] = True
        print(json.dumps(result, ensure_ascii=False), flush=True)
        for path in files:
            path.unlink()
        for path in sorted((path for path in entries if path.is_dir()), key=lambda path: len(path.parts), reverse=True):
            path.rmdir()
        root.rmdir()
        print(json.dumps({"root_absent": not root.exists(), "cleaned_files": result["cleaned_files"],
                          "cleaned_bytes": result["cleaned_bytes"], "runtime_files_retained": 0}), flush=True)
    if result["state"] != "passed":
        raise RuntimeError(result["error"])


if __name__ == "__main__":
    main()
