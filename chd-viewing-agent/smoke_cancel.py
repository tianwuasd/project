# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 真实PNG文件与自身进程的取消清理检查
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from unittest import TestCase
from zoneinfo import ZoneInfo

from PIL import Image
import psutil

from chd_viewing_agent.assistant import ProcessJob
from chd_viewing_agent.reading_panel import register_cleanup_paths, run_with_cleanup


PROTECTED = "2026-11-29 | GPT-6 / 先心agent项目助手1 | 本批创建的非清理白名单保护样本\n".encode("utf-8")


def worker(image, directory):
    with Image.open(image) as source:
        if source.format != "PNG":
            raise ValueError("实际样本需要为PNG")
        source.verify()
    shutil.copyfile(image, directory / "case01_overview_axis0.png")
    (directory / "protected.txt").write_bytes(PROTECTED)
    (directory / "progress.json").write_text(json.dumps({"phase": "ready", "clinical_cases": 0, "model_calls": 0}) + "\n", encoding="utf-8")
    time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description="必须先获得本批文件许可；零病例、零模型、零外传")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    image = args.image.resolve(strict=True)
    if args.worker:
        worker(image, args.directory)
        return
    if args.report is None:
        raise ValueError("需要明确的获准报告路径")
    root = args.directory.resolve()
    report = args.report.resolve()
    if root.exists() or report.exists() or root in report.parents:
        raise FileExistsError("本批目录和报告必须为新路径，报告须放目录之外")
    root.mkdir(parents=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    before_hash = hashlib.sha256(image.read_bytes()).hexdigest()
    started = time.monotonic()
    result = {"date": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"), "model": "GPT-6", "identity": "先心agent项目助手1",
              "topic": "PNG文件取消及超时清理", "clinical_cases": 0, "model_calls": 0, "external_uploads": 0,
              "sample_bytes": image.stat().st_size, "sample_sha256": before_hash, "steps": [], "cleanup": []}
    directories = []
    try:
        for mode in ("cancel", "timeout"):
            directory = root / mode
            directory.mkdir()
            directories.append(directory)
            config = directory / "config.json"
            config.write_text(json.dumps({"date": result["date"], "model": result["model"], "identity": result["identity"], "topic": mode}, ensure_ascii=False), encoding="utf-8")
            temporary, owned = register_cleanup_paths(directory, config, 1)
            job = ProcessJob()
            observations = {"ready": False, "peak_combined_rss_sampled": 0}

            def monitor():
                rss = psutil.Process().memory_info().rss + psutil.Process(job.process.pid).memory_info().rss
                observations["peak_combined_rss_sampled"] = max(observations["peak_combined_rss_sampled"], rss)
                if (directory / "progress.json").is_file():
                    observations["ready"] = True
                    if mode == "cancel":
                        job.cancel()
                return None

            job.monitor = monitor
            command = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", "--image", str(image), "--directory", str(directory)]
            tick = time.monotonic()
            TestCase().assertRaises(InterruptedError if mode == "cancel" else TimeoutError, run_with_cleanup,
                                   job, command, Path(__file__).resolve().parent, 10 if mode == "cancel" else 5, temporary, owned, report)
            assert observations["ready"] and job.process.poll() is not None
            assert not any(path.exists() for path in owned)
            assert (directory / "protected.txt").read_bytes() == PROTECTED
            assert job.cleanup_result["files_deleted"] == 3
            result["steps"].append({"mode": mode, "seconds": time.monotonic() - tick, "process_exited": True,
                                    "protected_file_retained": True, "production_cleanup": job.cleanup_result, **observations})
        assert hashlib.sha256(image.read_bytes()).hexdigest() == before_hash
        result["status"] = "passed"
    finally:
        result["error"] = str(sys.exception()) if sys.exception() is not None else None
        result["elapsed_sec"] = time.monotonic() - started
        for directory in directories:
            allowed = {"config.json", "progress.json", "protected.txt", "case01_overview_axis0.png"}
            remaining = [path for path in directory.iterdir() if path.name in allowed]
            if any(path.is_symlink() or path.resolve().parent != directory for path in remaining):
                raise ValueError("最终清理目标归属无效")
            result["cleanup"].append({"directory": directory.name, "files": len(remaining), "bytes": sum(path.stat().st_size for path in remaining)})
            for path in remaining:
                path.unlink()
            directory.rmdir()
        root.rmdir()
        result["directory_absent"] = not root.exists()
        with report.open("a", encoding="utf-8") as stream:
            stream.write("\n\n# 2026-11-29_GPT-6_先心agent项目助手1_取消清理验证\n\n" + json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        if report.stat().st_size > 30 * 1024:
            raise ValueError("报告超过本批保留上限")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
