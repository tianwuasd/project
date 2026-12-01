# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 仅在具体许可范围启动真实单例串行分割与诊断
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

import psutil

from chd_viewing_agent.assistant import ProcessJob
from chd_viewing_agent.case_host import CaseHost
from chd_viewing_agent.contracts import read_config
from chd_viewing_agent.datasets import load_cases
from chd_viewing_agent.segmentation_config import read_segmentation_config, preflight
from chd_viewing_agent.segmentation_cleanup import segmentation_cleanup_plan, cleanup_segmentation_files
from chd_viewing_agent.workspace_cleanup import model_cleanup_plan, cleanup_model_files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seg-config", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--case", required=True)
    args = parser.parse_args()
    start = time.monotonic()
    config = read_config(args.config)
    seg = preflight(read_segmentation_config(args.seg_config))
    rows = [row for row in load_cases(config.cases, config.groups) if row.case_key == args.case and row.dataset == "imagechd"]
    if len(rows) != 1 or rows[0].roi_vox is not None:
        raise ValueError("短测需要一例明确的完整ImageCHD输入")
    temporary = args.seg_config.resolve().parent
    model_root = temporary/"codex"
    model_root.mkdir(exist_ok=False)
    model_plan = model_cleanup_plan(model_root, 4, 12)
    seg_plan = segmentation_cleanup_plan(seg)
    progress_path = temporary/"progress.json"
    if progress_path.exists():
        raise FileExistsError("本批进度已存在；禁止重复启动")
    job, host, report = ProcessJob(), None, None
    record = {"date": datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat(), "model": "GPT-6", "identity": "先心agent项目助手1",
        "topic": "真实单例双模型与诊断验收", "case_key": args.case, "training_updates": 0, "ground_truth_reads": 0,
        "requested_model": "gpt-6.1-sol", "call_limits": {"voxtell": 1, "medsam3_initial": 1, "medsam3_refinement": 3, "vision_model": 4, "tools": 12}}
    command = [sys.executable, "-X", "utf8", "-B", str(Path(__file__).parent/"run.py"), "--config", str(args.config),
        "--seg-config", str(args.seg_config), "--dataset", "imagechd", "--case-id", args.case, "--backend-type", "codex",
        "--model", "gpt-6.1-sol", "--codex-workspace", str(model_root), "--allow-external-data", "--max-rounds", "4",
        "--max-tool-calls", "12", "--max-model-calls", "4", "--max-seconds", str(config.budget.max_seconds),
        "--ram-gb", str(config.budget.ram_gb), "--available-fraction", str(config.budget.available_fraction),
        "--prompt", "仅按本批预算基于原始CT及本次模型预测核查，至少选择一个有意义的局部观察，保留未定项，禁止读取人工GT或疾病答案，最终提交真实证据报告。", "host"]
    try:
        host = CaseHost(command, Path(__file__).resolve().parent, config.budget.max_seconds+30)
        report = host.execute("run_agent", {}, job)
        record.update(status=report["status"], tools=report["tool_calls_used"], model_calls=report["usage"]["model_requests"],
            elapsed_sec=report["elapsed_sec"], stopping=report["termination_reason"], final_report=report["final_report"],
            deliverables=report.get("deliverables"), segmentation_cleanup=report.get("segmentation_cleanup"),
            sampled_main_rss_bytes=report["memory_peak_rss_sampled_bytes"])
    finally:
        failure = sys.exception()
        if host is not None:
            record["last_progress"] = {key: value for key, value in (host.latest_progress or {}).items() if key != "observation"}
            record["segmentation_stage_history"] = host.progress_history
            host.close()
            record["worker_stderr_tail"] = host.stderr[-3000:]
        record["cleanup_segmentation_remaining"] = cleanup_segmentation_files(seg_plan)
        record["cleanup_model_remaining"] = cleanup_model_files(model_plan)
        record["wall_sec"] = time.monotonic()-start
        if failure is not None:
            record.update(status="failed", error={"type": type(failure).__name__, "message": str(failure)[-4000:]})
        progress_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        previous = json.loads(args.receipt.read_text(encoding="utf-8"))
        previous.setdefault("dual_segmentation_acceptance_attempts", []).append(record)
        args.receipt.write_text(json.dumps(previous, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({key: record.get(key) for key in ("status", "wall_sec", "tools", "model_calls", "deliverables", "error")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
