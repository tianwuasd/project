# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 获准单例五工具与单屏真实内存图像验收
import argparse
from datetime import datetime
import gc
import json
from pathlib import Path
import sys
import time
import tkinter as tk
from zoneinfo import ZoneInfo

from chd_viewing_agent.contracts import AgentAction, BackendConfig, Budget, CaseInput, MetadataInput
from chd_viewing_agent.runtime import ViewingSession
from chd_viewing_agent.toolbox import tool_schemas, images_in, without_images
from chd_viewing_agent.rules.registry import RuleEngine
from chd_viewing_agent.ui.app import Workbench
from chd_viewing_agent.ui.state import source_point
from smoke_cases import PeakSampler

FIELDS = {"evidence_id", "tool", "status", "summary", "metrics", "coords_mm", "key_slices_xyz", "images", "budget_remaining"}


def compact_final(report):
    result = {key: value for key, value in report.items() if key != "diagnoses"}
    result["diagnoses"] = []
    for row in report["diagnoses"]:
        finding = {key: value for key, value in row.items() if key != "supporting_evidence"}
        finding["supporting_evidence"] = [{key: value for key, value in item.items() if key in {"evidence_id", "tool", "pair", "contact_area_mm2", "interface_center_mm", "key_slices_xyz", "relative_z_in_heart"}} for item in row["supporting_evidence"]]
        result["diagnoses"].append(finding)
    return result


def main():
    parser = argparse.ArgumentParser(description="需本批单例、8观察+1提交及唯一报告许可；零模型/真值/图片文件")
    for name in ("image", "mask", "spacing-excel", "report"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--metadata-key", required=True)
    parser.add_argument("--max-observations", type=int, choices=(4, 8), default=8)
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError("本批记录已存在，禁止重复本批")
    case = CaseInput(dataset="imagechd", case_key="approved-five-tool-sample", patient_key="approved-five-tool-sample", split="test", image=args.image,
        mask=args.mask, mask_source="ground_truth", metadata=MetadataInput(spacing_excel=args.spacing_excel, metadata_key=args.metadata_key,
            axis_mapping_provenance="existing native i/j/k mapping; author metadata equal XY spacing"))
    summary = {"date": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"), "model": "GPT-6", "identity": "先心agent项目助手1",
        "topic": "五工具单屏验收", "case_image": args.image.name, "clinical_cases": 1, "model_calls": 0, "truth_reads": 0,
        "training_updates": 0, "external_uploads": 0, "temporary_files": 0, "deleted_files": 0, "released_bytes": 0, "gpu_peak": "未使用；未测量"}
    started = time.monotonic()
    with PeakSampler() as sampler:
        try:
            session = ViewingSession(case, BackendConfig(), Budget(max_tool_calls=args.max_observations, max_rounds=12, max_seconds=180, ram_gb=6, cache_mb=32))
            assert set(session.initial_result["result"]) == FIELDS
            assert len(tool_schemas()) == 5 and len(RuleEngine().rules) == 18
            def execute(name, **arguments):
                action = AgentAction(tool_name=name, arguments=arguments, call_id=f"real-{session.used_calls}")
                value = session.execute(action)
                assert set(value["result"]) == FIELDS and value["result"]["evidence_id"] == value["evidence"]["evidence_id"]
                session.backend.observe_tool_result(action, json.dumps(without_images(value)), list(images_in(value["result"])))
                return value
            first = execute("check_connection", struct_a="LV", struct_b="RV")
            reverse, pa = None, None
            if args.max_observations == 8:
                reverse = execute("check_connection", struct_a="RV", struct_b="LV")
                assert reverse["evidence"]["cache_hit"]
                assert [row["view_hash"] for row in first["result"]["images"]] == [row["view_hash"] for row in reverse["result"]["images"]]
            ao = execute("check_vessel", structure="AO")
            if args.max_observations == 8:
                pa = execute("check_vessel", structure="PA")
            single = execute("view_slice", plane="axial", target="AO", overlay=False)
            report = session.run()
            assert report["status"] == "completed" and report["tool_calls_used"] <= args.max_observations
            assert report["termination_reason"] == "max_tool_calls_reached"
            actual = {row["evidence_id"] for row in report["evidence_ledger"]}
            assert all(row["evidence_ids"] and set(row["evidence_ids"]) <= actual for row in report["submission"]["prototype_submission"]["diagnoses"])
            summary.update(status="tools_passed", tool_calls=report["tool_calls_used"], final_submissions=1,
                termination_reason=report["termination_reason"], final_report=compact_final(report["final_report"]), reverse_pair_cache_hit=reverse is not None,
                source_shape=list(session.vol.source_shape), stage_seconds=[{"tool": row["tool"], "seconds": row["elapsed_sec"], "cache_hit": row["cache_hit"]} for row in report["evidence_ledger"]],
                vessel_metrics={name: {key: item for key, item in value["result"]["metrics"]["diameter_curve"].items() if key in {"state", "reference_diameter_mm", "minimum_diameter_mm", "diameter_ratio", "narrowest_center_vox", "method", "anatomical_segments_verified"}} for name, value in (("AO", ao), ("PA", pa)) if value is not None})
            report["display_views"] = session.last_views()
            root = tk.Tk(); root.withdraw()
            app = Workbench(root)
            try:
                app.show_case_result(report); root.update_idletasks()
                app.select_evidence(first["evidence"])
                assert app.canvas.current is not None
                current = app.canvas.current
                app.canvas.previous(1)
                assert app.canvas.current == (current+1) % len(app.canvas.views)
                assert source_point(first["evidence"]) == tuple(first["result"]["key_slices_xyz"])
                assert app.summary.get("1.0", "end").strip()
                summary["gui"] = {"single_screen": True, "real_image_navigation": True, "evidence_selection": True, "source_voxel": True, "raw_json_in_memory": True}
            finally:
                app.close()
            summary["status"] = "passed"
            summary["untested"] = ["新增阳性病种临床准确率", "真实模型/API/MCP", "实际Slicer", "真实模型中途取消及父进程PNG清理"]
            del session, report, app, first, reverse, ao, pa, single
            gc.collect()
        finally:
            summary["error"] = None if sys.exception() is None else str(sys.exception())
            summary["elapsed_seconds"] = time.monotonic()-started
            summary["sampled_peak_rss_bytes"] = sampler.peak
            summary["sample_interval_seconds"] = .02
            content = "# 2026-11-30_GPT-6_先心agent项目助手1_五工具单屏验收记录\n\n" + json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
            if len(content.encode("utf-8")) > 100*1024:
                raise ValueError("本批记录超过100KiB")
            args.report.write_text(content, encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key not in {"final_report", "vessel_metrics"}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
