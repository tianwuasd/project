# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 获准单例几何规则与真实内存图像交互验收
import argparse
from collections import Counter
from datetime import datetime
import gc
import json
from pathlib import Path
import sys
import time
import tkinter as tk
from zoneinfo import ZoneInfo

from chd_viewing_agent.contracts import AgentAction, BackendConfig, Budget, CaseInput, MetadataInput
from chd_viewing_agent.evaluation import declared_judgments
from chd_viewing_agent.knowledge import baseline_judgments
from chd_viewing_agent.runtime import ViewingSession
from chd_viewing_agent.toolbox import tool_schemas
from chd_viewing_agent.ui.app import Workbench
from chd_viewing_agent.ui.state import source_point
from smoke_cases import PeakSampler


def main():
    parser = argparse.ArgumentParser(description="仅在本批病例与唯一报告许可后执行；零模型/真值/图片文件")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--spacing-excel", type=Path, required=True)
    parser.add_argument("--metadata-key", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError("本批记录已存在，禁止覆盖或追加病例")
    case = CaseInput(dataset="imagechd", case_key="approved-rule-sample", patient_key="approved-rule-sample", split="test", image=args.image,
        mask=args.mask, mask_source="ground_truth", metadata=MetadataInput(spacing_excel=args.spacing_excel, metadata_key=args.metadata_key,
            axis_mapping_provenance="existing native i/j/k mapping; author metadata equal XY spacing"))
    summary = {"date": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"), "model": "GPT-6", "identity": "先心agent项目助手1",
        "topic": "规则与交互界面验收", "case_image": args.image.name, "clinical_cases": 1, "model_calls": 0, "truth_reads": 0,
        "training_updates": 0, "external_uploads": 0, "temporary_files": 0, "deleted_files": 0, "released_bytes": 0, "gpu": "未使用；未测量"}
    started = time.monotonic()
    with PeakSampler() as sampler:
        try:
            session = ViewingSession(case, BackendConfig(), Budget(max_tool_calls=12, max_rounds=12, max_seconds=180, ram_gb=6, cache_mb=32), expert_tools=True)
            initial = session.initial_result["result"]["images"]
            pairs = {}
            for a, b in (("LV", "RV"), ("LA", "RA"), ("AO", "PA")):
                pairs[a] = session.execute(AgentAction(tool_name="inspect_interface_contact", arguments={"struct_a": a, "struct_b": b}, call_id=a))["result"]
            for name in ("measure_chamber_balance", "measure_outflow_topology", "analyze_aortic_arch", "count_superior_venous_trunks", "coronary_root_check"):
                result = session.execute(AgentAction(tool_name=name, arguments={}, call_id=name))["result"]
                json.dumps(result, allow_nan=False)
            repeat = session.execute(AgentAction(tool_name="measure_chamber_balance", arguments={}, call_id="cache-repeat"))
            assert repeat["evidence"]["cache_hit"]
            center = pairs["LA"]["center_vox"]
            if center is None:
                raise ValueError("获准病例未提供房间界面中心，本批停止")
            zoom = session.execute(AgentAction(tool_name="render_local_zoom_strip", arguments={"center_vox": center, "struct_a": "LA", "struct_b": "RA"}, call_id="local"))["result"]
            single = session.execute(AgentAction(tool_name="render_slice_view", arguments={"plane": "axial", "slice_index": round(center[2]), "overlay": False}, call_id="raw"))["result"]
            session.execute(AgentAction(tool_name="submit_diagnosis", arguments={"judgments": baseline_judgments(case.dataset, set(session.vol.names))}, call_id="final"))
            report = session.report()
            final = report["final_report"]
            summary.update(tool_calls=session.used_calls, final_report=final,
                stage_seconds=[{"tool": row["tool"], "seconds": row["elapsed_sec"]} for row in session.ledger.entries])
            assert len(final["implemented_rule_codes"]) == 18
            assert {row["code"] for row in final["unevaluable_diseases"]} >= {"RAA", "DSVC", "APVC", "AAOCA"}
            declared = declared_judgments(report)
            assert all(row["state"] in {"unknown", "unevaluable"} for row in declared if row["code"] not in final["evaluated_rule_codes"])
            root = tk.Tk(); root.withdraw()
            app = Workbench(root)
            try:
                from chd_viewing_agent.ui.tabs.case_tab import CaseViewer
                from chd_viewing_agent.ui.widgets.tool_form import ToolForm
                viewer = CaseViewer(root, app)
                viewer.update_result({**report, "display_views": [*initial, zoom, single]})
                root.update_idletasks()
                zoom_entry = next(row for row in session.ledger.entries if row["tool"] == "render_local_zoom_strip")
                viewer.select(zoom_entry)
                assert viewer.canvas.views[viewer.canvas.current]["view_hash"] == zoom["view_hash"]
                for mode in ("纯原图", "轮廓叠加", "并排对照"):
                    viewer.canvas.mode.set(mode); viewer.canvas.draw()
                viewer.canvas.scale(1.25)
                assert viewer.canvas.zoom == 1.25
                assert source_point(zoom_entry) == tuple(zoom["center_vox"])
                viewer.review(zoom_entry, "影像不可评价", "界面检查，不形成临床复核结论")
                assert len(viewer.state.annotations) == 1
                form = ToolForm(root, tk.StringVar())
                form.configure_case(tool_schemas(True), session.vol.names, session.vol.ct.shape)
                form.select("render_slice_view")
                form.fields["slice_index"][0].set(str(round(center[2])))
                assert form.arguments("render_slice_view")["plane"] == "axial"
                summary["gui_checks"] = ["真实PNG证据选择", "原图/轮廓/对照", "缩放", "源图坐标", "内存复核", "专家Schema表单"]
            finally:
                app.close()
            summary.update(status="passed", source_shape=list(session.vol.source_shape), tool_calls=session.used_calls, cache_hit=True,
                final_report=final, state_counts=dict(Counter(row["state"] for row in declared)),
                stage_seconds=[{"tool": row["tool"], "seconds": row["elapsed_sec"]} for row in session.ledger.entries],
                calibration=session.vol.metadata()["data_calibration_summary"],
                untested=["新增阳性病种的临床准确率", "带已定位路径的弓段/瓣口", "SVC/冠脉专项掩膜", "真实VLM/厂商API/MCP", "实际Slicer联动", "真实批次PNG结束/取消预览"])
            del session, report, initial, zoom, single, app
            gc.collect()
        finally:
            summary["error"] = None if sys.exception() is None else str(sys.exception())
            summary["elapsed_seconds"] = time.monotonic() - started
            summary["sampled_peak_rss_bytes"] = sampler.peak
            summary["ram_sample_interval_seconds"] = .02
            content = "# 2026-11-30_GPT-6_先心agent项目助手1_规则与界面验收记录\n\n" + json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
            if len(content.encode("utf-8")) > 100 * 1024:
                raise ValueError("本批记录超过100KiB")
            args.report.write_text(content, encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "final_report"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
