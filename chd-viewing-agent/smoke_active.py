# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 获准单病例局部工具与最终报告检查
import argparse
from datetime import datetime
import json
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import nibabel as nib
import numpy as np
import psutil

from chd_viewing_agent.contracts import AgentAction, BackendConfig, Budget, CaseInput, MetadataInput
from chd_viewing_agent.runtime import ViewingSession
from smoke_cases import PeakSampler


def main():
    parser = argparse.ArgumentParser(description="仅用于单独许可的1例局部验证；零模型、零图片文件、零训练")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--spacing", nargs=3, type=float, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if not args.report.is_file() or args.report.stat().st_size > 80 * 1024:
        raise ValueError("需要已获准追加的既有私有验收记录，大小不超过80KiB")
    shape = nib.load(args.image).shape
    begin = [max(0, (int(size) - width) // 2) for size, width in zip(shape, (128, 128, 32))]
    roi = tuple((start, min(int(size), start + width)) for start, size, width in zip(begin, shape, (128, 128, 32)))
    case = CaseInput(dataset="imagechd", case_key="local-sample", patient_key="local-sample", split="test",
        image=args.image.resolve(strict=True), mask=args.mask.resolve(strict=True), mask_source="ground_truth",
        geometry="local_mm", geometry_provenance="approved_excel_spacing_extraction", local_spacing_mm=tuple(args.spacing), roi_vox=roi,
        metadata=MetadataInput(z_spacing_is_estimate=True))
    budget = Budget(max_tool_calls=6, max_seconds=120, ram_gb=1, max_rounds=8, no_gain_patience=2, cache_mb=4)
    started = time.monotonic()
    result = {"date": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"), "model": "GPT-6", "identity": "先心agent项目助手1",
        "topic": "单例局部几何显示与早停", "clinical_cases": 1, "model_calls": 0, "truth_reads": 0, "training_updates": 0,
        "created_temporary_files": 0, "deleted_files": 0, "released_bytes": 0, "gpu_peak": "未测量；未使用GPU"}
    with PeakSampler() as sampling:
        try:
            session = ViewingSession(case, BackendConfig(), budget)
            loaded = time.monotonic()
            result["load_and_overview_seconds"] = loaded - started
            args_slice = {"plane": "coronal", "slice_index": 64}
            first = session.execute(AgentAction(tool_name="render_slice_view", arguments=args_slice, call_id="first"))
            repeated = session.execute(AgentAction(tool_name="render_slice_view", arguments=args_slice, call_id="repeated"))
            duplicate = session.execute(AgentAction(tool_name="render_slice_view", arguments=args_slice, call_id="duplicate"))
            assert repeated["evidence"]["cache_hit"] and duplicate["evidence"]["info_gain"] == 0
            assert first["result"] == repeated["result"]
            assert not first["result"]["hu_verified"]
            assert not session.vol.intensity["hu_verified"]
            assert np.allclose(session.vol.spacing, args.spacing)
            assert session.vol.metadata()["coordinate_system"] == "local_mm"
            expected = first["result"]["image_size"]
            ratio = (128 * args.spacing[0]) / (32 * args.spacing[2])
            assert abs((expected[0] / 3) / (expected[1] - 36) - ratio) < .02
            report = session.run()
            assert report["tool_calls_used"] == 4 and report["status"] == "completed"
            assert report["termination_reason"] == "no_new_evidence"
            assert report["final_report"]["overall_status"] == "indeterminate"
            assert len(report["submission"]["judgments"]) == 18
            assert all(row["state"] in {"unknown", "unevaluable"} for row in report["submission"]["judgments"])
            result.update(status="passed", source_shape=list(shape), local_shape=list(session.vol.ct.shape), roi_vox=roi,
                origin_in_source=session.vol.origin.tolist(), calibration=session.vol.metadata()["data_calibration_summary"],
                cache_hit=True, tool_calls=report["tool_calls_used"], stopping=report["stopping"],
                final_report=report["final_report"], window=[first["result"]["window_width"], first["result"]["window_level"]], image_size=expected,
                checks_seconds=time.monotonic() - loaded)
        finally:
            import sys

            result["error"] = str(sys.exception()) if sys.exception() is not None else None
            result["elapsed_seconds"] = time.monotonic() - started
            result["sampled_peak_rss_bytes"] = max(sampling.peak, psutil.Process().memory_info().rss)
            content = "\n\n## 2026-11-29｜GPT-6 / 先心agent项目助手1｜获准单例局部验证\n\n" + json.dumps(result, ensure_ascii=False, indent=2) + "\n"
            if len(content.encode()) > 20 * 1024:
                raise ValueError("本轮追加内容超过20KiB")
            with args.report.open("a", encoding="utf-8") as stream:
                stream.write(content)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
