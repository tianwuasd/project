# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 获准单例全心流程及原型公式一致性检查
import argparse
from datetime import datetime
import gc
import importlib
import io
import json
from pathlib import Path
import sys
import time
import base64
from zoneinfo import ZoneInfo

from PIL import Image
from chd_viewing_agent.contracts import AgentAction, BackendConfig, Budget, CaseInput, MetadataInput
from chd_viewing_agent.knowledge import DEFINITIONS
from chd_viewing_agent.runtime import ViewingSession
from smoke_cases import PeakSampler


def reference_result(directory, session):
    sys.path.insert(0, str(directory.resolve(strict=True)))
    reference = importlib.import_module("viewing_agent")
    definitions = importlib.import_module("knowledge_base")
    knowledge = {code: definitions.DiseaseKnowledge(code, code, code, DEFINITIONS[code][0], DEFINITIONS[code][1],
        required_structures=values[0], inspection_interfaces=values[1], needs_orientation=values[2], needs_absolute_hu=values[3])
        for code, values in definitions.DISEASE_INSPECTION_SPECS.items()}
    original = reference.CHDViewingAgent(atlas_xlsx_path="not_opened", knowledge_base=knowledge)
    interfaces, ledger = {}, []
    from chd_viewing_agent.rules.registry import expand_observations
    for entry in expand_observations(session.ledger.entries):
        result = entry["result"]
        if entry["tool"] == "inspect_interface_contact":
            pair = "-".join(result["pair"])
            interfaces[pair] = result
            ledger.append({"evidence_id": entry["evidence_id"], "pair": pair,
                "contact_area_mm2": result["contact_area_mm2"], "interface_center_mm": result.get("center_mm"),
                "key_slices_xyz": result.get("key_slices_xyz"), "relative_z_in_heart": result.get("relative_z_in_heart"), "local_zoom_check": None})
        elif entry["tool"] == "render_local_zoom_strip":
            pair = "-".join(result["pair"])
            for item in ledger:
                if item["pair"] == pair:
                    item["local_zoom_check"] = {"continuity_hint": result["continuity_hint"], "relative_contrast_diff": result["relative_contrast_diff"]}
    return original._synthesize_final_diagnosis(session.vol, session.vol.profile(), interfaces, ledger)


def signature(result):
    return {"overall_status": result["overall_status"],
        "diagnoses": [(row["code"], row["certainty_level"], row["certainty_score"], row.get("subtype_hint")) for row in result["diagnoses"]],
        "unevaluable": sorted(row["code"] for row in result["unevaluable_diseases"])}


def verify_rendering(session, center):
    overview = session.initial_result["result"]
    slices = overview["images"][0]["axial_slices"]
    bz = session.vol.bbox[2]
    assert slices == [round(bz.start + fraction * (bz.stop - bz.start - 1)) for fraction in (.15, .35, .50, .65, .85)]
    assert overview["images"][0]["image_size"] == [800, 178]
    local = session.execute(AgentAction(tool_name="render_local_zoom_strip", arguments={"center_vox": center, "struct_a": "LA", "struct_b": "RA"}, call_id="approved-render-check"))["result"]
    rounded = [round(value) for value in center]
    assert local["axial_slices"] == [min(session.vol.ct.shape[2] - 1, max(0, rounded[2] + delta)) for delta in (-4, -2, 0, 2, 4)]
    assert local["image_size"] == [640, 276]
    assert local["roi_bbox_vox"][:2] == [[max(0, rounded[i] - 40), min(session.vol.ct.shape[i], rounded[i] + 40)] for i in range(2)]
    for image in [*overview["images"], local]:
        with Image.open(io.BytesIO(base64.b64decode(image["image_base64"]))) as decoded:
            assert list(decoded.size) == image["image_size"] and decoded.format == "PNG"
    return {"status": "passed", "tool_calls": session.used_calls, "axial_slices": slices,
        "overview_image_sizes": [image["image_size"] for image in overview["images"]],
        "local_image_size": local["image_size"], "local_axial_slices": local["axial_slices"],
        "local_roi_bbox_vox": local["roi_bbox_vox"], "relative_contrast_diff": local["relative_contrast_diff"],
        "in_memory_png_bytes": sum(image["png_bytes_len"] for image in [*overview["images"], local])}


def main():
    parser = argparse.ArgumentParser(description="必须取得本批单例整例/产物许可；零模型、真值、训练与外传")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--spacing-excel", type=Path, required=True)
    parser.add_argument("--metadata-key", required=True)
    parser.add_argument("--reference-demo", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--verify-render-only", action="store_true", help="同一获准批次余下2工具请求，追加既有唯一记录")
    parser.add_argument("--center", nargs=3, type=float)
    args = parser.parse_args()
    if args.verify_render_only and (not args.report.is_file() or args.center is None):
        raise ValueError("余量复核需要既有记录及已观察的真实局部坐标")
    if args.report.exists() and not args.verify_render_only:
        raise FileExistsError("验收记录已存在，禁止覆盖或重复本批")
    previous = args.report.read_text(encoding="utf-8") if args.verify_render_only else ""
    if "## 最终图像布局复核" in previous:
        raise ValueError("本批最终图像布局已经复核，禁止重复")
    case = CaseInput(dataset="imagechd", case_key="approved-whole-sample", patient_key="approved-whole-sample", split="test",
        image=args.image.resolve(strict=True), mask=args.mask.resolve(strict=True), mask_source="ground_truth",
        metadata=MetadataInput(spacing_excel=args.spacing_excel.resolve(strict=True), metadata_key=args.metadata_key,
            axis_mapping_provenance="author metadata and existing native i/j/k mapping; equal XY spacing"))
    budget = Budget(max_tool_calls=2 if args.verify_render_only else 8, max_rounds=12, max_seconds=180, ram_gb=6, cache_mb=16)
    started = time.monotonic()
    summary = {"date": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"), "model": "GPT-6", "identity": "先心agent项目助手1",
        "topic": "单例全心原型迁移验收", "selected_image": args.image.name, "clinical_cases": 1,
        "model_calls": 0, "truth_reads": 0, "training_updates": 0, "external_uploads": 0,
        "temporary_files_created": 0, "deleted_files": 0, "released_bytes": 0, "gpu_peak": "未测量；纯CPU"}
    with PeakSampler() as sampler:
        try:
            session = ViewingSession(case, BackendConfig(), budget, expert_tools=True)
            inventory_seconds = time.monotonic() - started
            if args.verify_render_only:
                summary.update(verify_rendering(session, args.center))
                summary["inventory_seconds"] = inventory_seconds
                summary["batch_cumulative_tool_calls"] = 8
                return
            overview = session.initial_result["result"]
            assert len(overview["images"]) == 3 and len(overview["images"][0]["axial_slices"]) == 5
            report = session.run()
            assert report["status"] == "completed" and report["tool_calls_used"] <= 8
            from chd_viewing_agent.rules.registry import expand_observations
            zooms = [row for row in expand_observations(report["evidence_ledger"]) if row["tool"] == "render_local_zoom_strip"]
            assert zooms and all(row["result"]["layout"] == "top_raw_bottom_contour" for row in zooms)
            assert all(len(row["result"]["axial_slices"]) == 5 for row in zooms)
            original = reference_result(args.reference_demo, session)
            from chd_viewing_agent.prototype_rules import synthesize_legacy_diagnosis
            assert signature(synthesize_legacy_diagnosis(session.vol.profile(), expand_observations(session.ledger.entries))) == signature(original)
            images = [*overview["images"], *[row["result"] for row in zooms]]
            summary.update(status="passed", source_shape=list(session.vol.source_shape), mask_source=case.mask_source,
                calibration=session.vol.metadata()["data_calibration_summary"],
                anatomy_orientation=session.vol.profile()["orientation_info"],
                inventory_seconds=inventory_seconds, tools_seconds=sum(row["elapsed_sec"] for row in report["evidence_ledger"]),
                tool_calls=report["tool_calls_used"], rounds=report["stopping"]["rounds"], termination_reason=report["termination_reason"],
                final_report=report["final_report"], reference_signature=signature(original), reference_formula_match=True,
                rendered_images=[{key: image[key] for key in ("image_size", "png_bytes_len", "view_hash")} for image in images],
                in_memory_png_bytes=sum(image["png_bytes_len"] for image in images),
                evidence_ledger=report["evidence_ledger"])
            del session, overview, report, images
            gc.collect()
        finally:
            summary["error"] = str(sys.exception()) if sys.exception() is not None else None
            summary["elapsed_seconds"] = time.monotonic() - started
            summary["sampled_peak_rss_bytes"] = sampler.peak
            summary["ram_sample_interval_seconds"] = .02
            heading = "\n## 最终图像布局复核（2026-11-30，GPT-6 / 先心agent项目助手1）\n\n" if args.verify_render_only else "# 2026-11-30_GPT-6_先心agent项目助手1_全心规则验收记录\n\n"
            content = previous + heading + json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
            if len(content.encode("utf-8")) > 100 * 1024:
                raise ValueError("本批记录超过100KiB")
            args.report.write_text(content, encoding="utf-8")
            if args.verify_render_only:
                print(json.dumps(summary, ensure_ascii=False))
    print(json.dumps({key: value for key, value in summary.items() if key != "evidence_ledger"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
