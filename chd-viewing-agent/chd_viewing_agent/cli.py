# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 本机统一入口
import argparse
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys

from .contracts import AgentAction, BackendConfig, Budget, read_config


def emit(value):
    # 2026-11-30 | GPT-6 / 先心agent项目助手1 | 常驻宿主逐行立即发送，避免双方等待输入。
    print(json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True)


def select_case(config, dataset, key):
    from .datasets import load_cases

    matches = [c for c in load_cases(config.cases, config.groups) if c.dataset == dataset and c.case_key == key]
    if len(matches) != 1:
        raise ValueError("病例必须在私有清单和冻结划分中唯一匹配")
    return matches[0]


def check_dependencies():
    packages = {name: importlib.util.find_spec(module) is not None for name, module in {
        "numpy": "numpy", "scipy": "scipy", "nibabel": "nibabel", "Pillow": "PIL", "pydantic": "pydantic",
        "psutil": "psutil", "scikit-image": "skimage", "scikit-learn": "sklearn",
        "openpyxl (atlas optional)": "openpyxl", "PyYAML (optional)": "yaml", "mcp (optional)": "mcp"}.items()}
    return {"python": sys.version.split()[0], "dependencies": packages,
            "writes": 0, "clinical_cases": 0, "model_calls": 0}


def parser():
    result = argparse.ArgumentParser(description="Q-3-agent-01/02 evidence-tracked CT research tools")
    result.add_argument("--config", type=Path)
    result.add_argument("--seg-config", type=Path, help="私有JSON/YAML/TOML双模型分割配置")
    result.add_argument("--dataset", choices=["imagechd", "chd1282"])
    result.add_argument("--case-id", dest="case_key")
    result.add_argument("--checkpoint", type=Path)
    result.add_argument("--resume", action="store_true")
    result.add_argument("--memory", type=Path)
    result.add_argument("--spacing-excel", type=Path)
    result.add_argument("--metadata-key")
    result.add_argument("--axis-mapping-source")
    result.add_argument("--max-rounds", type=int)
    result.add_argument("--min-rounds", type=int)
    result.add_argument("--no-gain-patience", type=int)
    result.add_argument("--max-tool-calls", type=int)
    result.add_argument("--max-model-calls", type=int)
    result.add_argument("--expert-tools", action="store_true")
    result.add_argument("--prompt", default="")
    result.add_argument("--backend-type", choices=["deterministic", "codex", "openai_compat", "anthropic", "gemini", "cli_agent"])
    result.add_argument("--model")
    result.add_argument("--base-url")
    result.add_argument("--api-key-env")
    result.add_argument("--codex-workspace", type=Path)
    result.add_argument("--codex-executable")
    result.add_argument("--timeout-sec", type=float)
    result.add_argument("--allow-external-data", action="store_true", default=None)
    result.add_argument("--ram-gb", type=float)
    result.add_argument("--available-fraction", type=float, help="整机允许使用比例，最大0.95；默认0.8")
    result.add_argument("--max-seconds", type=float)
    sub = result.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="依赖可用性检查，不读取病例")
    sub.add_parser("schemas", help="输出统一工具协议，不读取病例")
    sub.add_parser("knowledge", help="18类核查条件")
    sub.add_parser("run", help="预算内运行配置指定后端；不读取真值")
    sub.add_parser("header", help="只读NIfTI头及可信空间检查，不读取体素数组")
    sub.add_parser("static", help="仅使用冻结训练记忆的静态特征分类得分")
    sub.add_parser("host", help="常驻JSON行工具服务；同病例共享缓存")
    tool = sub.add_parser("tool", help="按统一协议执行一个真实工具")
    tool.add_argument("name")
    tool.add_argument("--arguments", default="{}")
    tool.add_argument("--include-images", action="store_true")
    for alias in ("overview", "slice", "contact", "zoom"):
        command = sub.add_parser(alias)
        if alias == "slice":
            command.add_argument("--plane", choices=["axial", "coronal", "sagittal"], required=True)
            command.add_argument("--index", type=int, required=True)
            command.add_argument("--ww", type=float)
            command.add_argument("--wl", type=float)
            command.add_argument("--no-overlay", action="store_true")
        if alias in {"contact", "zoom"}:
            command.add_argument("--a", required=True)
            command.add_argument("--b", required=True)
        if alias in {"contact", "zoom"}:
            command.add_argument("--center", type=float, nargs=3, required=True)
    evaluate = sub.add_parser("evaluate", help="仅对已提交的私有报告读取真值并评价")
    evaluate.add_argument("--report", type=Path, required=True)
    evaluate.add_argument("--truth", type=Path, required=True)
    evaluate.add_argument("--learn", action="store_true", help="显式写入训练记忆；仅允许train")
    faith = sub.add_parser("faithfulness", help="对真实观察图像实施一次指定干预；需要单独病例/后端许可")
    faith.add_argument("--condition", choices=["blank", "occlude", "shuffle"], required=True)
    faith.add_argument("--boxes", type=Path)
    compare = sub.add_parser("compare", help="检查多个私有报告的同病例同预算合同")
    compare.add_argument("reports", type=Path, nargs="+")
    return result


def main():
    args = parser().parse_args()
    if args.command == "check":
        emit(check_dependencies())
        return
    if args.command == "knowledge":
        from .knowledge import textbook

        emit(textbook())
        return
    if args.command == "schemas":
        from .toolbox import tool_schemas

        emit(tool_schemas(args.expert_tools, ct_only=not bool(args.seg_config), segmentation_enabled=bool(args.seg_config)))
        return
    if args.command == "compare":
        from .evaluation import compare_same_budget

        emit(compare_same_budget({str(p): json.loads(p.read_text(encoding="utf-8")) for p in args.reports}))
        return
    if args.config is None or not args.dataset or not args.case_key:
        raise ValueError("病例操作需要--config、--dataset和--case-id")
    config = read_config(args.config)
    segmentation_config = None
    seg_file = args.seg_config or config.segmentation_config_file
    if seg_file is not None:
        from .segmentation_config import read_segmentation_config
        segmentation_config = read_segmentation_config(seg_file)
    backend_overrides = {name: getattr(args, name) for name in ("model", "base_url", "api_key_env", "codex_workspace", "codex_executable", "timeout_sec", "allow_external_data") if getattr(args, name) is not None}
    if args.backend_type:
        backend_overrides["backend_type"] = args.backend_type
    if backend_overrides:
        config = config.model_copy(update={"backend": BackendConfig.model_validate({**config.backend.model_dump(), **backend_overrides})})
    case = select_case(config, args.dataset, args.case_key)
    if args.spacing_excel is not None:
        from .contracts import MetadataInput

        values = {**case.metadata.model_dump(), "spacing_excel": args.spacing_excel.resolve(strict=True),
                  "metadata_key": args.metadata_key or case.metadata.metadata_key, "axis_mapping_provenance": args.axis_mapping_source or case.metadata.axis_mapping_provenance,
                  "excel_layout": "imagechd" if case.dataset == "imagechd" else "dicom2nii"}
        case = case.model_copy(update={"metadata": MetadataInput.model_validate(values)})
    overrides = {name: getattr(args, name) for name in ("min_rounds", "max_rounds", "no_gain_patience", "max_tool_calls", "max_model_calls", "ram_gb", "available_fraction", "max_seconds") if getattr(args, name) is not None}
    if overrides:
        config = config.model_copy(update={"budget": Budget.model_validate({**config.budget.model_dump(), **overrides})})
    if args.command == "header":
        import nibabel as nib
        import numpy as np

        image = nib.load(case.image)
        if len(image.shape) != 3:
            raise ValueError("需要三维CT")
        if case.geometry == "verified_nifti_ras":
            if image.header.get_xyzt_units()[0] != "mm" or not (int(image.header["sform_code"]) or int(image.header["qform_code"])):
                raise ValueError("可信NIfTI需要毫米单位和有效qform/sform")
            if np.allclose(image.affine, np.eye(4)) or not np.isfinite(image.affine).all() or abs(np.linalg.det(image.affine[:3, :3])) < 1e-9:
                raise ValueError("可信患者空间的affine无效")
        from .spatial import resolve_case_geometry

        matrix, calibration, geometry = resolve_case_geometry(image, case)

        emit({"source_shape": list(image.shape), "source_affine_ras": matrix.tolist() if calibration["patient_orientation_verified"] else None,
              "calibration": calibration,
              "geometry": geometry, "mask_source": case.mask_source,
              "slicer_additional_bytes_estimate": int(np.prod(image.shape)) * 32, "estimate_basis": "32 bytes/voxel：仅CT、显示和加载临时工作集估计；实际峰值可能变化",
              "voxel_array_reads": 0})
        return
    from .learning import TrainingMemory

    if args.command != "evaluate" and args.memory is not None:
        raise PermissionError("CT独立推理不读取旧标签辅助记忆")
    memory = TrainingMemory.load(args.memory) if args.memory and args.memory.exists() else TrainingMemory()
    memory.validate_groups(config.groups)
    if args.command == "evaluate":
        from .datasets import case_fingerprint
        from .evaluation import metrics, read_truth_after_submission

        report = json.loads(args.report.read_text(encoding="utf-8"))
        if report["case_fingerprint"] != case_fingerprint(case) or report["split"] != case.split:
            raise ValueError("报告与当前冻结病例不一致")
        truth = read_truth_after_submission(args.truth, case, report)
        emit({"metrics": metrics([(report, truth)]), "non_ct_excluded": truth.non_ct_labels, "derived_labels": truth.derived_labels})
        if args.learn:
            if args.memory is None:
                raise ValueError("训练写入需要明确--memory私有路径")
            memory.learn(case, report, truth.codes)
            memory.save(args.memory)
        return
    from .runtime import ViewingSession

    session = ViewingSession(case, config.backend, config.budget, args.checkpoint, args.resume,
                             memory if args.memory else None, "backend" if args.command in {"run", "faithfulness"} else "host",
                             args.condition if args.command == "faithfulness" else None,
                             json.loads(args.boxes.read_text(encoding="utf-8")) if args.command == "faithfulness" and args.boxes else None,
                             expert_tools=args.expert_tools, user_prompt=args.prompt, segmentation_config=segmentation_config,
                             progress_callback=(lambda event: emit({"protocol": "chd-progress-v1", "event": event})) if args.command == "host" else None)
    try:
        return _execute_session(session, args, memory, case)
    finally:
        session.close()


def _execute_session(session, args, memory, case):
    from .toolbox import without_images

    if args.command == "static":
        from .learning import static_feature_baseline

        emit(static_feature_baseline(memory, case, session.vol.profile()))
        return
    if args.command in {"run", "faithfulness"}:
        emit(session.run())
        return
    if args.command == "host":
        emit({"protocol": "chd-host-json-v1", "inventory": session.initial_result["evidence"], "observation": session.initial_result,
            "tools": session.schemas(), "tool_calls_used": session.used_calls, "rounds": session.tracker.state["rounds"]})
        for line in sys.stdin:
            action = AgentAction.model_validate_json(line)
            if action.tool_name == "run_agent":
                if action.arguments:
                    raise ValueError("宿主运行控制不接收工具参数")
                session.on_event = lambda event: emit({"protocol": "chd-progress-v1", "event": event})
                report = session.run()
                report["display_views"] = session.last_views()
                emit(report)
            else:
                result = session.overview_response() if action.tool_name == "look_whole_heart" and session.used_calls == 1 else session.execute(action)
                if session.final is not None:
                    result["report"] = session.report()
                emit(result)
            session.save()
            if session.final is not None:
                break
        return
    names = {"overview": "look_whole_heart", "slice": "render_slice_view" if args.expert_tools else "view_slice", "contact": "inspect_interface_contact" if args.expert_tools else "check_connection", "zoom": "render_local_zoom_strip"}
    if args.command == "tool":
        name, arguments = args.name, json.loads(args.arguments)
    else:
        name = names[args.command]
        arguments = {}
        if args.command == "slice":
            if args.expert_tools:
                arguments = {"plane": args.plane, "slice_index": args.index, "window_width": args.ww, "window_level": args.wl, "overlay": not args.no_overlay}
            else:
                if args.ww is not None or args.wl is not None:
                    raise ValueError("手动窗宽窗位需要--expert-tools；默认自动调窗")
                arguments = {"plane": args.plane, "target": args.index, "overlay": False}
        elif args.command in {"contact", "zoom"}:
            arguments = {"struct_a": args.a, "struct_b": args.b}
            if args.command in {"contact", "zoom"}:
                arguments["center_vox"] = args.center
    result = session.overview_response() if name == "look_whole_heart" else session.execute(AgentAction(tool_name=name, arguments=arguments, call_id="host_cli"))
    session.save()
    if session.final is not None:
        result["report"] = session.report()
    emit(result if getattr(args, "include_images", False) else without_images(result))
