# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 真实影像问答、Slicer显示及有界顺序阅片
import argparse
import base64
from datetime import datetime
import gc
import hashlib
import json
from pathlib import Path
import time
from typing import Literal

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw
import psutil
from pydantic import Field, model_validator

from .assistant import ProcessJob, codex_answer
from .contracts import Contract, Budget, MetadataInput
from .config_io import load_config_file
from .diagnosis import ExplorationAssessment, diagnosis_summary, validate_visual_assessment
from .knowledge import textbook
from .metadata import calibrate_intensity, direction_labels, resolve_spacing
from .stopping import InformationGainTracker
from .prompts import SYSTEM_PROMPT
from .workbench import SlicerConnection, WorkbenchProfile


class ReadingCase(Contract):
    image: Path
    metadata: MetadataInput = MetadataInput()
    geometry: Literal["voxel", "local_mm", "verified_nifti_ras"] = "voxel"
    geometry_provenance: str = "unverified"
    local_spacing_mm: tuple[float, float, float] | None = None
    hu_verified: bool = False
    roi_vox: tuple[tuple[int, int], tuple[int, int], tuple[int, int]] | None = None


class ReadingConfig(Contract):
    date: str = "2026-11-29"
    model: str = "GPT-6"
    identity: str = "先心agent项目助手1"
    topic: str = "获准的六例真实影像演示"
    cases: tuple[ReadingCase, ...] = Field(min_length=1, max_length=6)
    temporary: Path
    report: Path
    allow_openai_images: bool = False
    slicer_url: str = "http://127.0.0.1:2016"
    question: str
    max_seconds: float = 1800
    continue_zero_call_failure: bool = False
    continue_remaining_budget: bool = False
    budget: Budget = Budget(ram_gb=6, max_seconds=120, max_model_calls=16, max_tool_calls=32)
    max_views_per_case: int = Field(default=32, ge=3, le=32)
    max_requests_per_round: int = Field(default=3, ge=1, le=3)
    show_slicer: bool = True
    report_limit_kb: int = Field(default=300, ge=10, le=300)

    @model_validator(mode="after")
    def reading_budget(self):
        if self.budget.max_tool_calls < 3 or self.budget.max_model_calls < 2:
            raise ValueError("影像问答预算至少包含三张概览及两次模型请求，最终收口计入其中")
        return self


def resource_check(config, additional=0, slicer_rss=0):
    memory = psutil.virtual_memory()
    rss = psutil.Process().memory_info().rss
    if rss + slicer_rss + additional > config.budget.ram_gb * 1024**3 or memory.available - additional < memory.total * (1-config.budget.available_fraction):
        raise MemoryError(f"本次工作集超过任务内存上限或整机{1-config.budget.available_fraction:.0%}保留量")
    return rss


def create_sheet(array, axis, indices, window, destination, config, calibration=None):
    resource_check(config, 24 * 1024**2)
    if destination.exists():
        raise FileExistsError(destination)
    columns = len(indices) if len(indices) <= 5 else 3
    rows = int(np.ceil(len(indices) / columns))
    tile_side = 160 if len(indices) == 5 else 384 if len(indices) == 1 else 512
    sheet = Image.new("L", (columns * tile_side, rows * (tile_side + 24)), 0)
    draw = ImageDraw.Draw(sheet)
    low, high = window
    for ordinal, index in enumerate(indices):
        selection = [slice(None)] * 3
        selection[axis] = int(index)
        plane = np.asarray(array[tuple(selection)]).T
        pixels = np.clip((plane.astype(np.float32) - low) * (255 / (high - low)), 0, 255).astype(np.uint8)
        tile = Image.fromarray(pixels)
        spacing = None if calibration is None else calibration.get("spacing_mm")
        axes = [i for i in range(3) if i != axis]
        physical = np.asarray([tile.width, tile.height]) * (np.asarray(spacing)[axes] if spacing else 1)
        target = tuple(max(1, round(v)) for v in physical * tile_side / physical.max())
        tile = tile.resize(target, Image.Resampling.BILINEAR)
        x, y = (ordinal % columns) * tile_side, (ordinal // columns) * (tile_side + 24)
        sheet.paste(tile, (x + (tile_side - tile.width) // 2, y + 24 + (tile_side - tile.height) // 2))
        mode = "unverified" if calibration is None else calibration["intensity_mode"]
        draw.text((x + 6, y + 4), f"axis={axis} index={int(index)} | {mode}", fill=255)
        labels = direction_labels(None if calibration is None else calibration.get("axis_codes"), axes[0], axes[1])
        draw.text((x + 2, y + 24 + tile_side // 2), labels["left"], fill=255)
        draw.text((x + tile_side - 12, y + 24 + tile_side // 2), labels["right"], fill=255)
        draw.text((x + tile_side // 2, y + 24), labels["top"], fill=255)
        draw.text((x + tile_side // 2, y + tile_side + 8), labels["bottom"], fill=255)
    if sum(p.stat().st_size for p in config.temporary.iterdir() if p.is_file()) + 3 * 1024**2 > 150 * 1024**2:
        raise MemoryError("本批临时文件容量不足以新增图像")
    sheet.save(destination, format="PNG")
    if destination.stat().st_size > 3 * 1024**2:
        raise ValueError("灰度拼图超过已批准的单文件范围")
    return {"file": destination.name, "axis": axis, "indices": [int(x) for x in indices], "window_original_intensity": list(window),
            "physical_aspect_ratio_used": bool(spacing), "raw_image": True,
            "view_hash": hashlib.sha256(destination.read_bytes()).hexdigest()}


def display_slicer(connection, path, ordinal, config, image, calibration=None):
    native_bytes = int(np.prod(image.shape)) * image.get_data_dtype().itemsize
    memory = psutil.virtual_memory()
    slicer_rss = psutil.Process(connection.status()["pid"]).memory_info().rss
    proposed = native_bytes * 3 + 64 * 1024**2
    full = (memory.available - proposed >= memory.total * (1-config.budget.available_fraction)
            and psutil.Process().memory_info().rss + slicer_rss + proposed <= config.budget.ram_gb * 1024**3)
    resource_check(config, proposed if full else 64 * 1024**2, slicer_rss)
    if full:
        loader = "volume = slicer.util.loadVolume(" + repr(str(path)) + ", {'name': " + repr(f"Research case {ordinal:02d} - UNVERIFIED SPACE") + "})\n"
        coverage = "whole_input_display_unverified_geometry"
    else:
        start = [max(0, (size - width) // 2) for size, width in zip(image.shape, (128, 128, 64))]
        stop = [min(size, begin + width) for size, begin, width in zip(image.shape, start, (128, 128, 64))]
        roi = np.asarray(image.dataobj[tuple(slice(a, b) for a, b in zip(start, stop))])
        payload = base64.b64encode(np.ascontiguousarray(roi.transpose(2, 1, 0)).tobytes()).decode("ascii")
        loader = ("import base64\nvolume = slicer.mrmlScene.AddNewNodeByClass('vtkMRMLScalarVolumeNode', " + repr(f"Research case {ordinal:02d} - PARTIAL VOXEL ROI") + ")\n"
                  "pixels = np.frombuffer(base64.b64decode(" + repr(payload) + "), dtype=" + repr(str(roi.dtype)) + ").reshape(" + repr(tuple(reversed(roi.shape))) + ")\n"
                  "slicer.util.updateVolumeFromArray(volume, pixels)\nvolume.SetAttribute('CHD.SourceVoxelOrigin', " + repr(json.dumps(start)) + ")\n")
        coverage = "partial_voxel_roi_display_only"
    scale = "" if calibration is None or calibration["spacing_mm"] is None else "volume.SetSpacing(" + repr(tuple(calibration["spacing_mm"])) + ")\n"
    if calibration and calibration["patient_orientation_verified"] and full:
        scale = ""
    return connection.execute(
        "import numpy as np\n"
        "prior = getattr(slicer.modules, 'chdReadingVolume', None)\n"
        "if prior is not None: slicer.mrmlScene.RemoveNode(prior)\n"
        "slicer.modules.chdReadingVolume = None\nprior = None\nvolume = None\nimport gc\ngc.collect()\n"
        + loader +
        "if volume is None: raise RuntimeError('影像加载失败')\n"
        "slicer.modules.chdReadingVolume = volume\n" + scale +
        "volume.SetAttribute('CHD.Geometry', 'unverified_display_only')\n"
        "slicer.app.layoutManager().setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)\n"
        "slicer.util.setSliceViewerLayers(background=volume, foreground=None, label=None)\n"
        "slicer.util.resetSliceViews()\n"
        "for name in ('Red', 'Yellow', 'Green'): slicer.app.layoutManager().sliceWidget(name).mrmlSliceNode().SetSliceVisible(True)\n"
        "slicer.util.resetThreeDViews()\n"
        "display = volume.GetDisplayNode()\ndisplay.AutoWindowLevelOn()\n"
        "slicer.util.mainWindow().setWindowTitle(" + repr(f"3D Slicer | Research case {ordinal:02d} | Geometry and HU UNVERIFIED") + ")\n"
        "slicer.util.mainWindow().showNormal()\nslicer.util.mainWindow().raise_()\n"
        "__execResult = {'node': volume.GetID(), 'geometry': 'unverified_display_only', 'coverage': " + repr(coverage) + ", 'clinical_measurements_allowed': False}"
    )


def report_text(state):
    lines = ["# 2026-11-29_模型未提供_先心Agent_真实影像问答", "", "生成日期：" + datetime.now().isoformat(timespec="seconds"),
             "模型：各调用沿用Codex默认，CLI未返回具体模型名称。执行与记录：GPT-6 / 先心agent项目助手1。", "",
             "研究性影像诊断意见，需临床医师复核。仅使用原始灰度图，无标签/诊断真值；间距、方向和HU的来源逐例记录，完整病例状态不据抽样阴性判断。确定性分数未经校准。", ""]
    for row in state["cases"]:
        lines += [f"## 病例{row['ordinal']:02d}", ""]
        for key, label in (("findings", "所见"), ("impression", "诊断意见"), ("differential", "鉴别考虑"), ("limitations", "限制")):
            lines += [label + "：", *["- " + item for item in row["assessment"][key]], ""]
        lines += ["状态：" + row["assessment"]["state"], "", "真实记录：", "```json", json.dumps(row, ensure_ascii=False, indent=2), "```", ""]
    lines += ["## 运行记录", "", "```json", json.dumps({k: v for k, v in state.items() if k != "cases"}, ensure_ascii=False, indent=2), "```"]
    return "\n".join(lines)


def run(config: ReadingConfig):
    if not config.allow_openai_images:
        raise PermissionError("必须有本批影像向OpenAI传输的明确许可")
    if config.budget.max_model_calls < 2:
        raise ValueError("影像主动检查至少需要两次模型预算，含最终收口请求")
    temporary = config.temporary.resolve(strict=True)
    report = config.report.resolve()
    prior_failures = []
    previous_calls, previous_tools = 0, 0
    if report.exists():
        if not (config.continue_zero_call_failure or config.continue_remaining_budget):
            raise FileExistsError("最终报告已存在，禁止覆盖或自动重跑")
        prior = json.loads(report.read_text(encoding="utf-8").rsplit("```json\n", 1)[1].split("\n```", 1)[0])
        zero_call = config.continue_zero_call_failure and prior["model_calls"] == 0
        remaining_call = config.continue_remaining_budget and prior.get("current") == 1 and prior["model_calls"] == 1 and "额外工具事件" in prior.get("error", "")
        if prior["status"] != "failed" or not (zero_call or remaining_call):
            raise ValueError("不符合本批显式剩余额度继续条件，禁止重复模型调用")
        previous_calls, previous_tools = prior["model_calls"], prior["tool_calls"]
        prior_failures = prior.get("prior_attempt_failures", prior.get("prior_zero_call_failures", [])) + [{"phase": prior["phase"], "error": prior.get("error"), "model_calls": previous_calls, "cleanup": prior["cleanup"]}]
    progress = temporary / "progress.json"
    if progress.exists():
        raise FileExistsError("本批已有进度，禁止自动重复调用模型")
    state = {"date": config.date, "model": "模型未提供（Codex默认配置）", "identity": config.identity,
             "status": "started", "phase": "connecting", "cases": [], "model_calls": 0, "tool_calls": 0,
             "training_updates": 0, "truth_reads": 0, "created_images": [], "peak_rss_sampled": 0,
             "gpu_peak": "未测量；未加载本机模型", "cleanup": "pending"}
    state["prior_attempt_failures"] = prior_failures
    state["model_calls"], state["tool_calls"] = previous_calls, previous_tools
    state["requests_per_case"] = {"1": previous_calls} if previous_calls else {}
    started = time.monotonic()
    connection = SlicerConnection(config.slicer_url)
    slicer_process = psutil.Process(connection.status()["pid"]) if config.show_slicer else None
    from .rules.registry import config_path
    schema = config_path("reading.schema.json")
    action_schema = schema.with_name("reading.action.schema.json")
    system = SYSTEM_PROMPT + "本宿主直接提供PNG和脱敏元数据。axis0/1/2为原生数组轴。探索阶段以inspect_slices/requests提出程序动作，最多三个axis/index中心；只输出动作与所见。不要执行CLI命令、读取文件或检索病例。最终阶段以submit_diagnosis输出整体状态、诊断列表、证据和确定性，requests为空；严格符合当前阶段JSON schema。"
    profile = WorkbenchProfile(workspace=temporary, budget=config.budget, system_prompt=system)
    active_job = None
    next_resource_sample = 0
    state["resource_sample_interval_seconds"] = 0.5

    def monitor():
        nonlocal next_resource_sample
        if time.monotonic() - started > config.max_seconds:
            return "本批时间预算耗尽"
        if time.monotonic() < next_resource_sample:
            return None
        next_resource_sample = time.monotonic() + .5
        memory = psutil.virtual_memory()
        rss = psutil.Process().memory_info().rss
        combined_rss = rss + (slicer_process.memory_info().rss if slicer_process else 0)
        cli_rss = 0
        if active_job is not None and active_job.process is not None:
            processes = {p.info["pid"]: p.info for p in psutil.process_iter(["pid", "ppid", "memory_info"], ad_value=None)}
            owned = {active_job.process.pid}
            while True:
                expanded = owned | {pid for pid, row in processes.items() if row["ppid"] in owned}
                if expanded == owned:
                    break
                owned = expanded
            cli_rss = sum(processes[pid]["memory_info"].rss for pid in owned if pid in processes and processes[pid]["memory_info"] is not None)
        combined_rss += cli_rss
        state["peak_rss_sampled"] = max(state["peak_rss_sampled"], rss)
        state["peak_cli_tree_observable_rss_sampled"] = max(state.get("peak_cli_tree_observable_rss_sampled", 0), cli_rss)
        state["peak_task_observable_rss_sampled"] = max(state.get("peak_task_observable_rss_sampled", 0), combined_rss)
        state["peak_reading_and_slicer_rss_sampled"] = max(state.get("peak_reading_and_slicer_rss_sampled", 0), combined_rss)
        if memory.available < memory.total * (1-config.budget.available_fraction) or combined_rss > config.budget.ram_gb * 1024**3:
            return "软件采样检测到内存超过预算，已停止本次模型进程"
        return None

    def save():
        state["elapsed_sec"] = time.monotonic() - started
        state["calibration_status"] = state.get("active_case", {}).get("calibration", {})
        progress.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        report.write_text(report_text(state), encoding="utf-8")
        if report.stat().st_size > config.report_limit_kb * 1024:
            raise ValueError("结果报告超过已批准范围")

    save()
    for ordinal, item in enumerate(config.cases, 1):
        if time.monotonic() - started > config.max_seconds:
            raise TimeoutError("本批时间预算耗尽，进度及已有结果已保留")
        state["current"] = ordinal
        state["phase"] = "loading"
        save()
        image = nib.load(item.image)
        if len(image.shape) != 3:
            raise ValueError("需要三维CT")
        if item.roi_vox is not None and any(a < 0 or b <= a or b > image.shape[i] for i, (a, b) in enumerate(item.roi_vox)):
            raise ValueError("局部区域超出源图像范围")
        origin = [a for a, _ in item.roi_vox] if item.roi_vox else [0, 0, 0]
        region = tuple(slice(a, b) for a, b in item.roi_vox) if item.roi_vox else (slice(None),) * 3
        local_shape = [b - a for a, b in item.roi_vox] if item.roi_vox else list(image.shape)
        verified_geometry = item.geometry == "verified_nifti_ras"
        if verified_geometry and (item.geometry_provenance == "unverified" or image.header.get_xyzt_units()[0] != "mm" or np.allclose(image.affine, np.eye(4)) or not (int(image.header["sform_code"]) or int(image.header["qform_code"]))):
            raise ValueError("患者空间需要已核实转换来源、有效非identity的毫米affine")
        if item.geometry == "local_mm" and item.local_spacing_mm is None:
            raise ValueError("local_mm需要显式间距")
        calibration = resolve_spacing(image, item.metadata, item.local_spacing_mm, verified_geometry)
        calibration["axis_codes"] = list(nib.aff2axcodes(image.affine)) if verified_geometry else None
        calibration["source_shape"] = list(image.shape)
        calibration["local_shape"] = local_shape
        calibration["voxel_origin_in_source"] = origin
        calibration["evaluated_scope"] = "sampled_slices"
        resource_check(config, 64 * 1024**2)
        display = display_slicer(connection, item.image, ordinal, config, image, calibration) if config.show_slicer else {"status": "not_requested"}
        memory = psutil.virtual_memory()
        native_bytes = int(np.prod(local_shape)) * image.get_data_dtype().itemsize
        slicer_rss = slicer_process.memory_info().rss if slicer_process else 0
        cached = (memory.available - native_bytes - 256 * 1024**2 >= memory.total * (1-config.budget.available_fraction)
                  and psutil.Process().memory_info().rss + slicer_rss + native_bytes + 256 * 1024**2 <= config.budget.ram_gb * 1024**3)
        resource_check(config, native_bytes + 64 * 1024**2, slicer_rss)
        array = np.asanyarray(image.dataobj[region]) if item.roi_vox or cached else image.dataobj
        state["peak_rss_sampled"] = max(state["peak_rss_sampled"], resource_check(config))
        calibration.update(calibrate_intensity(array, item.hu_verified, item.metadata.hu_provenance))
        window = tuple(calibration["window"])
        evidence, paths = [], []
        for axis in range(3):
            indices = np.asarray([round(fraction * (array.shape[axis] - 1)) for fraction in (.15, .35, .50, .65, .85)]) if axis == 2 else np.asarray([array.shape[axis] // 2])
            path = temporary / f"case{ordinal:02d}_overview_axis{axis}.png"
            evidence.append({"evidence_id": f"EV_{len(evidence) + 1:04d}", **create_sheet(array, axis, indices, window, path, config, calibration)})
            evidence[-1]["source_indices"] = [int(index) + origin[axis] for index in indices]
            paths.append(path)
            state["created_images"].append(path.name)
            state["tool_calls"] += 1
        tracker = InformationGainTracker(config.budget)
        tracker.observe("inventory")
        calls, assessment, termination, tool_results = [], None, None, []
        executed = set()
        case_tools = 3
        while True:
            used = state["requests_per_case"].get(str(ordinal), 0)
            termination = termination or tracker.reason(case_tools, used, True)
            if time.monotonic() - started >= config.max_seconds - min(config.budget.max_seconds, config.max_seconds / 3):
                termination = termination or "final_time_reserved"
            if len(paths) >= config.max_views_per_case:
                termination = termination or "max_views_reached"
            finalizing = termination is not None
            if used >= config.budget.max_model_calls:
                raise RuntimeError("本例模型预算耗尽，禁止额外收口请求")
            metadata = {"case": f"case{ordinal:02d}", "source_shape": list(array.shape), "calibration": calibration,
                        "raw_CT_only": True, "views": evidence, "knowledge": textbook(), "previous_assessment": assessment,
                        "phase": "finalize" if finalizing else "inspection", "termination_reason": termination,
                        "remaining_requests_including_this": config.budget.max_model_calls - used,
                        "remaining_view_budget": min(config.max_views_per_case - len(paths), config.budget.max_tool_calls - case_tools),
                        "max_requests_this_round": config.max_requests_per_round, "tool_results": tool_results,
                        "inspection_rounds": tracker.state["rounds"], "min_rounds": config.budget.min_rounds,
                        "instruction": "仅提交最终报告，requests必须为空" if finalizing else "按尚缺证据主动选择局部切片；达到最少轮次后可声明无新有用信息"}
            state["phase"] = "model_finalization" if finalizing else "model_inspection"
            state["active_case"] = {"ordinal": ordinal, "evidence": evidence, "calibration": calibration, "calls": calls, "stopping": tracker.state, "last_assessment": assessment, "request_pending": True}
            remaining_seconds = config.max_seconds - (time.monotonic() - started)
            if remaining_seconds <= 0:
                raise TimeoutError("本批时间预算耗尽，已有观察保留")
            tick = time.monotonic()
            state["model_calls"] += 1
            state["requests_per_case"][str(ordinal)] = used + 1
            save()
            current_profile = profile.model_copy(update={"budget": profile.budget.model_copy(update={"max_seconds": min(profile.budget.max_seconds, remaining_seconds)})})
            active_job = ProcessJob(monitor)
            response = codex_answer(current_profile, [{"role": "user", "content": config.question + "\n" + json.dumps(metadata, ensure_ascii=False)}], active_job, paths, schema if finalizing else action_schema)
            assessment = validate_visual_assessment(json.loads(response["text"]), evidence, calibration, True) if finalizing else ExplorationAssessment.model_validate_json(response["text"]).model_dump(mode="json")
            calls.append({"round": len(calls) + 1, "phase": state["phase"], "seconds": time.monotonic() - tick, "model": response["model"],
                "action": assessment["action"], "requested_views": assessment["requests"], "findings": assessment["findings"], "reason": assessment.get("reason"),
                "images_sent": response["image_count"], "usage": response["usage"], "completed_item_types": response["completed_item_types"], "notifications": response["notifications"]})
            state["active_case"].update(last_assessment=assessment, request_pending=False)
            save()
            if finalizing:
                break
            if assessment["action"] == "stop_inspection":
                if assessment["requests"]:
                    raise ValueError("停止探索动作不能同时请求切片")
                termination = tracker.accept_stop("no_more_useful_info")
                continue
            if not assessment["requests"]:
                raise ValueError("inspect_slices需要至少一个实际切片请求")
            if len(assessment["requests"]) > config.max_requests_per_round:
                raise ValueError("模型请求超过本批每轮视图上限")
            new_keys = []
            for request in assessment["requests"]:
                axis, center = request["axis"], request["index"]
                if not 0 <= center < array.shape[axis]:
                    raise ValueError("模型追加视图请求越界")
                indices = [int(np.clip(center + delta, 0, array.shape[axis] - 1)) for delta in (-4, -2, 0, 2, 4)]
                key = json.dumps([axis, indices, window])
                repeated = key in executed
                if case_tools >= config.budget.max_tool_calls:
                    termination = "max_tool_calls_reached"
                    break
                case_tools += 1
                state["tool_calls"] += 1
                if not repeated:
                    if len(paths) >= config.max_views_per_case:
                        termination = "max_views_reached"
                        break
                    number = len(paths) - 2
                    path = temporary / f"case{ordinal:02d}_detail{number}.png"
                    evidence.append({"evidence_id": f"EV_{len(evidence) + 1:04d}", **create_sheet(array, axis, indices, window, path, config, calibration)})
                    evidence[-1]["source_indices"] = [index + origin[axis] for index in indices]
                    paths.append(path)
                    state["created_images"].append(path.name)
                    executed.add(key)
                    new_keys.append(key)
                matching = next(row for row in evidence if row["axis"] == axis and row["indices"] == indices)
                tool_results.append({"tool": "inspect_slices", "axis": axis, "indices": indices,
                    "evidence_id": matching["evidence_id"], "view_hash": matching["view_hash"], "cache_hit": repeated})
            tracker.observe(json.dumps(sorted(new_keys)) if new_keys else "repeated_views", cache_hit=not new_keys)
            save()
        final_report = {**assessment["prototype_submission"], "termination_reason": termination} if "prototype_submission" in assessment else diagnosis_summary(assessment["judgments"], termination, calibration, evidence)
        state["cases"].append({"ordinal": ordinal, "assessment": assessment, "evidence": evidence, "calls": calls, "display": display,
                               "coverage": "sampled_slices", "mask_used": False, "calibration": calibration,
                               "final_report": final_report, "stopping": tracker.state, "tool_results": tool_results,
                               "minimum_rounds_completed": tracker.state["rounds"] >= config.budget.min_rounds})
        state["cases"][-1]["reading_mode"] = "native_dtype_cache" if cached else "bounded_proxy_planes"
        state["phase"] = "case_complete"
        save()
        state.pop("active_case", None)
        del array, image
        gc.collect()
    state["status"] = "complete"
    state["phase"] = "finished"
    save()
    return state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    source = args.config.resolve(strict=True)
    config = ReadingConfig.model_validate(load_config_file(source))
    cases = tuple(item.model_copy(update={"image": (source.parent / item.image).resolve(strict=True),
        "metadata": item.metadata.model_copy(update={"spacing_excel": (source.parent / item.metadata.spacing_excel).resolve(strict=True)}) if item.metadata.spacing_excel else item.metadata}) for item in config.cases)
    config = config.model_copy(update={"cases": cases, "temporary": (source.parent / config.temporary).resolve(strict=True), "report": (source.parent / config.report).resolve()})
    if not config.temporary.is_dir() or args.config.resolve().parent != config.temporary.resolve():
        raise ValueError("本批配置必须在指定临时目录")
    before = {p.name for p in config.temporary.iterdir()}
    if before != {args.config.name}:
        raise ValueError("临时目录已有其他内容，禁止覆盖或清理")
    run_started = time.monotonic()
    try:
        result = run(config)
    finally:
        import sys

        progress = config.temporary / "progress.json"
        if progress.exists():
            state = json.loads(progress.read_text(encoding="utf-8"))
            state["elapsed_sec"] = time.monotonic() - run_started
            if sys.exception() is not None:
                state["status"] = "failed"
                state["error"] = str(sys.exception())
            owned_names = {args.config.name, "progress.json"}
            owned_names.update(f"case{case:02d}_overview_axis{axis}.png" for case in range(1, len(config.cases) + 1) for axis in range(3))
            owned_names.update(f"case{case:02d}_detail{number}.png" for case in range(1, len(config.cases) + 1) for number in range(1, config.max_views_per_case - 2))
            files = [p for p in config.temporary.iterdir() if p.name in owned_names]
            if len(files) > len(config.cases) * config.max_views_per_case + 2 or sum(p.stat().st_size for p in files) > 150 * 1024**2:
                raise ValueError("本批产物超出已批准范围")
            state["cleanup"] = {"files": len(files), "bytes": sum(p.stat().st_size for p in files), "state": "completed"}
            for path in files:
                if path.resolve().parent != config.temporary.resolve() or path.is_symlink():
                    raise ValueError("清理目标归属无效")
                path.unlink()
            if not any(config.temporary.iterdir()):
                config.temporary.rmdir()
            state["cleanup"]["directory_absent"] = not config.temporary.exists()
            config.report.write_text(report_text(state), encoding="utf-8")
    print(json.dumps({"status": result["status"], "cases": len(result["cases"]), "report": str(config.report)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
