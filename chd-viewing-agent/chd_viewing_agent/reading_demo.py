# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 真实影像问答、Slicer显示及有界顺序阅片
import argparse
import base64
from datetime import datetime
import gc
import json
from pathlib import Path
import time

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw
import psutil
from pydantic import Field

from .assistant import ProcessJob, codex_answer
from .contracts import Contract, Budget
from .workbench import SlicerConnection, WorkbenchProfile


class ReadingCase(Contract):
    image: Path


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
    budget: Budget = Budget(ram_gb=6, max_seconds=120, max_model_calls=2, max_tool_calls=12)


def resource_check(config, additional=0, slicer_rss=0):
    memory = psutil.virtual_memory()
    rss = psutil.Process().memory_info().rss
    if rss + slicer_rss + additional > config.budget.ram_gb * 1024**3 or memory.available - additional < memory.total * .2:
        raise MemoryError("本次工作集超过任务内存上限或整机20%保留量")
    return rss


def create_sheet(array, axis, indices, window, destination, config):
    resource_check(config, 24 * 1024**2)
    if destination.exists():
        raise FileExistsError(destination)
    sheet = Image.new("L", (1536, 1608), 0)
    draw = ImageDraw.Draw(sheet)
    low, high = window
    for ordinal, index in enumerate(indices):
        selection = [slice(None)] * 3
        selection[axis] = int(index)
        plane = np.asarray(array[tuple(selection)]).T
        pixels = np.clip((plane.astype(np.float32) - low) * (255 / (high - low)), 0, 255).astype(np.uint8)
        tile = Image.fromarray(pixels).resize((512, 512), Image.Resampling.BILINEAR)
        x, y = (ordinal % 3) * 512, (ordinal // 3) * 536
        sheet.paste(tile, (x, y + 24))
        draw.text((x + 6, y + 4), f"axis={axis} index={int(index)} | native voxels; intensity unverified", fill=255)
    sheet.save(destination, format="PNG")
    if destination.stat().st_size > 3 * 1024**2:
        raise ValueError("灰度拼图超过已批准的单文件范围")
    return {"file": destination.name, "axis": axis, "indices": [int(x) for x in indices], "window_original_intensity": list(window)}


def display_slicer(connection, path, ordinal, config, image):
    native_bytes = int(np.prod(image.shape)) * image.get_data_dtype().itemsize
    memory = psutil.virtual_memory()
    slicer_rss = psutil.Process(connection.status()["pid"]).memory_info().rss
    proposed = native_bytes * 3 + 64 * 1024**2
    full = (memory.available - proposed >= memory.total * .2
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
    return connection.execute(
        "import numpy as np\n"
        "prior = getattr(slicer.modules, 'chdReadingVolume', None)\n"
        "if prior is not None: slicer.mrmlScene.RemoveNode(prior)\n"
        "slicer.modules.chdReadingVolume = None\nprior = None\nvolume = None\nimport gc\ngc.collect()\n"
        + loader +
        "if volume is None: raise RuntimeError('影像加载失败')\n"
        "slicer.modules.chdReadingVolume = volume\n"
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
    lines = ["# 2026-11-29_模型未提供_先心Agent_六例真实影像问答", "", "生成日期：" + datetime.now().isoformat(timespec="seconds"),
             "模型：各调用沿用Codex默认，CLI未返回具体模型名称。执行与记录：GPT-6 / 先心agent项目助手1。", "",
             "研究性影像诊断意见，需临床医师复核。仅抽样原始灰度图，无标签/诊断真值；患者方向、HU与毫米尺度未核实，完整病例状态不据抽样阴性判断。", ""]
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
    slicer_process = psutil.Process(connection.status()["pid"])
    schema = Path(__file__).resolve().parent.parent / "configs" / "reading.schema.json"
    system = ("你是先心CT研究阅片助手，实际观察附图。只使用附图和本次文字，不读取文件，不使用工具，不检索病例。"
              "患者方位、毫米尺度与HU未核实；axis0/1/2为原生数组轴，不视为标准解剖平面，不能判断弓侧别或给出毫米测量。"
              "不要依据心腔相对大小、血管相贴单独确诊。VSD/ASD需直接间隔开口证据，PDA需独立管腔及两端开口，异常回流需连续路径。"
              "抽样未见异常不能判定正常。给出具体观察、诊断意见、鉴别与不足；证据不够则unknown或unevaluable。"
              "可以在requests请求至多三个axis/index中心，供追加相邻连续切片。输出严格符合JSON schema的中文内容。")
    profile = WorkbenchProfile(workspace=temporary, budget=config.budget, system_prompt=system)

    def monitor():
        memory = psutil.virtual_memory()
        rss = psutil.Process().memory_info().rss
        combined_rss = rss + slicer_process.memory_info().rss
        state["peak_rss_sampled"] = max(state["peak_rss_sampled"], rss)
        state["peak_reading_and_slicer_rss_sampled"] = max(state.get("peak_reading_and_slicer_rss_sampled", 0), combined_rss)
        if memory.available < memory.total * .2 or combined_rss > config.budget.ram_gb * 1024**3:
            return "软件采样检测到内存超过预算，已停止本次模型进程"
        if time.monotonic() - started > config.max_seconds:
            return "本批时间预算耗尽"
        return None

    def save():
        state["elapsed_sec"] = time.monotonic() - started
        progress.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        report.write_text(report_text(state), encoding="utf-8")
        if report.stat().st_size > 300 * 1024:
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
        resource_check(config, 64 * 1024**2)
        display = display_slicer(connection, item.image, ordinal, config, image)
        memory = psutil.virtual_memory()
        native_bytes = int(np.prod(image.shape)) * image.get_data_dtype().itemsize
        slicer_rss = slicer_process.memory_info().rss
        cached = (memory.available - native_bytes - 256 * 1024**2 >= memory.total * .2
                  and psutil.Process().memory_info().rss + slicer_rss + native_bytes + 256 * 1024**2 <= config.budget.ram_gb * 1024**3)
        array = np.asanyarray(image.dataobj) if cached else image.dataobj
        state["peak_rss_sampled"] = max(state["peak_rss_sampled"], resource_check(config))
        sample = array[::4, ::4, ::4]
        values = sample[sample > np.percentile(sample, 30)]
        low, high = np.percentile(values, (10, 99.5))
        if not np.isfinite([low, high]).all() or high <= low:
            raise ValueError("原始灰度范围无法形成有效窗口")
        window = (float(low), float(high))
        evidence, paths = [], []
        for axis in range(3):
            indices = np.linspace(max(0, int(array.shape[axis] * .05)), min(array.shape[axis] - 1, int(array.shape[axis] * .95)), 9).astype(int)
            path = temporary / f"case{ordinal:02d}_overview_axis{axis}.png"
            evidence.append(create_sheet(array, axis, indices, window, path, config))
            paths.append(path)
            state["created_images"].append(path.name)
            state["tool_calls"] += 1
        state["phase"] = "model_overview"
        save()
        metadata = {"case": f"case{ordinal:02d}", "source_shape": list(array.shape), "geometry": "voxel_unverified", "hu_verified": False, "raw_CT_only": True, "views": evidence}
        prompt = config.question + "\n" + json.dumps(metadata, ensure_ascii=False)
        remaining = config.budget.max_model_calls - state["requests_per_case"].get(str(ordinal), 0)
        if remaining <= 0:
            raise RuntimeError("本例模型请求上限已用尽")
        if remaining == 1:
            prompt += "\n本例只剩一次模型请求，请直接给最终意见；不能请求追加切片，requests必须为空。"
        tick = time.monotonic()
        state["model_calls"] += 1
        state["requests_per_case"][str(ordinal)] = state["requests_per_case"].get(str(ordinal), 0) + 1
        save()
        first = codex_answer(profile, [{"role": "user", "content": prompt}], ProcessJob(monitor), paths, schema)
        assessment = json.loads(first["text"])
        calls = [{"round": "overview", "seconds": time.monotonic() - tick, "usage": first["usage"], "completed_item_types": first["completed_item_types"], "notifications": first["notifications"]}]
        if assessment["requests"] and remaining > 1:
            state["phase"] = "model_refinement"
            for number, request in enumerate(assessment["requests"][:3]):
                axis, center = request["axis"], request["index"]
                if axis not in (0, 1, 2) or not 0 <= center < array.shape[axis]:
                    raise ValueError("模型追加视图请求越界")
                indices = sorted(set(int(np.clip(center + delta, 0, array.shape[axis] - 1)) for delta in (-2, -1, 0, 1, 2)))
                path = temporary / f"case{ordinal:02d}_detail{number + 1}.png"
                evidence.append(create_sheet(array, axis, indices, window, path, config))
                paths.append(path)
                state["created_images"].append(path.name)
                state["tool_calls"] += 1
            tick = time.monotonic()
            state["model_calls"] += 1
            state["requests_per_case"][str(ordinal)] += 1
            save()
            final_prompt = prompt + "\n首轮观察：" + first["text"] + "\n已追加请求的连续切片（views如下）。请根据全部附图给最终诊断意见，不能再追加请求，requests必须为空。\n" + json.dumps(evidence, ensure_ascii=False)
            final = codex_answer(profile, [{"role": "user", "content": final_prompt}], ProcessJob(monitor), paths, schema)
            assessment = json.loads(final["text"])
            calls.append({"round": "refinement", "seconds": time.monotonic() - tick, "usage": final["usage"], "completed_item_types": final["completed_item_types"], "notifications": final["notifications"]})
        state["cases"].append({"ordinal": ordinal, "assessment": assessment, "evidence": evidence, "calls": calls, "display": display,
                               "coverage": "sampled_slices", "mask_used": False, "geometry": "unverified", "hu_verified": False})
        state["cases"][-1]["reading_mode"] = "native_dtype_cache" if cached else "bounded_proxy_planes"
        state["phase"] = "case_complete"
        save()
        del array, sample, values, image
        gc.collect()
    state["status"] = "complete"
    state["phase"] = "finished"
    save()
    return state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = ReadingConfig.model_validate_json(args.config.read_text(encoding="utf-8"))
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
            owned_names.update(f"case{case:02d}_detail{number}.png" for case in range(1, len(config.cases) + 1) for number in range(1, 4))
            files = [p for p in config.temporary.iterdir() if p.name in owned_names]
            if len(files) > 38 or sum(p.stat().st_size for p in files) > 150 * 1024**2:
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
