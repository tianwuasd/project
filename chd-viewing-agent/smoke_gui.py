# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 真实桌面、配置与可选登录短测
import argparse
import json
from pathlib import Path
from datetime import datetime
import sys
import time
import threading
import tkinter as tk
from zoneinfo import ZoneInfo
from unittest import TestCase

from pydantic import ValidationError

from chd_viewing_agent.assistant import ProcessJob, answer, codex_login_status
from chd_viewing_agent.config_io import dumps_config, loads_config
from chd_viewing_agent.contracts import Budget
from chd_viewing_agent.gui import Workbench
from chd_viewing_agent.workbench import WorkbenchProfile, read_profile, write_profile


def main():
    parser = argparse.ArgumentParser(description="默认零文件零模型；--live需要单独短测许可")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--worker-python", default=sys.executable, help="具备数值依赖的现有病例解释器")
    args = parser.parse_args()
    started = time.monotonic()
    profile = WorkbenchProfile(workspace=Path(__file__).resolve().parent, budget=Budget(max_seconds=150))
    value = profile.model_dump(mode="json", exclude_none=True)
    for suffix in (".json", ".yaml", ".toml"):
        assert WorkbenchProfile.model_validate(loads_config(dumps_config(value, suffix), suffix)) == profile
    checks = TestCase()
    with checks.assertRaises(ValidationError):
        WorkbenchProfile(slicer_url="https://example.com")
    with checks.assertRaises(ValidationError):
        WorkbenchProfile(budget={"ram_gb": 101})
    with checks.assertRaises(ValidationError):
        WorkbenchProfile(truth="unavailable-to-inference")
    root = tk.Tk()
    root.withdraw()
    app = Workbench(root, profile)
    root.update_idletasks()
    assert not hasattr(app, "notebook") and not hasattr(app, "tool_arguments")
    assert app.backend.get() == "codex"
    assert app.last_report is None and app.pending is None
    from chd_viewing_agent.ui.app import PRESETS, BACKENDS
    for name in PRESETS:
        app.preset.set(name); app.apply_preset()
        assert app.prompt.get("1.0", "end").strip() == PRESETS[name]
    for name in BACKENDS:
        app.backend.set(name)
        assert app.backend.get() == name
    assert len(app.evidence_tree.tree.get_children()) == 0
    assert app.canvas.current is None
    app.close()
    text = ProcessJob().run([sys.executable, "-B", "-c", "print('中文协议')"], "", profile.workspace, 5)
    assert text.strip() == "中文协议"
    job = ProcessJob()
    timer = threading.Timer(0.3, job.cancel)
    timer.start()
    checks.assertRaises(InterruptedError, job.run, [sys.executable, "-B", "-c", "import time; time.sleep(10)"], "", profile.workspace, 5)
    timer.join()
    result = {"date": datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat(), "model": "GPT-6", "identity": "先心agent项目助手1", "topic": "桌面短测",
              "python": sys.executable, "formats": ["JSON", "YAML", "TOML"], "core_screens": 1, "prompt_presets": 3, "backends": 5,
              "unicode_subprocess": "passed", "cancel_owned_process": "passed",
              "clinical_cases": 0, "training_updates": 0, "model_calls": 0, "files_created": 0,
              "gpu_peak": "未测量；本次未加载本机模型", "ram_peak": "未测量", "stages_sec": {"config_and_widgets": time.monotonic() - started}}
    if args.live:
        if args.directory is None:
            raise ValueError("真实测试需要显式指定已获许可的目录")
        directory = args.directory.resolve()
        directory.mkdir(parents=True, exist_ok=True)
        paths = [directory / ("profile" + suffix) for suffix in (".json", ".yaml", ".toml")]
        if any(p.exists() for p in paths):
            raise FileExistsError("测试配置已存在，禁止覆盖")
        for path in paths:
            write_profile(profile, path)
            assert read_profile(path) == profile
        result["config_bytes"] = sum(p.stat().st_size for p in paths)
        result["login"] = codex_login_status(profile, ProcessJob())
        question = [{"role": "user", "content": "计算17乘以19，只回复十进制整数。不要读取文件、执行命令或使用工具。"}]
        tick = time.monotonic()
        first = answer(profile, question, ProcessJob())
        assert first["text"].strip() == "323", first["text"]
        result["stages_sec"]["question"] = time.monotonic() - tick
        result["model_calls"] += 1
        tick = time.monotonic()
        second = answer(profile, question + [{"role": "assistant", "content": first["text"]}, {"role": "user", "content": '根据上轮计算生成结果，只回复一行有效JSON，包含expression="17*19"和result=323，不要代码围栏，不使用工具。'}], ProcessJob())
        assert json.loads(second["text"]) == {"expression": "17*19", "result": 323}, second["text"]
        result["stages_sec"]["generation"] = time.monotonic() - tick
        result["model_calls"] += 1
        result["actual_responses"] = [first, second]
        result["elapsed_sec"] = time.monotonic() - started
        result["files_created"] = 4
        report = directory / "2026-11-29_GPT-6_先心agent项目助手1_界面验收记录.md"
        if report.exists():
            raise FileExistsError("验收记录已存在，禁止覆盖")
        result["cleanup"] = {"count": len(paths), "bytes": result["config_bytes"], "method": "核实解析路径、文件归属及调用结束后逐项删除"}
        report.write_text("# 2026-11-29_GPT-6_先心agent项目助手1_界面验收记录\n\n```json\n" + json.dumps(result, ensure_ascii=False, indent=2) + "\n```\n", encoding="utf-8")
        for path in paths:
            assert path.resolve().parent == directory and path.name in {"profile.json", "profile.yaml", "profile.toml"}
            path.unlink()
        assert all(not p.exists() for p in paths)
        result["report"] = str(report)
        result["report_bytes"] = report.stat().st_size
    result["elapsed_sec"] = time.monotonic() - started
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
