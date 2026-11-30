# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 影像问题、逐例进度与诊断结果页面
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk
from .config_io import dumps_config, load_config_file


def register_cleanup_paths(temporary, config_path, count, max_views_per_case=32):
    temporary, config_path = Path(temporary), Path(config_path)
    if temporary.is_symlink():
        raise ValueError("本批目录不能是符号链接")
    temporary = temporary.resolve(strict=True)
    config_path = config_path.resolve(strict=True)
    if config_path.parent != temporary or not 1 <= count <= 6 or not 3 <= max_views_per_case <= 32:
        raise ValueError("本批路径或病例数量无效")
    if {p.name for p in temporary.iterdir()} != {config_path.name}:
        raise ValueError("本批启动前目录中已有其他内容")
    owned = [config_path, temporary / "progress.json"]
    owned += [temporary / f"case{case:02d}_overview_axis{axis}.png" for case in range(1, count + 1) for axis in range(3)]
    owned += [temporary / f"case{case:02d}_detail{number}.png" for case in range(1, count + 1) for number in range(1, max_views_per_case - 2)]
    return temporary, owned


def run_with_cleanup(job, command, cwd, timeout, temporary, owned, report):
    report = Path(report)
    if report.resolve() in {path.resolve() for path in owned}:
        raise ValueError("正式报告不能与临时清理路径重合")
    try:
        return job.run(command, "", cwd, timeout)
    finally:
        if job.process is not None and job.process.poll() is None:
            raise RuntimeError("本批进程尚未退出，未执行清理")
        interrupted = sys.exception() is not None
        existing = [path for path in owned if path.exists()]
        if any(path.is_symlink() or path.resolve().parent != temporary or not path.is_file() for path in existing):
            raise ValueError("本批清理目标归属发生变化")
        deleted_bytes = sum(path.stat().st_size for path in existing)
        job.preview_records = {path.name: __import__("base64").b64encode(path.read_bytes()).decode("ascii") for path in existing if path.suffix.lower() == ".png"}
        for path in existing:
            path.unlink()
        if temporary.exists() and not any(temporary.iterdir()):
            temporary.rmdir()
        job.cleanup_result = {"date": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
            "model": "GPT-6", "identity": "先心agent项目助手1", "topic": "父进程退出后核对固定白名单清理",
            "interrupted": interrupted, "files_deleted": len(existing), "bytes_deleted": deleted_bytes,
            "directory_absent": not temporary.exists(), "error": str(sys.exception()) if interrupted else None}
        note = "\n\n父进程清理核验：" + json.dumps(job.cleanup_result, ensure_ascii=False) + "\n"
        if report.exists() and report.stat().st_size + len(note.encode("utf-8")) > 300 * 1024:
            raise ValueError("清理已完成，报告剩余容量不足以追加核验记录")
        with report.open("a", encoding="utf-8") as stream:
            stream.write(note)


class ReadingPanel(ttk.Frame):
    def __init__(self, notebook, owner, config_path=None):
        super().__init__(notebook, padding=10)
        self.owner = owner
        self.config_path = tk.StringVar(value=str(config_path or ""))
        self.data = None
        notebook.add(self, text="影像问答")
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        ttk.Entry(bar, textvariable=self.config_path, state="readonly").pack(side="left", fill="x", expand=True)
        ttk.Button(bar, text="选择本批私有输入", command=self.choose).pack(side="left", padx=8)
        ttk.Button(bar, text="开始所选病例看片", command=self.start).pack(side="right")
        ttk.Label(self, text="仅运行明确批准的病例。原始灰度拼图通过当前Codex登录发送至OpenAI；不发送真值、掩膜、原病例编号或源路径。", wraplength=1000).pack(anchor="w", pady=8)
        self.question = scrolledtext.ScrolledText(self, height=5, wrap="word", font=("Microsoft YaHei UI", 10))
        self.question.pack(fill="x")
        self.phase = tk.StringVar(value="尚未开始")
        ttk.Label(self, textvariable=self.phase).pack(anchor="w", pady=8)
        from .ui.tabs.reading_tab import ReadingDashboard
        panes = ttk.Panedwindow(self, orient="horizontal"); panes.pack(fill="both", expand=True)
        self.dashboard = ReadingDashboard(panes); panes.add(self.dashboard, weight=1)
        right = ttk.Notebook(panes); panes.add(right, weight=1)
        self.summary = scrolledtext.ScrolledText(right, wrap="word", state="disabled")
        right.add(self.summary, text="结构化诊断摘要")
        self.results = scrolledtext.ScrolledText(right, wrap="word", font=("Microsoft YaHei UI", 10), state="disabled")
        right.add(self.results, text="完整报告")
        if config_path:
            self.load()

    def choose(self):
        self.owner.ensure_idle()
        path = filedialog.askopenfilename(filetypes=[("本批输入", "*.json *.yaml *.yml *.toml")])
        if path:
            self.config_path.set(path)
            self.load()

    def load(self):
        source = Path(self.config_path.get()).resolve(strict=True)
        self.data = load_config_file(source)
        for field in ("temporary", "report"):
            self.data[field] = str((source.parent / self.data[field]).resolve())
        for case in self.data["cases"]:
            case["image"] = str((source.parent / case["image"]).resolve(strict=True))
            if case.get("metadata", {}).get("spacing_excel"):
                case["metadata"]["spacing_excel"] = str((source.parent / case["metadata"]["spacing_excel"]).resolve(strict=True))
        self.question.delete("1.0", "end")
        self.question.insert("1.0", self.data["question"])
        self.dashboard.reset(len(self.data["cases"]))
        self.phase.set(f"已选择{len(self.data['cases'])}例；每例模型上限{self.data.get('budget', {}).get('max_model_calls', 16)}次（含最终请求），视图上限{self.data.get('max_views_per_case', 32)}张；先全心概览再局部核查")

    def start(self):
        self.owner.ensure_idle()
        if self.data is None:
            raise ValueError("请先选择本批获准的私有输入")
        text = self.question.get("1.0", "end").strip()
        if not text:
            raise ValueError("请填写影像问题")
        report = Path(self.data["report"])
        if report.exists() and not (self.data.get("continue_zero_call_failure") or self.data.get("continue_remaining_budget")):
            raise FileExistsError("本批已有报告，不自动重新请求模型")
        if not self.data.get("allow_openai_images"):
            raise PermissionError("本批没有允许向OpenAI发送影像")
        self.data["question"] = text
        source = Path(self.config_path.get())
        source.write_text(dumps_config(self.data, source.suffix), encoding="utf-8")
        root = Path(__file__).resolve().parent.parent
        command = [self.owner.profile.worker_python, "-B", "-m", "chd_viewing_agent.reading_demo", "--config", self.config_path.get()]
        temporary, owned = register_cleanup_paths(self.data["temporary"], self.config_path.get(), len(self.data["cases"]), self.data.get("max_views_per_case", 32))

        def execute(job):
            return run_with_cleanup(job, command, root, self.data.get("max_seconds", 1800) + 30, temporary, owned, report)

        def done(result):
            self.show_report()
            self.dashboard.accept_final_preview(self.owner.job.preview_records)
            self.phase.set("本批结束；本批白名单临时内容已清理，保留结果报告")
            self.dashboard.cleaned()

        self.owner.start("真实影像分析", execute, done)
        self.owner.root.after(1000, self.refresh)

    def show_report(self):
        report = Path(self.data["report"])
        if report.exists():
            self.owner.replace_text(self.results, report.read_text(encoding="utf-8"))

    def refresh(self):
        progress = Path(self.data["temporary"]) / "progress.json"
        if progress.exists():
            text = progress.read_text(encoding="utf-8")
            if text.endswith("\n"):
                state = json.loads(text)
                self.phase.set(f"病例 {state.get('current', 0)}/{len(self.data['cases'])} · {state['phase']} · 模型请求 {state['model_calls']} · {state.get('elapsed_sec', 0):.0f}秒")
                self.dashboard.update_progress(state, self.data["temporary"])
                summaries = [{"ordinal": row["ordinal"], "final_report": row.get("final_report", {})} for row in state.get("cases", [])]
                self.owner.replace_text(self.summary, json.dumps(summaries, ensure_ascii=False, indent=2))
        self.show_report()
        if self.owner.pending is not None:
            self.owner.root.after(1000, self.refresh)
        elif self.owner.job is not None and hasattr(self.owner.job, "cleanup_result"):
            self.dashboard.accept_final_preview(self.owner.job.preview_records)
            self.dashboard.cleaned()
