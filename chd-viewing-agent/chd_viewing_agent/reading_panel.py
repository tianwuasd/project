# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 影像问题、逐例进度与诊断结果页面
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk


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
        self.results = scrolledtext.ScrolledText(self, wrap="word", font=("Microsoft YaHei UI", 10), state="disabled")
        self.results.pack(fill="both", expand=True)
        if config_path:
            self.load()

    def choose(self):
        self.owner.ensure_idle()
        path = filedialog.askopenfilename(filetypes=[("本批输入", "*.json")])
        if path:
            self.config_path.set(path)
            self.load()

    def load(self):
        self.data = json.loads(Path(self.config_path.get()).read_text(encoding="utf-8"))
        self.question.delete("1.0", "end")
        self.question.insert("1.0", self.data["question"])
        self.phase.set(f"已选择{len(self.data['cases'])}例；坐标、HU未核实，仅按可见原图给研究性意见")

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
        Path(self.config_path.get()).write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        root = Path(__file__).resolve().parent.parent
        command = [self.owner.profile.worker_python, "-B", "-m", "chd_viewing_agent.reading_demo", "--config", self.config_path.get()]
        temporary = Path(self.data["temporary"])
        if temporary.is_symlink():
            raise ValueError("本批目录不能是符号链接")
        temporary = temporary.resolve(strict=True)
        config_path = Path(self.config_path.get()).resolve(strict=True)
        count = len(self.data["cases"])
        if config_path.parent != temporary or not 1 <= count <= 6:
            raise ValueError("本批路径或病例数量无效")
        if {p.name for p in temporary.iterdir()} != {config_path.name}:
            raise ValueError("本批启动前目录中已有其他内容")
        owned = [config_path, temporary / "progress.json"]
        owned += [temporary / f"case{case:02d}_overview_axis{axis}.png" for case in range(1, count + 1) for axis in range(3)]
        owned += [temporary / f"case{case:02d}_detail{number}.png" for case in range(1, count + 1) for number in range(1, 4)]

        def execute(job):
            try:
                return job.run(command, "", root, self.data.get("max_seconds", 1800) + 30)
            finally:
                if job.process is not None and job.process.poll() is None:
                    raise RuntimeError("本批进程尚未退出，未执行清理")
                interrupted = sys.exception() is not None
                existing = [path for path in owned if path.exists()]
                if any(path.is_symlink() or path.resolve().parent != temporary or not path.is_file() for path in existing):
                    raise ValueError("本批清理目标归属发生变化")
                deleted_bytes = sum(path.stat().st_size for path in existing)
                for path in existing:
                    path.unlink()
                if temporary.exists() and not any(temporary.iterdir()):
                    temporary.rmdir()
                self.parent_cleanup = {"date": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
                    "model": "GPT-6", "identity": "先心agent项目助手1", "topic": "父进程退出后核对固定白名单清理",
                    "interrupted": interrupted, "files_deleted": len(existing), "bytes_deleted": deleted_bytes,
                    "directory_absent": not temporary.exists(), "error": str(sys.exception()) if interrupted else None}
                note = "\n\n父进程清理核验：" + json.dumps(self.parent_cleanup, ensure_ascii=False) + "\n"
                if report.exists() and report.stat().st_size + len(note.encode("utf-8")) > 300 * 1024:
                    raise ValueError("清理已完成，报告剩余容量不足以追加核验记录")
                with report.open("a", encoding="utf-8") as stream:
                    stream.write(note)

        def done(result):
            self.show_report()
            self.phase.set("本批结束；本批白名单临时内容已清理，保留结果报告")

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
        self.show_report()
        if self.owner.pending is not None:
            self.owner.root.after(1000, self.refresh)
