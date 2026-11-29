# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 本机问答、结果与病例工具界面
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk
from zoneinfo import ZoneInfo

from PIL import Image, ImageTk

from .assistant import ProcessJob, answer, codex_login_status
from .case_host import CaseHost
from .contracts import BackendConfig, read_config
from .datasets import load_cases
from .workbench import WorkbenchProfile, SlicerConnection, read_profile, write_profile


def text_widget(parent, **kwargs):
    return scrolledtext.ScrolledText(parent, wrap="word", font=("Microsoft YaHei UI", 10), **kwargs)


def strip_images(value):
    if isinstance(value, dict):
        return {k: strip_images(v) for k, v in value.items() if k != "image_base64"}
    if isinstance(value, list):
        return [strip_images(v) for v in value]
    return value


def image_strings(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "image_base64":
                yield item
            else:
                yield from image_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from image_strings(item)


class Workbench(ttk.Frame):
    def __init__(self, root, profile=None, reading_config=None):
        super().__init__(root, padding=12)
        self.root = root
        self.profile = profile or WorkbenchProfile()
        self.messages, self.results, self.cases = [], [], []
        self.pending, self.job = None, None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.photo = None
        self.volume_id = ""
        self.host, self.host_key = None, None
        self.closing = False
        self.pack(fill="both", expand=True)
        root.title("先心Agent · 问答与影像研究工作台")
        root.geometry("1180x820")
        root.minsize(900, 640)
        root.report_callback_exception = self.callback_error
        root.protocol("WM_DELETE_WINDOW", self.close)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TButton", padding=6)
        style.configure("Title.TLabel", font=("Microsoft YaHei UI", 17, "bold"))
        header = ttk.Frame(self)
        header.pack(fill="x", pady=(0, 10))
        ttk.Label(header, text="先心Agent", style="Title.TLabel").pack(side="left")
        self.profile_label = ttk.Label(header)
        self.profile_label.pack(side="left", padx=18)
        ttk.Button(header, text="导入配置", command=self.open_profile).pack(side="right")
        ttk.Button(header, text="保存配置", command=self.save_profile).pack(side="right", padx=6)
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True)
        self.chat_tab, self.result_tab, self.case_tab, self.config_tab = [ttk.Frame(self.notebook, padding=10) for _ in range(4)]
        for tab, name in zip((self.chat_tab, self.result_tab, self.case_tab, self.config_tab), ("问答", "生成结果", "病例与Slicer", "配置方案")):
            self.notebook.add(tab, text=name)
        self.build_chat()
        self.build_results()
        self.build_cases()
        self.build_config()
        from .reading_panel import ReadingPanel

        self.reading_panel = ReadingPanel(self.notebook, self, reading_config)
        if reading_config:
            self.notebook.select(self.reading_panel)
            root.title("先心Agent · 六例真实影像问答")
        footer = ttk.Frame(self)
        footer.pack(fill="x", pady=(8, 0))
        self.status = tk.StringVar(value="就绪 · 会话只保存在内存，点击导出后写入文件")
        ttk.Label(footer, textvariable=self.status).pack(side="left")
        ttk.Button(footer, text="取消当前任务", command=self.cancel).pack(side="right")
        self.refresh_profile()
        self.root.after(1000, self.expire_host)

    def build_chat(self):
        bar = ttk.Frame(self.chat_tab)
        bar.pack(fill="x")
        ttk.Button(bar, text="检查Codex登录", command=self.check_login).pack(side="left")
        ttk.Button(bar, text="新建会话", command=self.new_chat).pack(side="left", padx=8)
        ttk.Button(bar, text="导出会话", command=self.export_chat).pack(side="right")
        ttk.Label(self.chat_tab, text="默认使用本机Codex登录。应用不自动附加病例、图片或工具结果；Codex仍可按本机权限读取文件和调用工具，请确认输入与工作目录的数据授权。", wraplength=1000).pack(anchor="w", pady=8)
        self.transcript = text_widget(self.chat_tab, state="disabled", height=19)
        self.transcript.pack(fill="both", expand=True)
        self.question = text_widget(self.chat_tab, height=4)
        self.question.pack(fill="x", pady=8)
        ttk.Button(self.chat_tab, text="发送问题", command=self.send_question).pack(anchor="e")

    def build_results(self):
        ttk.Label(self.result_tab, text="填写生成要求；可加入本页中已经显示的文字会话。生成内容需按来源与可评价范围复核。").pack(anchor="w")
        self.task = text_widget(self.result_tab, height=5)
        self.task.pack(fill="x", pady=8)
        self.include_chat = tk.BooleanVar(value=True)
        bar = ttk.Frame(self.result_tab)
        bar.pack(fill="x")
        ttk.Checkbutton(bar, text="加入当前问答文字", variable=self.include_chat).pack(side="left")
        ttk.Button(bar, text="生成结果", command=self.generate).pack(side="left", padx=10)
        ttk.Button(bar, text="导出结果", command=self.export_result).pack(side="right")
        self.result_text = text_widget(self.result_tab, state="disabled", height=22)
        self.result_text.pack(fill="both", expand=True, pady=8)

    def build_cases(self):
        form = ttk.Frame(self.case_tab)
        form.pack(fill="x")
        self.agent_config = tk.StringVar()
        self.worker_python = tk.StringVar()
        for row, (label, variable, chooser) in enumerate((
            ("病例工具配置", self.agent_config, self.choose_agent_config),
            ("病例工具Python", self.worker_python, self.choose_worker),
        )):
            ttk.Label(form, text=label).grid(row=row, column=0, sticky="w", pady=4)
            ttk.Entry(form, textvariable=variable, state="readonly").grid(row=row, column=1, sticky="ew", padx=8)
            ttk.Button(form, text="选择", command=chooser).grid(row=row, column=2)
        form.columnconfigure(1, weight=1)
        bar = ttk.Frame(self.case_tab)
        bar.pack(fill="x", pady=8)
        ttk.Button(bar, text="读取病例清单", command=self.read_cases).pack(side="left")
        self.case_choice = ttk.Combobox(bar, state="readonly", width=36)
        self.case_choice.pack(side="left", padx=8)
        ttk.Button(bar, text="本机工具检查", command=self.worker_check).pack(side="left")
        ttk.Button(bar, text="释放病例缓存", command=self.release_host).pack(side="left", padx=6)
        ttk.Button(bar, text="运行所选病例Agent", command=self.run_agent).pack(side="right")
        ttk.Button(bar, text="导出病例结果", command=self.export_case).pack(side="right", padx=6)
        tools = ttk.LabelFrame(self.case_tab, text="病例工具 · 图片仅在内存显示", padding=8)
        tools.pack(fill="x")
        self.tool_name = tk.StringVar(value="get_volume_overview")
        ttk.Combobox(tools, textvariable=self.tool_name, state="readonly", values=("get_volume_overview", "render_slice_view", "inspect_interface_contact", "render_local_zoom_strip"), width=29).pack(side="left")
        self.tool_arguments = tk.StringVar(value="{}")
        ttk.Entry(tools, textvariable=self.tool_arguments).pack(side="left", fill="x", expand=True, padx=8)
        ttk.Button(tools, text="执行一次工具", command=self.run_tool).pack(side="right")
        slicer = ttk.LabelFrame(self.case_tab, text="3D Slicer · 保留当前场景", padding=8)
        slicer.pack(fill="x", pady=8)
        ttk.Button(slicer, text="检查连接与场景", command=self.slicer_status).pack(side="left")
        ttk.Button(slicer, text="载入所选CT与标签", command=self.slicer_load).pack(side="left", padx=8)
        ttk.Label(slicer, text="源图体素I,J,K").pack(side="left")
        self.ijk = tk.StringVar(value="0,0,0")
        ttk.Entry(slicer, textvariable=self.ijk, width=16).pack(side="left", padx=6)
        ttk.Button(slicer, text="定位", command=self.slicer_jump).pack(side="left")
        ttk.Label(self.case_tab, text="GT掩膜辅助结果须单列。未核实坐标的病例使用体素工具；患者空间载入需可信NIfTI RAS。真值评价与训练记忆保持独立。", wraplength=1000).pack(anchor="w")
        panes = ttk.Panedwindow(self.case_tab, orient="horizontal")
        panes.pack(fill="both", expand=True, pady=8)
        left, right = ttk.Frame(panes), ttk.Frame(panes)
        panes.add(left, weight=1)
        panes.add(right, weight=1)
        self.case_output = text_widget(left, height=15, state="disabled")
        self.case_output.pack(fill="both", expand=True)
        self.image_label = ttk.Label(right, text="工具返回原图后在此显示", anchor="center")
        self.image_label.pack(fill="both", expand=True)
        self.image_list = ttk.Combobox(right, state="readonly")
        self.image_list.pack(fill="x")
        self.image_list.bind("<<ComboboxSelected>>", self.show_image)
        self.images = []

    def build_config(self):
        bar = ttk.Frame(self.config_tab)
        bar.pack(fill="x")
        self.preset = tk.StringVar(value="codex")
        ttk.Combobox(bar, textvariable=self.preset, state="readonly", values=("codex", "openai_compat", "anthropic", "gemini", "cli_agent"), width=22).pack(side="left")
        ttk.Button(bar, text="建立配置方案", command=self.apply_preset).pack(side="left", padx=8)
        ttk.Button(bar, text="应用当前页设置", command=self.apply_settings).pack(side="right")
        ttk.Label(self.config_tab, text="可编辑全部配置字段。Codex模型留空沿用本机默认；API密钥仅填写环境变量名称。宿主CLI使用JSON参数数组。", wraplength=1000).pack(anchor="w", pady=8)
        self.settings_tabs = ttk.Notebook(self.config_tab)
        self.settings_tabs.pack(fill="both", expand=True)
        self.form_tab, self.json_tab = ttk.Frame(self.settings_tabs, padding=8), ttk.Frame(self.settings_tabs, padding=8)
        self.settings_tabs.add(self.form_tab, text="常用设置")
        self.settings_tabs.add(self.json_tab, text="全部字段（JSON）")
        self.fields = {}
        labels = [("name", "方案名称"), ("model", "回答模型（Codex可留空）"), ("base_url", "模型服务地址"),
                  ("api_key_env", "密钥的环境变量名称"), ("codex_executable", "Codex程序"), ("workspace", "Codex工作目录"),
                  ("slicer_url", "本机Slicer地址"), ("max_seconds", "每项任务时间上限（秒）"),
                  ("ram_gb", "任务内存上限（GiB，最多100）"), ("timeout_sec", "单次网络等待上限（秒）")]
        for row, (key, label) in enumerate(labels):
            ttk.Label(self.form_tab, text=label).grid(row=row, column=0, sticky="w", pady=3)
            self.fields[key] = tk.StringVar()
            ttk.Entry(self.form_tab, textvariable=self.fields[key]).grid(row=row, column=1, sticky="ew", padx=12)
        self.form_tab.columnconfigure(1, weight=1)
        self.external_data = tk.BooleanVar()
        ttk.Checkbutton(self.form_tab, text="允许向所选API或宿主程序发送输入内容（请先核实数据授权）", variable=self.external_data).grid(row=10, column=0, columnspan=2, sticky="w", pady=8)
        ttk.Label(self.form_tab, text="回答要求").grid(row=11, column=0, sticky="nw")
        self.system_text = text_widget(self.form_tab, height=4)
        self.system_text.grid(row=11, column=1, sticky="nsew", padx=12)
        self.form_tab.rowconfigure(11, weight=1)
        self.editor = text_widget(self.json_tab, height=28)
        self.editor.pack(fill="both", expand=True)
        ttk.Label(self.config_tab, text="导入与保存均支持JSON / YAML / TOML。配置中的本机路径和会话结果保留在私有目录。", wraplength=1000).pack(anchor="w", pady=8)

    def refresh_profile(self):
        self.profile_label.configure(text=f"{self.profile.name}  |  {self.profile.assistant}")
        self.agent_config.set(str(self.profile.agent_config or ""))
        self.worker_python.set(self.profile.worker_python)
        self.editor.delete("1.0", "end")
        self.editor.insert("1.0", json.dumps(self.profile.model_dump(mode="json", exclude_none=True), ensure_ascii=False, indent=2))
        values = {"name": self.profile.name, "model": self.profile.codex_model if self.profile.assistant == "codex" else self.profile.backend.model,
                  "base_url": self.profile.backend.base_url, "api_key_env": self.profile.backend.api_key_env,
                  "codex_executable": self.profile.codex_executable, "workspace": self.profile.workspace,
                  "slicer_url": self.profile.slicer_url, "max_seconds": self.profile.budget.max_seconds,
                  "ram_gb": self.profile.budget.ram_gb, "timeout_sec": self.profile.backend.timeout_sec}
        for key, value in values.items():
            self.fields[key].set(str(value))
        self.external_data.set(self.profile.backend.allow_external_data)
        self.system_text.delete("1.0", "end")
        self.system_text.insert("1.0", self.profile.system_prompt)

    def apply_settings(self):
        self.ensure_idle()
        if self.settings_tabs.index(self.settings_tabs.select()) == 1:
            self.apply_editor()
            return
        values = self.profile.model_dump(mode="json", exclude_none=True)
        fields = {key: value.get().strip() for key, value in self.fields.items()}
        for key in ("name", "codex_executable", "workspace", "slicer_url"):
            values[key] = fields[key]
        values["codex_model"] = fields["model"] if self.profile.assistant == "codex" else self.profile.codex_model
        for key in ("base_url", "api_key_env", "timeout_sec"):
            values["backend"][key] = fields[key]
        if self.profile.assistant != "codex":
            values["backend"]["model"] = fields["model"]
        values["backend"]["allow_external_data"] = self.external_data.get()
        values["budget"].update({"max_seconds": fields["max_seconds"], "ram_gb": fields["ram_gb"]})
        values["system_prompt"] = self.system_text.get("1.0", "end").strip()
        profile = WorkbenchProfile.model_validate(values)
        if not profile.workspace.is_dir():
            raise NotADirectoryError("工作目录不存在")
        self.release_host()
        self.profile = profile
        self.refresh_profile()
        self.status.set("设置已应用")

    def apply_editor(self):
        self.ensure_idle()
        self.release_host()
        self.profile = WorkbenchProfile.model_validate_json(self.editor.get("1.0", "end"))
        if not self.profile.workspace.is_dir():
            raise NotADirectoryError("工作目录不存在")
        self.refresh_profile()
        self.status.set("配置已应用")

    def apply_preset(self):
        self.ensure_idle()
        self.release_host()
        kind = self.preset.get()
        bases = {"codex": "http://127.0.0.1:11434/v1", "openai_compat": "http://127.0.0.1:11434/v1",
                 "anthropic": "https://api.anthropic.com", "gemini": "https://generativelanguage.googleapis.com/v1beta", "cli_agent": "http://127.0.0.1"}
        self.profile = self.profile.model_copy(update={"assistant": kind, "name": kind + " · 自定义", "backend": BackendConfig(
            backend_type="deterministic" if kind == "codex" else kind, base_url=bases[kind])})
        self.refresh_profile()

    def open_profile(self):
        self.ensure_idle()
        path = filedialog.askopenfilename(title="导入配置方案或现有病例配置", filetypes=[("配置", "*.json *.yaml *.yml *.toml")])
        if path:
            self.release_host()
            self.profile = read_profile(path)
            self.cases = []
            self.case_choice.set("")
            self.case_choice.configure(values=())
            self.refresh_profile()
            self.status.set("配置已导入")

    def save_profile(self):
        self.apply_settings()
        path = filedialog.asksaveasfilename(title="保存私有配置方案", defaultextension=".json", filetypes=[("JSON", "*.json"), ("YAML", "*.yaml"), ("TOML", "*.toml")])
        if path:
            write_profile(self.profile, path)
            self.status.set("配置已保存至所选文件")

    def ensure_idle(self):
        if self.pending is not None:
            raise RuntimeError("当前任务执行中，请等待完成或取消")

    def start(self, title, action, done):
        self.ensure_idle()
        self.job = ProcessJob()
        self.pending = self.executor.submit(action, self.job)
        self.done = done
        self.status.set(title + " · 执行中")
        self.root.after(100, self.poll)

    def poll(self):
        if not self.pending.done():
            self.root.after(100, self.poll)
            return
        future, self.pending = self.pending, None
        error = future.exception()
        if error is not None:
            self.release_host()
            self.status.set("任务已停止：" + str(error)[:180])
            if not self.closing:
                messagebox.showerror("执行失败", str(error))
            return
        self.done(future.result())
        self.status.set("任务完成")

    def cancel(self):
        if self.pending is not None:
            self.job.cancel()
            self.status.set("已请求取消；正在执行的网络请求受超时与重试预算约束")

    def callback_error(self, exc_type, value, traceback):
        self.status.set("操作已停止：" + str(value)[:180])
        messagebox.showerror("操作失败", str(value))

    def close(self):
        self.closing = True
        if self.pending is not None:
            self.job.cancel()
            self.root.after(100, self.close_when_idle)
            return
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.release_host()
        self.root.destroy()

    def close_when_idle(self):
        if self.pending is not None:
            self.root.after(100, self.close_when_idle)
            return
        self.close()

    def replace_text(self, widget, text):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.configure(state="disabled")

    def check_login(self):
        self.start("检查Codex登录", lambda job: codex_login_status(self.profile, job), lambda text: messagebox.showinfo("Codex登录", text))

    def new_chat(self):
        self.ensure_idle()
        if self.messages and not messagebox.askyesno("新建会话", "当前问答尚未自动保存。确认清空内存中的会话？"):
            return
        self.messages = []
        self.results = []
        self.replace_text(self.transcript, "")

    def submit_text(self, messages, done):
        profile = self.profile
        self.start("调用 " + profile.assistant, lambda job: answer(profile, messages, job), done)

    def send_question(self):
        self.ensure_idle()
        question = self.question.get("1.0", "end").strip()
        if not question:
            raise ValueError("请填写问题")
        messages = self.messages + [{"role": "user", "content": question}]

        def done(result):
            self.messages = messages + [{"role": "assistant", "content": result["text"]}]
            self.results.append(result)
            self.question.delete("1.0", "end")
            self.replace_text(self.transcript, "\n\n".join(("你：" if m["role"] == "user" else "Agent：") + m["content"] for m in self.messages))
            self.transcript.see("end")

        self.submit_text(messages, done)

    def generate(self):
        self.ensure_idle()
        task = self.task.get("1.0", "end").strip()
        if not task:
            raise ValueError("请填写生成要求")
        messages = list(self.messages) if self.include_chat.get() else []
        messages.append({"role": "user", "content": task})

        def done(result):
            self.generated = result
            self.replace_text(self.result_text, result["text"])

        self.submit_text(messages, done)

    def export(self, payload, text):
        date = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d")
        path = filedialog.asksaveasfilename(title="导出私有结果", initialfile=date + "_模型未提供_先心Agent_结果.md", defaultextension=".md", filetypes=[("Markdown", "*.md"), ("JSON", "*.json"), ("纯文本", "*.txt")])
        if not path:
            return
        record = {"date": date, "model": payload.get("model", "模型未提供"), "identity": "先心Agent", "topic": "用户导出的问答或生成结果"}
        destination = Path(path)
        if destination.suffix.lower() == ".json":
            output = json.dumps({"record": record, "result": payload}, ensure_ascii=False, indent=2, allow_nan=False)
        else:
            output = "\n".join(f"{key}：{value}" for key, value in record.items()) + "\n\n" + text
        destination.write_text(output, encoding="utf-8")
        self.status.set("结果已导出至所选文件")

    def export_chat(self):
        if not self.messages:
            raise ValueError("当前没有问答记录")
        self.export({"messages": self.messages, "calls": self.results, "model": self.results[-1]["model"]}, self.transcript.get("1.0", "end"))

    def export_result(self):
        if not hasattr(self, "generated"):
            raise ValueError("请先生成结果")
        self.export(self.generated, self.generated["text"])

    def choose_agent_config(self):
        self.ensure_idle()
        path = filedialog.askopenfilename(filetypes=[("病例配置", "*.json *.yaml *.yml *.toml")])
        if path:
            self.release_host()
            self.agent_config.set(path)
            self.profile = self.profile.model_copy(update={"agent_config": Path(path)})
            self.cases = []
            self.case_choice.set("")
            self.refresh_profile()

    def choose_worker(self):
        self.ensure_idle()
        path = filedialog.askopenfilename(title="选择具备病例工具依赖的Python")
        if path:
            self.release_host()
            self.profile = self.profile.model_copy(update={"worker_python": path})
            self.refresh_profile()

    def read_cases(self):
        self.ensure_idle()
        self.release_host()
        config = read_config(self.agent_config.get())
        self.cases = load_cases(config.cases, config.groups)
        self.case_choice.configure(values=[f"{c.dataset} / {c.case_key} / {c.split}" for c in self.cases])
        self.case_choice.current(0) if self.cases else self.case_choice.set("")
        self.status.set(f"已读取{len(self.cases)}条病例路径及来源信息；未读取CT或诊断真值")

    def selected_case(self):
        index = self.case_choice.current()
        if index < 0:
            raise ValueError("请读取病例清单并选择一例")
        config = read_config(self.agent_config.get())
        current = load_cases(config.cases, config.groups)
        case = self.cases[index]
        matches = [c for c in current if c.dataset == case.dataset and c.case_key == case.case_key]
        if len(matches) != 1 or matches[0] != case:
            raise ValueError("病例清单发生变化，请重新读取")
        return case

    def worker(self, args, title, timeout=None):
        root = Path(__file__).resolve().parent.parent
        command = [self.worker_python.get(), "-B", str(root / "run.py")] + args
        self.start(title, lambda job: json.loads(job.run(command, "", root, (timeout or self.profile.budget.max_seconds) + 10)), self.show_case_result)

    def worker_check(self):
        self.worker(["check"], "检查本机病例工具依赖")

    def case_args(self):
        case = self.selected_case()
        return ["--config", self.agent_config.get(), "--dataset", case.dataset, "--case-id", case.case_key]

    def run_tool(self):
        self.ensure_idle()
        arguments = json.loads(self.tool_arguments.get())
        if not isinstance(arguments, dict):
            raise ValueError("工具参数需要JSON对象")
        args = self.case_args()
        config = read_config(self.agent_config.get())
        root = Path(__file__).resolve().parent.parent
        key = (tuple(args), self.worker_python.get(), Path(self.agent_config.get()).stat().st_mtime_ns)
        if self.host_key != key:
            self.release_host()
            self.host = CaseHost([self.worker_python.get(), "-B", str(root / "run.py")] + args + ["host"], root, config.budget.max_seconds)
            self.host_key = key
        tool = self.tool_name.get()
        self.start("执行本机工具 · 同病例复用缓存", lambda job: self.host.execute(tool, arguments, job), self.show_case_result)

    def release_host(self):
        self.ensure_idle()
        if self.host is not None:
            self.host.close()
            self.host, self.host_key = None, None

    def expire_host(self):
        import time

        if self.host is not None and self.pending is None and time.monotonic() >= self.host.deadline:
            self.release_host()
            self.status.set("病例缓存时间预算届满，已释放内存")
        self.root.after(1000, self.expire_host)

    def run_agent(self):
        self.ensure_idle()
        self.release_host()
        args = self.case_args()
        config = read_config(self.agent_config.get())
        description = f"仅运行所选一例，后端{config.backend.backend_type}，最多{config.budget.max_model_calls}次模型请求、{config.budget.max_tool_calls}次工具请求、{config.budget.max_seconds:g}秒。结果只保存在内存。"
        if config.backend.backend_type != "deterministic":
            description += "该后端可能接收原始观察图像与脱敏证据，请确认病例数据已获相应授权。"
        if messagebox.askyesno("运行范围确认", description):
            self.worker(args + ["run"], "运行所选病例Agent", config.budget.max_seconds)

    def show_case_result(self, result):
        self.last_case_result = strip_images(result)
        self.replace_text(self.case_output, json.dumps(strip_images(result), ensure_ascii=False, indent=2))
        self.images = list(image_strings(result))
        self.image_list.configure(values=[f"原图 {i + 1}" for i in range(len(self.images))])
        self.image_label.configure(image="", text="本次工具未返回原图")
        self.photo = None
        if self.images:
            self.image_list.current(0)
            self.show_image()

    def export_case(self):
        if not hasattr(self, "last_case_result"):
            raise ValueError("当前没有病例工具结果")
        self.export(self.last_case_result, json.dumps(self.last_case_result, ensure_ascii=False, indent=2))

    def show_image(self, event=None):
        image = Image.open(BytesIO(base64.b64decode(self.images[self.image_list.current()], validate=True)))
        image.thumbnail((600, 480))
        self.photo = ImageTk.PhotoImage(image)
        self.image_label.configure(image=self.photo, text="")

    def slicer_status(self):
        self.start("检查Slicer连接", lambda job: SlicerConnection(self.profile.slicer_url).status(), self.show_case_result)

    def slicer_load(self):
        self.ensure_idle()
        case = self.selected_case()
        if messagebox.askyesno("载入本机Slicer", "将所选CT和标签载入当前Slicer内存，并保留已有场景。请确认本机有足够可用内存。"):
            config = read_config(self.agent_config.get())
            args = self.case_args()
            root = Path(__file__).resolve().parent.parent
            command = [self.worker_python.get(), "-B", str(root / "run.py")] + args + ["header"]

            def load(job):
                header = json.loads(job.run(command, "", root, 30))
                loaded = SlicerConnection(self.profile.slicer_url).load_case(case, header["slicer_additional_bytes_estimate"], config.budget)
                return {**loaded, "source_shape": header["source_shape"], "source_affine_ras": header["source_affine_ras"]}

            def done(result):
                self.volume_id = result["volume_id"]
                self.loaded_case = case
                self.loaded_header = result
                self.show_case_result(result)
            self.start("核实输入头并载入Slicer", load, done)

    def slicer_jump(self):
        if not self.volume_id:
            raise ValueError("请先在本界面载入具有可信坐标的病例")
        if self.selected_case() != self.loaded_case:
            raise ValueError("当前所选病例与Slicer已载入病例不同，请载入当前病例")
        ijk = [float(x) for x in self.ijk.get().split(",")]
        self.start("定位Slicer切片", lambda job: SlicerConnection(self.profile.slicer_url).jump_voxel(self.volume_id, ijk, self.loaded_header["source_affine_ras"], self.loaded_header["source_shape"]), self.show_case_result)


def main():
    parser = argparse.ArgumentParser(description="先心Agent桌面界面")
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--reading-config", type=Path)
    parser.add_argument("--start-reading", action="store_true")
    args = parser.parse_args()
    root = tk.Tk()
    workbench = Workbench(root, read_profile(args.profile) if args.profile else None, args.reading_config)
    if args.start_reading:
        if args.reading_config is None:
            raise ValueError("自动开始需要显式的本批私有输入")
        root.after(1000, workbench.reading_panel.start)
    root.mainloop()


if __name__ == "__main__":
    main()
