# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 单屏五工具阅片工作台
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import tempfile
import time
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk
from zoneinfo import ZoneInfo

from ..assistant import ProcessJob
from ..case_host import CaseHost
from ..contracts import BackendConfig, Budget, read_config
from ..datasets import load_cases
from ..workbench import WorkbenchProfile, SlicerConnection, read_profile, write_profile
from ..workspace_cleanup import model_cleanup_plan, cleanup_model_files, observation_image_limit
from .state import SessionState, source_point
from .widgets.evidence_tree import EvidenceTree
from .widgets.slice_canvas import SliceCanvas, image_views

PRESETS = {
    "全面先心筛查（18类）": "先浏览CT原图，从原图辨认解剖并自主选择视图核查连接及血管，覆盖18类先心病，提交带真实原图证据和确定性的最终诊断。禁止人工GT及其派生线索；启用分割时可用本次模型预测辅助定位。",
    "重点核查肺静脉回流（APVC）": "先浏览全心，重点核查PV-LA及PV-RA/SVC/IVC的实际连接和局部原图，区分正常回流与部分/完全异常连接。",
    "重点核查间隔与大血管": "先浏览全心，重点核查房室间隔、心室动脉起源与主动脉弓，排除薄间隔和根部紧贴假阳性，提交证据与确定性。",
}
BACKENDS = ("deterministic", "codex", "openai_compat", "anthropic", "gemini")


class Workbench(ttk.Frame):
    def __init__(self, root, profile=None, reading_config=None, expert_tools=False):
        if reading_config is not None:
            raise ValueError("单屏工作台使用含CT与掩膜的病例配置；原始CT批次仍可显式运行reading_demo入口")
        super().__init__(root, padding=12)
        self.root, self.profile, self.expert_tools = root, profile or WorkbenchProfile(), expert_tools
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.pending, self.job, self.host = None, None, None
        self.completion = None
        self.cases, self.state, self.last_report, self.selection = [], SessionState(), None, None
        self.cleaning, self.closing, self.volume_id = None, False, ""
        self.pack(fill="both", expand=True)
        root.title("先心Agent · 阅片分析")
        root.geometry("1240x860"); root.minsize(930, 650)
        root.report_callback_exception = self.callback_error
        root.protocol("WM_DELETE_WINDOW", self.close)
        row = ttk.Frame(self); row.pack(fill="x", pady=4)
        ttk.Label(row, text="配置方案").pack(side="left")
        self.profile_name = tk.StringVar(value=self.profile.name)
        self.profile_choice = ttk.Combobox(row, textvariable=self.profile_name, values=(self.profile.name,), state="readonly", width=22)
        self.profile_choice.pack(side="left", padx=6)
        ttk.Button(row, text="选择配置", command=self.open_profile).pack(side="left")
        ttk.Label(row, text="病例").pack(side="left", padx=(12, 0))
        self.case_choice = ttk.Combobox(row, state="readonly", width=28); self.case_choice.pack(side="left", padx=6)
        self.backend = tk.StringVar(value=self.profile.backend.backend_type if self.profile.agent_config else "codex")
        ttk.Combobox(row, textvariable=self.backend, values=BACKENDS, state="readonly", width=17).pack(side="left")
        ttk.Button(row, text="设置", command=self.settings).pack(side="right")
        row = ttk.Frame(self); row.pack(fill="x", pady=2)
        self.auto_segmentation = tk.BooleanVar(value=True)
        ttk.Checkbutton(row, text="自动双模型分割与迭代精修（VoxTell + MedSAM3）", variable=self.auto_segmentation).pack(side="left")
        ttk.Button(row, text="导入分割配置", command=self.import_segmentation).pack(side="left", padx=8)
        row = ttk.Frame(self); row.pack(fill="x", pady=8)
        left = ttk.Frame(row); left.pack(side="left", fill="both", expand=True)
        self.preset = tk.StringVar(value=next(iter(PRESETS)))
        preset = ttk.Combobox(left, textvariable=self.preset, values=tuple(PRESETS), state="readonly")
        preset.pack(fill="x"); preset.bind("<<ComboboxSelected>>", self.apply_preset)
        self.prompt = scrolledtext.ScrolledText(left, height=4, wrap="word", font=("Microsoft YaHei UI", 11))
        self.prompt.pack(fill="x", pady=4); self.apply_preset()
        buttons = ttk.Frame(row); buttons.pack(side="right", padx=(12, 0))
        self.start_button = ttk.Button(buttons, text="开始分析", command=self.start_analysis, width=14)
        self.start_button.pack(fill="x", pady=5)
        ttk.Button(buttons, text="停止", command=self.cancel, width=14).pack(fill="x", pady=5)
        self.status = tk.StringVar(value="请选择病例配置；切片在内存显示，模型临时PNG按白名单清理")
        ttk.Label(self, textvariable=self.status, wraplength=1150).pack(fill="x", pady=6)
        panes = ttk.Panedwindow(self, orient="horizontal"); panes.pack(fill="both", expand=True)
        left, right = ttk.Frame(panes), ttk.Frame(panes)
        panes.add(left, weight=1); panes.add(right, weight=1)
        ttk.Label(left, text="最终诊断与证据", font=("Microsoft YaHei UI", 13, "bold")).pack(anchor="w")
        self.summary = scrolledtext.ScrolledText(left, height=9, wrap="word", state="disabled", font=("Microsoft YaHei UI", 10))
        self.summary.pack(fill="x", pady=5)
        self.evidence_tree = EvidenceTree(left, self.select_evidence); self.evidence_tree.pack(fill="both", expand=True)
        ttk.Button(left, text="查看原始JSON", command=self.show_json).pack(anchor="w", pady=4)
        ttk.Label(right, text="关键观察切片", font=("Microsoft YaHei UI", 13, "bold")).pack(anchor="w")
        self.canvas = SliceCanvas(right, compact=True); self.canvas.pack(fill="both", expand=True)
        bar = ttk.Frame(self); bar.pack(fill="x", pady=(8, 0))
        ttk.Button(bar, text="导出报告 / 双结果", command=self.export_case).pack(side="left")
        ttk.Button(bar, text="在Slicer中打开当前位置", command=self.slicer_jump).pack(side="right")
        if self.profile.agent_config:
            self.read_cases()

    @staticmethod
    def replace_text(widget, value):
        widget.configure(state="normal"); widget.delete("1.0", "end"); widget.insert("1.0", value); widget.configure(state="disabled")

    def apply_preset(self, event=None):
        self.prompt.delete("1.0", "end"); self.prompt.insert("1.0", PRESETS[self.preset.get()])

    def ensure_idle(self):
        if self.pending is not None:
            raise RuntimeError("当前分析尚未结束，请等待或停止")

    def open_profile(self):
        self.ensure_idle()
        source = filedialog.askopenfilename(filetypes=[("配置方案", "*.json *.yaml *.yml *.toml")])
        if source:
            self.profile = read_profile(source)
            self.profile_name.set(self.profile.name); self.profile_choice.configure(values=(self.profile.name,))
            self.backend.set(self.profile.backend.backend_type)
            self.read_cases()

    def read_cases(self):
        if self.profile.agent_config is None:
            raise ValueError("请在设置中选择病例配置")
        config = read_config(self.profile.agent_config)
        if self.profile.segmentation_config_file is None and config.segmentation_config_file is not None:
            self.profile = self.profile.model_copy(update={"segmentation_config_file": config.segmentation_config_file})
        self.cases = load_cases(config.cases, config.groups)
        self.case_choice.configure(values=[f"{case.dataset} · {case.case_key}" for case in self.cases])
        if self.cases:
            self.case_choice.current(0)
        self.status.set(f"已读取{len(self.cases)}例索引；开始分析后读取影像")

    def selected_case(self):
        index = self.case_choice.current()
        if not 0 <= index < len(self.cases):
            raise ValueError("请先选择病例")
        case = self.cases[index]
        config = read_config(self.profile.agent_config)
        if case not in load_cases(config.cases, config.groups):
            raise ValueError("病例配置已变化，请重新选择")
        return case

    def import_segmentation(self):
        self.ensure_idle()
        source = filedialog.askopenfilename(filetypes=[("分割配置", "*.json *.yaml *.yml *.toml")])
        if source:
            from ..segmentation_config import read_segmentation_config, preflight
            value = preflight(read_segmentation_config(source))
            if not value.enabled:
                raise ValueError("自动分割需要配置enabled=true")
            self.profile = self.profile.model_copy(update={"segmentation_config_file": Path(source).resolve(strict=True)})
            self.auto_segmentation.set(True)
            self.status.set("已导入双模型分割配置；启动时核对本批文件、资源及传输范围")

    def settings(self):
        self.ensure_idle()
        window = tk.Toplevel(self.root); window.title("高级设置"); window.transient(self.root)
        values = {"agent_config": str(self.profile.agent_config or ""), "worker_python": self.profile.worker_python,
            "base_url": self.profile.backend.base_url, "model": self.profile.codex_model if self.backend.get() == "codex" else self.profile.backend.model,
            "api_key_env": self.profile.backend.api_key_env, "codex_workspace": str(self.profile.backend.codex_workspace or ""),
            "codex_executable": self.profile.codex_executable, "slicer_url": self.profile.slicer_url,
            **{key: str(getattr(self.profile.budget, key)) for key in ("max_rounds", "max_tool_calls", "max_model_calls", "max_seconds", "ram_gb", "available_fraction")}}
        fields = {}
        labels = ("病例配置", "病例解释器", "API地址", "模型（Codex可留空）", "密钥环境变量", "Codex私有临时父目录", "Codex程序", "Slicer地址", "最大轮次", "工具预算", "模型预算", "时间上限（秒）", "RAM上限（GiB）", "整机可用比例（最大0.95）")
        for index, ((key, value), label) in enumerate(zip(values.items(), labels)):
            ttk.Label(window, text=label).grid(row=index, column=0, sticky="w", padx=8, pady=3)
            fields[key] = tk.StringVar(value=value)
            ttk.Entry(window, textvariable=fields[key], width=60).grid(row=index, column=1, padx=8, pady=3)
        external = tk.BooleanVar(value=self.profile.backend.allow_external_data)
        ttk.Checkbutton(window, text="允许本批去身份图像与工具信息发送至所选后端（需已有许可）", variable=external).grid(row=len(fields), columnspan=2, sticky="w", padx=8)
        def apply():
            budget = Budget.model_validate({**self.profile.budget.model_dump(), **{key: fields[key].get() for key in ("max_rounds", "max_tool_calls", "max_model_calls", "max_seconds", "ram_gb", "available_fraction")}})
            backend = BackendConfig.model_validate({**self.profile.backend.model_dump(), "backend_type": self.backend.get(), "base_url": fields["base_url"].get(),
                "model": fields["model"].get(), "api_key_env": fields["api_key_env"].get(), "allow_external_data": external.get(),
                "codex_workspace": Path(fields["codex_workspace"].get()).resolve(strict=True) if fields["codex_workspace"].get() else None})
            self.profile = WorkbenchProfile.model_validate({**self.profile.model_dump(), "agent_config": fields["agent_config"].get() or None,
                "worker_python": fields["worker_python"].get(), "slicer_url": fields["slicer_url"].get(), "codex_executable": fields["codex_executable"].get(),
                "codex_model": fields["model"].get() if self.backend.get() == "codex" else self.profile.codex_model, "backend": backend, "budget": budget})
            self.read_cases(); window.destroy()
        bar = ttk.Frame(window); bar.grid(row=len(fields)+1, columnspan=2, sticky="e", pady=8)
        ttk.Button(bar, text="导入分割配置", command=self.import_segmentation).pack(side="left", padx=4)
        ttk.Button(bar, text="选择病例配置", command=lambda: self.choose_field(fields["agent_config"])).pack(side="left", padx=4)
        ttk.Button(bar, text="应用", command=apply).pack(side="left", padx=4)
        ttk.Button(bar, text="保存方案", command=lambda: self.save_settings(apply)).pack(side="left", padx=4)

    def choose_field(self, variable):
        value = filedialog.askopenfilename(filetypes=[("病例配置", "*.json *.yaml *.yml *.toml")])
        if value:
            variable.set(value)

    def save_settings(self, apply):
        apply()
        destination = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON", "*.json"), ("YAML", "*.yaml"), ("TOML", "*.toml")])
        if destination:
            write_profile(self.profile, destination)

    def command(self, case, workspace=None):
        budget, backend = self.profile.budget, self.profile.backend
        root = Path(__file__).resolve().parents[2]
        args = [self.profile.worker_python, "-X", "utf8", "-B", str(root / "run.py"), "--config", str(self.profile.agent_config),
            "--dataset", case.dataset, "--case-id", case.case_key, "--backend-type", self.backend.get(), "--prompt", self.prompt.get("1.0", "end").strip()]
        for key in ("max_rounds", "max_tool_calls", "max_model_calls", "max_seconds", "ram_gb", "available_fraction"):
            args += ["--" + key.replace("_", "-"), str(getattr(budget, key))]
        args += ["--model", self.profile.codex_model if self.backend.get() == "codex" else backend.model, "--base-url", backend.base_url,
            "--api-key-env", backend.api_key_env, "--codex-executable", self.profile.codex_executable]
        if backend.allow_external_data:
            args.append("--allow-external-data")
        if workspace:
            args += ["--codex-workspace", str(workspace)]
        if self.expert_tools:
            args.append("--expert-tools")
        if self.auto_segmentation.get():
            if self.profile.segmentation_config_file is None:
                raise ValueError("请先导入包含模型与私有输出目录的分割配置")
            args += ["--seg-config", str(self.profile.segmentation_config_file)]
        return args + ["host"]

    def start_analysis(self):
        self.ensure_idle()
        case = self.selected_case()
        if self.backend.get() == "deterministic" and not self.auto_segmentation.get():
            raise ValueError("CT独立诊断请选择真实视觉后端；标签几何规则不参与此流程")
        if not self.prompt.get("1.0", "end").strip():
            raise ValueError("请填写分析任务")
        budget = self.profile.budget
        segmentation_plan = None
        self.segmentation_cleanup_plan = None
        if self.auto_segmentation.get():
            if self.profile.segmentation_config_file is None:
                raise ValueError("自动双模型分割已勾选，请先导入分割配置；纯CT看片可取消勾选")
            from ..segmentation_config import read_segmentation_config, preflight
            segmentation_plan = preflight(read_segmentation_config(self.profile.segmentation_config_file))
            if not segmentation_plan.enabled:
                raise ValueError("自动分割已勾选，但分割配置enabled=false")
            from ..segmentation_cleanup import segmentation_cleanup_plan
            self.segmentation_cleanup_plan = segmentation_cleanup_plan(segmentation_plan)
        if self.backend.get() != "deterministic" and not self.profile.backend.allow_external_data:
            raise PermissionError("请先核实本批影像传输许可，并在设置中明确允许")
        description = f"一例，最多{budget.max_tool_calls}次观察、{budget.max_model_calls}次模型请求（含最终提交）、{budget.max_seconds:g}秒。内存按{budget.ram_gb:g}GiB及整机{1-budget.available_fraction:.0%}保留量采样保护；不读取疾病真值、不训练。"
        if segmentation_plan is not None:
            description += f"\n串行VoxTell最多{segmentation_plan.voxtell.max_calls}次、MedSAM3初分最多{segmentation_plan.medsam3.max_initial_calls}次及最多{segmentation_plan.iterative_refinement.max_iters}次缺陷层重算。临时5份：方向修正CT、网格恢复预测、双模型数组、候选层数组（约(4+2×类别数+1)字节/源体素，另加候选层和模型内存），目录{segmentation_plan.temp_root}；确认进程退出后按确切名单清理。私有结果目录{segmentation_plan.output_dir}保留{6 if segmentation_plan.fusion.save_individual_masks else 4}份结果。预测分割及派生图可发送至所选视觉后端。"
        if self.backend.get() == "codex":
            description += f"\nOpenAI将接收去身份PNG和工具信息；每次模型请求最多{observation_image_limit(budget.max_tool_calls, self.expert_tools)}张临时PNG及1份Schema，合计上限150MiB，目录为{self.profile.backend.codex_workspace}/chd-gui-随机名称/call-NNNN。正常/停止/退出后按预登记白名单清理。Codex自身辅助文件数量由CLI控制，保护认证和既有文件。"
        if not messagebox.askyesno("本批分析范围", description):
            return
        workspace, plan = None, None
        if self.backend.get() == "codex":
            parent = self.profile.backend.codex_workspace
            if parent is None or parent.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
                raise ValueError("请设置公开工程目录之外的私有临时父目录")
            workspace = Path(tempfile.mkdtemp(prefix="chd-gui-", dir=parent))
            plan = model_cleanup_plan(workspace, budget.max_model_calls, budget.max_tool_calls, self.expert_tools)
        command = self.command(case, workspace)
        self.state, self.selection, self.last_report = SessionState(), None, None
        self.completion = None
        self.canvas.set_views([])
        self.job = ProcessJob()
        def run():
            try:
                self.host = CaseHost(command, Path(__file__).resolve().parents[2], budget.max_seconds+15)
                return self.host.execute("run_agent", {}, self.job)
            finally:
                try:
                    if self.host is not None:
                        self.host.close()
                finally:
                    if self.host is None or self.host.closed:
                        self.cleaning = cleanup_model_files(plan) if plan is not None else {"files_deleted": 0, "bytes_deleted": 0, "directory_absent": True}
                        if self.segmentation_cleanup_plan is not None:
                            from ..segmentation_cleanup import cleanup_segmentation_files
                            self.cleaning["segmentation"] = cleanup_segmentation_files(self.segmentation_cleanup_plan)
        self.pending = self.executor.submit(run)
        self.analysis_started = time.monotonic()
        self.start_button.configure(state="disabled")
        self.status.set("正在读取病例并生成全心概览")
        self.root.after(100, self.poll)

    def poll(self):
        if self.pending is None:
            return
        event = self.host.latest_progress if self.host is not None else None
        if event:
            b = self.profile.budget
            stages = {"segmentation_1_of_4": "1/4 VoxTell粗分割与扩框", "segmentation_2_of_4": "2/4 MedSAM3精细分割与融合", "segmentation_3_of_4": "3/4 本地缺陷层迭代精修", "segmentation_4_of_4": "4/4 Agent看片与双结果"}
            elapsed = time.monotonic()-self.analysis_started if hasattr(self, "analysis_started") else event.get("elapsed_sec", 0)
            self.status.set(stages.get(event.get("phase"), "4/4 Agent看片 · " if self.auto_segmentation.get() else "") + f" 第 {event.get('rounds', 0)}/{b.max_rounds} 轮 · 工具 {event.get('tool_calls', 0)}/{b.max_tool_calls} · 模型 {event.get('model_calls', 0)}/{b.max_model_calls} · {event.get('tool', event.get('detail', '分析'))} · {elapsed:.0f}s")
            if event.get("observation") and event is not getattr(self, "shown_event", None):
                self.show_observation(event["observation"]); self.shown_event = event
        if not self.pending.done():
            self.root.after(100, self.poll); return
        future, self.pending = self.pending, None
        self.start_button.configure(state="normal")
        error = future.exception()
        if error:
            self.status.set("分析已停止：" + str(error)[:180] + "；本批清理：" + str(self.cleaning))
            if not self.closing:
                messagebox.showerror("分析停止", str(error))
        else:
            if self.completion is not None:
                self.completion(future.result()); self.completion = None
            else:
                self.show_case_result(future.result())
                self.status.set(f"分析完成 · 工具 {self.last_report['tool_calls_used']}次 · 耗时 {self.last_report['elapsed_sec']:.1f}s · 临时文件清理 {self.cleaning['files_deleted']}份")
        if self.closing:
            self.close()

    def show_observation(self, value):
        snapshot = self.state.update(value)
        for image in image_views(value):
            self.state.images[image["view_hash"]] = image
        self.evidence_tree.set_state(snapshot)
        self.canvas.set_views(self.state.images.values())

    def show_case_result(self, report):
        self.last_report = report
        self.show_observation(report)
        final = report.get("final_report") or {}
        lines = []
        for row in final.get("diagnoses", []):
            lines.append(f"{row.get('chinese_name', row['code'])} · {row['certainty_level']} · {row['certainty_score']}\n{row['rationale']}\n")
        lines.append("不可评价：" + "；".join((row if isinstance(row, str) else row["code"] + "：" + row["reason"]) for row in final.get("unevaluable_diseases", [])))
        lines.append("确定性为未经校准的研究评分；待核查项见证据和原始JSON。")
        self.replace_text(self.summary, "\n".join(lines))

    def select_evidence(self, entry):
        if "code" in entry:
            identifiers = list(entry.get("evidence_ids", ())) + [row["evidence_id"] for row in entry.get("supporting_evidence", ())]
            if identifiers and identifiers[0] in self.state.entries:
                entry = self.state.entries[identifiers[0]]
        self.selection = entry
        result = entry.get("result", entry)
        images = result.get("images", result.get("views", ()))
        if images:
            self.canvas.select_hash(images[0]["view_hash"])

    def show_json(self):
        if self.last_report is None:
            raise ValueError("尚无最终报告")
        window = tk.Toplevel(self.root); window.title("原始JSON")
        text = scrolledtext.ScrolledText(window, width=100, height=35)
        text.pack(fill="both", expand=True)
        self.replace_text(text, json.dumps(self.public_text_report(), ensure_ascii=False, indent=2))

    def public_text_report(self):
        return {key: value for key, value in self.last_report.items() if key != "display_views"}

    def export_case(self):
        if self.last_report is None:
            raise ValueError("尚无最终报告")
        if self.last_report.get("deliverables"):
            import shutil
            folder = filedialog.askdirectory(title="选择空目录导出分割及诊断四份结果")
            if folder:
                target = Path(folder).resolve(strict=True)
                if any(target.iterdir()) or target.is_relative_to(Path(__file__).resolve().parents[2]):
                    raise ValueError("导出目标必须为公开源码外的空私有目录")
                source = Path(self.last_report["deliverables"]["directory"]).resolve(strict=True)
                for name in ("fused_mask.nii.gz", "segmentation_summary.json", "diagnosis_report.json", "diagnosis_report.md"):
                    if (source/name).is_symlink():
                        raise ValueError("结果文件归属发生变化")
                    shutil.copy2(source/name, target/name)
            return
        date = datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
        path = filedialog.asksaveasfilename(initialfile=date+"_模型未提供_先心Agent_诊断报告.json", defaultextension=".json", filetypes=[("私有JSON", "*.json")])
        if path:
            destination = Path(path).resolve()
            if destination.is_relative_to(Path(__file__).resolve().parents[2]):
                raise ValueError("逐例报告必须保存到公开代码目录之外")
            value = {"record": {"date": date, "model": self.last_report.get("model") or "模型未提供", "identity": "先心Agent", "topic": "研究性诊断报告"}, "result": self.public_text_report(), "cleanup": self.cleaning}
            destination.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")

    def slicer_jump(self):
        self.ensure_idle()
        if self.selection is None:
            raise ValueError("请先选择带位置的证据")
        point = source_point(self.selection)
        if point is None:
            raise ValueError("当前证据没有源图体素位置")
        case = self.selected_case()
        if case.geometry not in {"verified_nifti_ras", "imagechd_lps"}:
            raise ValueError("本例仅有体素/本地毫米坐标，Slicer患者空间定位需要核实affine")
        prediction = Path(self.last_report["deliverables"]["directory"])/"fused_mask.nii.gz" if self.last_report and self.last_report.get("deliverables") else None
        description = "将所选CT与本次模型预测分割载入Slicer并定位，保留现有场景。" if prediction else "仅将所选CT载入Slicer并定位，关闭标签层，保留现有场景。"
        if not messagebox.askyesno("本机Slicer", description + "请确认本次载入许可与内存范围。"):
            return
        root = Path(__file__).resolve().parents[2]
        command = [self.profile.worker_python, "-B", str(root/"run.py"), "--config", str(self.profile.agent_config), "--dataset", case.dataset, "--case-id", case.case_key, "header"]
        self.job = ProcessJob()
        def open_position():
            header = json.loads(self.job.run(command, "", root, 30))
            if self.job.cancelled.is_set():
                raise InterruptedError("已取消Slicer载入")
            connection = SlicerConnection(self.profile.slicer_url)
            loaded = connection.load_case(case, header["slicer_additional_bytes_estimate"], self.profile.budget)
            if prediction is not None:
                connection.load_prediction(prediction, loaded["volume_id"])
            if self.job.cancelled.is_set():
                raise InterruptedError("已停止后续Slicer定位，保留已载入场景")
            return connection.jump_voxel(loaded["volume_id"], point, header["source_affine_ras"], header["source_shape"])
        self.pending = self.executor.submit(open_position)
        self.completion = lambda value: self.status.set("已在Slicer打开证据位置")
        self.host = None
        self.start_button.configure(state="disabled")
        self.root.after(100, self.poll)

    def cancel(self):
        if self.job is not None:
            self.job.cancel(); self.status.set("正在停止本批进程并清理白名单临时文件")

    def callback_error(self, exc_type, value, traceback):
        self.status.set(str(value)); messagebox.showerror("操作停止", str(value))

    def close(self):
        if self.pending is not None:
            self.closing = True; self.cancel(); return
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.state.images.clear()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="先心Agent单屏阅片工作台")
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--expert-tools", action="store_true")
    args = parser.parse_args()
    root = tk.Tk()
    Workbench(root, read_profile(args.profile) if args.profile else None, expert_tools=args.expert_tools)
    root.mainloop()
