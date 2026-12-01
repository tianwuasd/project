# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 证据、切片与Slicer联动
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
from tkinter import filedialog
from tkinter import ttk
from zoneinfo import ZoneInfo
import psutil

from ..state import ReviewAnnotation, SessionState, calibration_text, source_point
from ..widgets.evidence_tree import EvidenceTree
from ..widgets.slice_canvas import SliceCanvas, image_views


class CaseViewer(ttk.Frame):
    def __init__(self, parent, owner):
        super().__init__(parent)
        self.owner, self.state, self.selection = owner, SessionState(), None
        self.facts = ttk.Label(self, wraplength=1000); self.facts.pack(fill="x")
        panes = ttk.Panedwindow(self, orient="horizontal"); panes.pack(fill="both", expand=True)
        left, right = ttk.Frame(panes), ttk.Frame(panes)
        panes.add(left, weight=1); panes.add(right, weight=2)
        self.tree = EvidenceTree(left, self.select, self.review); self.tree.pack(fill="both", expand=True)
        bar = ttk.Frame(left); bar.pack(fill="x")
        ttk.Button(bar, text="在Slicer中定位", command=self.jump).pack(side="left")
        ttk.Button(bar, text="导出复核记录", command=self.export_reviews).pack(side="left")
        self.canvas = SliceCanvas(right, self.request_slice); self.canvas.pack(fill="both", expand=True)

    def update_result(self, result, case_key=""):
        state = self.state.update(result, case_key)
        for view in image_views(result):
            self.state.images[view["view_hash"]] = view
        self.tree.set_state(state)
        self.canvas.set_views(self.state.images.values())
        memory = psutil.virtual_memory()
        warn = memory.available < memory.total * (1-self.owner.profile.budget.available_fraction)
        budget = result.get("budget", {})
        progress = f"轮次 {result.get('stopping', {}).get('rounds', '—')}/{budget.get('max_rounds', 12)} · 工具 {state.tool_calls}/{budget.get('max_tool_calls', 32)} · 模型 {state.model_calls}/{budget.get('max_model_calls', 16)}"
        self.facts.configure(text=calibration_text(result) + "\n" + progress + f" · 本界面RSS {psutil.Process().memory_info().rss/1024**2:.0f}MiB · 整机余量 {memory.available/memory.total:.0%}" , foreground="#b24020" if warn else "#223344")

    def select(self, entry):
        if "code" in entry:
            identifiers = list(entry.get("evidence_ids", ())) + [row["evidence_id"] for row in entry.get("supporting_evidence", ())]
            if identifiers and identifiers[0] in self.state.entries:
                self.select(self.state.entries[identifiers[0]])
                return
        self.selection = entry
        result = entry.get("result", entry)
        digest = result.get("view_hash")
        if not digest and result.get("views"):
            digest = result["views"][0]["view_hash"]
        if not digest:
            for row in self.state.entries.values():
                value = row["result"]
                if tuple(value.get("pair", ())) == tuple(result.get("pair", ())) and value.get("view_hash"):
                    digest = value["view_hash"]
        if digest and any(view.get("view_hash") == digest for view in self.canvas.views):
            self.canvas.select_hash(digest)
        elif result.get("tool") == "render_slice_view":
            self.request_slice(result["plane"], result["slice_index"], result.get("overlay", True))
        elif result.get("tool") == "render_local_zoom_strip":
            self.owner.ensure_idle()
            self.owner.tool_name.set("render_local_zoom_strip")
            self.owner.tool_form.raw.set(True)
            self.owner.tool_arguments.set(json.dumps({"center_vox": result["center_vox"], "struct_a": result["pair"][0], "struct_b": result["pair"][1]}))
            self.owner.run_tool()

    def jump(self):
        if self.selection is None:
            raise ValueError("请先选择带坐标的证据")
        point = source_point(self.selection)
        if point is None:
            raise ValueError("该项没有可定位的源图体素坐标")
        self.owner.ijk.set(",".join(str(value) for value in point))
        self.owner.slicer_jump()

    def request_slice(self, plane, index, overlay):
        self.owner.ensure_idle()
        self.owner.tool_name.set("render_slice_view")
        self.owner.tool_form.raw.set(True)
        self.owner.tool_arguments.set(json.dumps({"plane": plane, "slice_index": index, "overlay": overlay}))
        self.owner.run_tool()

    def review(self, entry, conclusion, notes):
        result = entry.get("result", entry)
        self.state.review(ReviewAnnotation(self.state.snapshot.case_key, entry.get("evidence_id", entry.get("code", "")), result.get("view_hash"), source_point(entry), conclusion, notes))
        self.owner.status.set("人工复核已保存在内存；导出后写入独立私有记录")

    def export_reviews(self):
        if not self.state.annotations:
            raise ValueError("尚无人工复核记录")
        value = {"review_annotations": [asdict(row) for row in self.state.annotations], "training_memory_updated": False}
        date = datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
        selected = filedialog.asksaveasfilename(title="导出独立私有复核JSON", initialfile=date + "_模型未提供_人工复核_阅片记录.json", defaultextension=".json", filetypes=[("私有复核JSON", "*.json")])
        if selected:
            path = Path(selected).resolve()
            if path.is_relative_to(Path(__file__).resolve().parents[3]):
                raise ValueError("复核记录必须保存在公开代码目录之外")
            value["record"] = {"date": date, "model": "模型未提供（人工复核）", "identity": "界面使用者", "topic": "独立复核记录"}
            path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
