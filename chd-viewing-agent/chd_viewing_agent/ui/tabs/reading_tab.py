# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 逐例队列与内存预览
import base64
from pathlib import Path
from tkinter import ttk
import psutil
from ..state import ReadingBatchState, calibration_text
from ..widgets.slice_canvas import SliceCanvas


class ReadingDashboard(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        self.snapshot = ReadingBatchState()
        self.facts = ttk.Label(self, wraplength=650); self.facts.pack(fill="x")
        self.queue = ttk.Treeview(self, columns=("phase", "calls", "views", "elapsed", "rss"), show="headings", height=5)
        for key, label in zip(self.queue["columns"], ("病例／阶段", "模型请求", "视图", "秒", "采样MiB")):
            self.queue.heading(key, text=label); self.queue.column(key, width=90)
        self.queue.pack(fill="x")
        self.preview = SliceCanvas(self); self.preview.pack(fill="both", expand=True)
        self.retained = {}
        self.queue.bind("<<TreeviewSelect>>", self.select_case)

    def reset(self, count):
        self.queue.delete(*self.queue.get_children())
        self.retained = {}
        self.preview.set_views([])
        for ordinal in range(1, count + 1):
            self.queue.insert("", "end", iid=str(ordinal), values=(f"{ordinal} · 排队", 0, 0, 0, 0))

    def update_progress(self, state, directory):
        changed = False
        self.snapshot = ReadingBatchState(state.get("phase", "排队"), state.get("current", 0), (), state.get("model_calls", 0), len(state.get("created_images", [])), state.get("elapsed_sec", 0), state.get("peak_rss_sampled", 0))
        memory = psutil.virtual_memory()
        self.facts.configure(text=calibration_text({"calibration": state.get("calibration_status", {})}) + f"\n模型 {self.snapshot.model_calls} · 视图 {self.snapshot.views} · 整机余量 {memory.available/memory.total:.0%}", foreground="#ad5720" if memory.available < memory.total*.25 else "#223344")
        current = state.get("current", 1)
        completed = {row["ordinal"] for row in state.get("cases", [])}
        for ordinal in range(1, len(self.queue.get_children()) + 1):
            phase = "已完成" if ordinal in completed else state.get("phase", "排队") if ordinal == current else "排队"
            active = state.get("active_case", {}) if ordinal == current else next((row for row in state.get("cases", []) if row["ordinal"] == ordinal), {})
            views = active.get("evidence", [])
            self.queue.item(str(ordinal), values=(f"{ordinal} · {phase}", state.get("requests_per_case", {}).get(str(ordinal), len(active.get("calls", []))), len(views), round(state.get("elapsed_sec", 0)) if ordinal == current else "—", round(state.get("peak_rss_sampled", 0)/1024**2)))
            for row in views:
                if "file" not in row:
                    continue
                path = Path(directory) / Path(row["file"]).name
                if path.is_file() and row["view_hash"] not in self.retained:
                    self.retained[row["view_hash"]] = {**row, "image_base64": base64.b64encode(path.read_bytes()).decode("ascii")}
                    changed = True
        if changed:
            self.preview.set_views(self.retained.values())

    def select_case(self, event=None):
        selection = self.queue.selection()
        if selection:
            prefix = f"case{int(selection[0]):02d}_"
            self.preview.set_views([row for row in self.retained.values() if Path(row.get("file", "")).name.startswith(prefix)])

    def accept_final_preview(self, records):
        known = {Path(row.get("file", "")).name: row for row in self.retained.values()}
        for name, encoded in records.items():
            if name not in known:
                self.retained[name] = {"file": name, "image_base64": encoded, "tool": "批次内存预览"}
        self.preview.set_views(self.retained.values())

    def cleaned(self):
        self.preview.caption.set("临时文件已清理，仅保留内存预览")
