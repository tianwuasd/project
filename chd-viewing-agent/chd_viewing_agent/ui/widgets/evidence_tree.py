# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 诊断证据树与独立人工复核
import tkinter as tk
from tkinter import ttk


class EvidenceTree(ttk.Frame):
    def __init__(self, parent, selected, reviewed=None):
        super().__init__(parent)
        self.selected, self.reviewed, self.items = selected, reviewed, {}
        self.tree = ttk.Treeview(self, columns=("detail",), selectmode="browse")
        self.tree.heading("#0", text="诊断 / 证据 / 不可评价")
        self.tree.heading("detail", text="测量与确定性")
        self.tree.column("#0", width=180); self.tree.column("detail", width=200)
        self.tree.pack(fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", self.choose)
        if reviewed is None:
            return
        bar = ttk.Frame(self); bar.pack(fill="x")
        self.conclusion = tk.StringVar(value="确认正确")
        ttk.Combobox(bar, state="readonly", textvariable=self.conclusion, values=("确认正确", "假阳性（紧贴伪影）", "漏检补充", "影像不可评价"), width=20).pack(side="left")
        ttk.Button(bar, text="记录复核", command=self.review).pack(side="left")
        self.notes = tk.StringVar()
        ttk.Entry(self, textvariable=self.notes).pack(fill="x")

    def set_state(self, state):
        self.tree.delete(*self.tree.get_children())
        self.items = {}
        evidence = {row["evidence_id"]: row for row in state.evidence}
        for row in state.diagnoses:
            item = self.tree.insert("", "end", text=row.get("chinese_name", row["code"]), values=(f"{row.get('certainty_level')} {row.get('certainty_score')} · {state.diagnosis_source} · 未校准",), open=True)
            self.items[item] = row
            identifiers = list(row.get("evidence_ids", ())) + [v["evidence_id"] for v in row.get("supporting_evidence", ())]
            for identifier in dict.fromkeys(identifiers):
                if identifier in evidence:
                    self.add_evidence(item, evidence[identifier])
        group = self.tree.insert("", "end", text="工具时间顺序", open=True)
        for row in state.evidence:
            self.add_evidence(group, row)
        group = self.tree.insert("", "end", text="不可评价", open=False)
        for row in state.unevaluable:
            value = {"code": row} if isinstance(row, str) else row
            self.tree.insert(group, "end", text=value["code"], values=(value.get("reason", "缺少所需结构"),))

    def add_evidence(self, parent, row):
        r = row["result"]
        detail = f"{r.get('contact_area_mm2', '')} {r.get('center_vox', '')} {r.get('continuity_hint', '')}"
        item = self.tree.insert(parent, "end", text=row["evidence_id"] + " · " + row["tool"], values=(detail,))
        self.items[item] = row

    def choose(self, event=None):
        selection = self.tree.selection()
        if selection and selection[0] in self.items:
            self.selected(self.items[selection[0]])

    def review(self):
        selection = self.tree.selection()
        if not selection or selection[0] not in self.items:
            raise ValueError("请先选择诊断或证据")
        self.reviewed(self.items[selection[0]], self.conclusion.get(), self.notes.get())
