# 2026-11-30 | GPT-6 / 先心agent项目助手1 | Schema驱动工具参数表单
import json
import tkinter as tk
from tkinter import ttk


class ToolForm(ttk.Frame):
    def __init__(self, parent, variable):
        super().__init__(parent)
        self.variable, self.schemas, self.names, self.shape = variable, {}, [], None
        self.fields = {}
        self.raw = tk.BooleanVar(value=False)
        ttk.Checkbutton(self, text="原始JSON编辑", variable=self.raw).pack(anchor="w")
        self.raw_entry = ttk.Entry(self, textvariable=variable)
        self.raw_entry.pack(fill="x")
        self.form = ttk.Frame(self); self.form.pack(fill="x")

    def configure_case(self, schemas, names, shape):
        self.schemas = {row["function"]["name"]: row["function"]["parameters"] for row in schemas}
        self.names, self.shape = list(names), shape

    def select(self, name):
        for widget in self.form.winfo_children():
            widget.destroy()
        self.fields = {}
        schema = self.schemas.get(name, {"properties": {}})
        for index, (key, spec) in enumerate(schema.get("properties", {}).items()):
            value = spec.get("default", "")
            variable = tk.StringVar(value=json.dumps(value) if isinstance(value, (list, dict, bool)) else "" if value is None else str(value))
            self.fields[key] = (variable, spec, key in schema.get("required", []))
            ttk.Label(self.form, text=key).grid(row=index // 3, column=(index % 3) * 2, sticky="w")
            enum = spec.get("enum")
            if key == "plane":
                enum = ("axial", "coronal", "sagittal")
            if key in {"struct_a", "struct_b", "structure"}:
                enum = self.names
            if enum:
                widget = ttk.Combobox(self.form, state="readonly", textvariable=variable, values=enum, width=14)
                variable.set(value if value in enum else enum[min(1, len(enum)-1)] if key == "struct_b" else enum[0])
            elif spec.get("type") == "boolean":
                widget = ttk.Combobox(self.form, state="readonly", textvariable=variable, values=("true", "false"), width=7)
            elif key == "slice_index" and self.shape:
                widget = ttk.Spinbox(self.form, from_=0, to=max(self.shape)-1, textvariable=variable, width=9)
            else:
                widget = ttk.Entry(self.form, textvariable=variable, width=18)
            widget.grid(row=index // 3, column=(index % 3) * 2 + 1, sticky="ew", padx=4, pady=2)
            if key == "slice_index" and self.shape and "plane" in self.fields:
                plane = self.fields["plane"][0]
                def adjust(*args, widget=widget, plane=plane):
                    axis = {"sagittal": 0, "coronal": 1, "axial": 2}[plane.get()]
                    widget.configure(to=self.shape[axis] - 1)
                plane.trace_add("write", adjust)
                adjust()

    def arguments(self, name):
        if self.raw.get():
            result = json.loads(self.variable.get())
            if not isinstance(result, dict):
                raise ValueError("工具参数需要JSON对象")
            return result
        if name not in self.schemas:
            if name == "get_volume_overview":
                return {}
            raise ValueError("请先运行全心概览，读取当前病例工具Schema")
        result = {}
        for key, (variable, spec, required) in self.fields.items():
            value = variable.get().strip()
            if not value and not required:
                continue
            kind = spec.get("type")
            if kind is None:
                kind = next((item.get("type") for item in spec.get("anyOf", []) if item.get("type") != "null"), None)
            result[key] = int(value) if kind == "integer" else float(value) if kind == "number" else json.loads(value) if kind in {"array", "object", "boolean"} else value
        if self.shape and name == "render_slice_view":
            axis = {"sagittal": 0, "coronal": 1, "axial": 2}[result["plane"]]
            if not 0 <= result["slice_index"] < self.shape[axis]:
                raise ValueError("层号超出所选平面范围")
        if "struct_a" in result and result.get("struct_b") == result["struct_a"]:
            raise ValueError("请选择两个不同结构")
        self.variable.set(json.dumps(result, ensure_ascii=False))
        return result
