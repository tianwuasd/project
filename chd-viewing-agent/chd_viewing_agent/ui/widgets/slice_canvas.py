# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 内存切片、缩放平移与坐标标记
import base64
from io import BytesIO
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk


def image_views(value):
    if isinstance(value, dict):
        if "image_base64" in value:
            yield value
        for key, item in value.items():
            if key != "image_base64":
                yield from image_views(item)
    elif isinstance(value, list):
        for item in value:
            yield from image_views(item)


class SliceCanvas(ttk.Frame):
    def __init__(self, parent, request_slice=None, compact=False):
        super().__init__(parent)
        self.request_slice = request_slice
        self.views, self.current, self.layer, self.zoom = [], None, 2, 1.
        self.pan = [0, 0]
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        self.mode = tk.StringVar(value="并排对照")
        modes = ttk.Combobox(bar, state="readonly", textvariable=self.mode, values=("纯原图", "轮廓叠加", "并排对照"), width=12)
        if not compact:
            modes.pack(side="left")
        modes.bind("<<ComboboxSelected>>", self.change_mode)
        if not compact:
            ttk.Button(bar, text="＋", command=lambda: self.scale(1.25)).pack(side="left")
            ttk.Button(bar, text="－", command=lambda: self.scale(.8)).pack(side="left")
        ttk.Button(bar, text="◀ 上一图", command=lambda: self.previous(-1)).pack(side="left")
        ttk.Button(bar, text="下一图 ▶", command=lambda: self.previous(1)).pack(side="left")
        self.choice = ttk.Combobox(bar, state="readonly")
        self.choice.pack(side="left", fill="x", expand=True)
        self.choice.bind("<<ComboboxSelected>>", lambda event: self.select(self.choice.current()))
        self.canvas = tk.Canvas(self, background="#171b24", highlightthickness=0, height=280)
        self.canvas.pack(fill="both", expand=True)
        self.caption = tk.StringVar(value="等待实际工具图像")
        ttk.Label(self, textvariable=self.caption).pack(fill="x")
        self.canvas.bind("<Configure>", lambda event: self.draw())
        self.canvas.bind("<MouseWheel>", self.wheel)
        self.canvas.bind("<Control-MouseWheel>", lambda event: self.scale(1.2 if event.delta > 0 else 1 / 1.2))
        self.canvas.bind("<ButtonPress-1>", self.start_drag)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.drag_origin = None

    def set_views(self, views):
        self.views = list(views)
        self.choice.configure(values=[f"{i+1} · {row.get('plane', row.get('tool', '视图'))}" for i, row in enumerate(self.views)])
        if self.views:
            self.select(len(self.views) - 1)
        else:
            self.current = None
            self.canvas.delete("all")

    def select_hash(self, digest):
        for index, row in enumerate(self.views):
            if row.get("view_hash") == digest:
                self.select(index)
                return

    def previous(self, delta):
        if self.views:
            self.select(((self.current or 0) + delta) % len(self.views))

    def select(self, index):
        self.current = index
        self.choice.current(index)
        self.layer, self.zoom, self.pan = 2, 1., [0, 0]
        raw = base64.b64decode(self.views[index]["image_base64"], validate=True)
        with Image.open(BytesIO(raw)) as source:
            self.image = source.convert("RGB")
        self.draw()

    def change_mode(self, event=None):
        if self.current is not None:
            row = self.views[self.current]
            if row.get("tool") == "render_slice_view" and self.request_slice:
                self.request_slice(row["plane"], row["slice_index"], self.mode.get() != "纯原图")
        self.draw()

    def scale(self, factor):
        self.zoom = max(.2, min(8., self.zoom * factor))
        self.draw()
        return "break"

    def wheel(self, event):
        if self.current is None:
            return
        row = self.views[self.current]
        if row.get("axial_slices"):
            self.layer = max(0, min(len(row["axial_slices"]) - 1, self.layer + (1 if event.delta > 0 else -1)))
            self.draw()
        elif self.request_slice and "slice_index" in row:
            axis = {"sagittal": 0, "coronal": 1, "axial": 2}[row["plane"]]
            maximum = row.get("local_shape", row["source_shape"])[axis] - 1
            self.request_slice(row["plane"], min(maximum, max(0, row["slice_index"] + (1 if event.delta > 0 else -1))), self.mode.get() != "纯原图")
        return "break"

    def start_drag(self, event):
        self.drag_origin = (event.x - self.pan[0], event.y - self.pan[1])

    def drag(self, event):
        if self.drag_origin:
            self.pan = [event.x - self.drag_origin[0], event.y - self.drag_origin[1]]
            self.draw()

    def draw(self):
        if self.current is None:
            return
        row, image = self.views[self.current], self.image
        is_strip = row.get("layout") == "top_raw_bottom_contour"
        if is_strip:
            x = self.layer * 128
            raw, contour = image.crop((x, 20, x + 128, 148)), image.crop((x, 148, x + 128, 276))
            if self.mode.get() == "并排对照":
                image = Image.new("RGB", (256, 128))
                image.paste(raw, (0, 0)); image.paste(contour, (128, 0))
            else:
                image = raw if self.mode.get() == "纯原图" else contour
        elif row.get("axial_slices") and image.width == 800:
            x = self.layer * 160
            image = image.crop((x, 18, x + 160, 178))
        width, height = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        ratio = min(width / image.width, height / image.height) * self.zoom
        self.photo = ImageTk.PhotoImage(image.resize((max(1, round(image.width * ratio)), max(1, round(image.height * ratio))), Image.Resampling.BILINEAR))
        self.canvas.delete("all")
        cx, cy = width / 2 + self.pan[0], height / 2 + self.pan[1]
        self.canvas.create_image(cx, cy, image=self.photo)
        point = row.get("center_vox")
        if point and is_strip:
            bbox = row["roi_bbox_vox"]
            px = (bbox[0][1] - 1 - point[0]) / (bbox[0][1] - bbox[0][0]) * 128
            py = (point[1] - bbox[1][0]) / (bbox[1][1] - bbox[1][0]) * 128
            for offset in (0, 128) if self.mode.get() == "并排对照" else (0,):
                x, y = cx - image.width * ratio / 2 + (px + offset) * ratio, cy - image.height * ratio / 2 + py * ratio
                self.canvas.create_line(x-8, y, x+8, y, fill="#ffdf56")
                self.canvas.create_line(x, y-8, x, y+8, fill="#ffdf56")
        slices = row.get("axial_slices")
        self.caption.set(f"层号 {slices[self.layer] if slices else row.get('slice_index', '—')} · 缩放 {self.zoom:.1f} · {row.get('view_hash', '')[:12]} · 滚轮切层，拖动平移")
