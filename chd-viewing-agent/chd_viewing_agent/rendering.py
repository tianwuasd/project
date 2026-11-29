# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 原图、轮廓与独立掩膜视图
import base64
import hashlib
import io

import numpy as np
import nibabel as nib
from PIL import Image, ImageDraw
from scipy import ndimage

from .geometry import nib_inverse
from .volume import CaseVolume
from .metadata import direction_labels

COLORS = ((0, 0, 0), (235, 64, 52), (52, 152, 235), (245, 166, 35), (46, 204, 113),
          (255, 80, 180), (0, 210, 211), (180, 180, 90), (155, 89, 182), (142, 68, 173), (255, 230, 0))
PLANES = {"axial": 2, "coronal": 1, "sagittal": 0}
WINDOWS = {"vessel": (800, 200), "soft": (400, 40), "lung": (1500, -600)}


def point_inside(vol, point):
    if len(point) != 3 or not np.isfinite(point).all() or any(p < 0 or p > vol.ct.shape[i] - 1 for i, p in enumerate(point)):
        raise ValueError("坐标必须为扫描范围内的三个有限体素坐标")


def encode(image, meta, vol):
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    raw = stream.getvalue()
    return {**meta, **vol.metadata(), "image_size": list(image.size), "png_bytes_len": len(raw),
            "image_base64": base64.b64encode(raw).decode("ascii"), "view_hash": hashlib.sha256(raw).hexdigest(),
            "state": "supported", "scope": "rendered_native_voxel_view",
                "raw_image": True, "diagnosis_state": "unknown",
                "structure_palette": {name: list(COLORS[label_id]) for name, label_id in vol.names.items()},
            "hu_window_interpretation": vol.intensity["intensity_mode"],
            "plane_convention": "原生体素轴；axial/coronal/sagittal为兼容名称，患者方向以affine为准"}


def panels(ct, mask, width, level, max_side, spacing=None, crosshair=None):
    if width <= 0 or max_side < 64 or max_side > 1024:
        raise ValueError("窗宽必须为正数，单图边长范围64至1024")
    gray = np.uint8(np.clip((ct - (level - width / 2)) / width, 0, 1) * 255)
    raw = np.repeat(gray[:, :, None], 3, axis=2)
    colored = np.asarray(COLORS, dtype=np.uint8)[mask]
    overlay = raw.copy()
    for label_id in np.unique(mask):
        if label_id:
            region = mask == label_id
            edge = region & ~ndimage.binary_erosion(region)
            overlay[edge] = COLORS[label_id]
    images = [Image.fromarray(arr) for arr in (raw, overlay, colored)]
    if spacing is not None:
        physical = np.asarray([ct.shape[1] * spacing[1], ct.shape[0] * spacing[0]])
        target = tuple(max(1, int(value)) for value in physical * max_side / physical.max())
        images = [image.resize(target, Image.Resampling.NEAREST if i == 2 else Image.Resampling.BILINEAR) for i, image in enumerate(images)]
    for image in images:
        image.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (sum(i.width for i in images), images[0].height + 36))
    draw = ImageDraw.Draw(canvas)
    x = 0
    for label, image in zip(("raw", "contours", "mask"), images):
        canvas.paste(image, (x, 18))
        draw.text((x + 2, 1), label, fill="white")
        if crosshair is not None:
            px, py = x + int(crosshair[1] * image.width / ct.shape[1]), 18 + int(crosshair[0] * image.height / ct.shape[0])
            draw.line((px - 5, py, px + 5, py), fill="yellow")
            draw.line((px, py - 5, px, py + 5), fill="yellow")
        x += image.width
    return canvas


def display_window(vol, window_width, window_level):
    if (window_width is None) != (window_level is None):
        raise ValueError("自定义窗口需要同时指定窗宽与窗位")
    if window_width is None:
        low, high = vol.intensity["window"]
        return high - low, (low + high) / 2
    return window_width, window_level


def render_slice_view(vol: CaseVolume, plane: str, slice_index: int, window_width: float | None = None, window_level: float | None = None, overlay: bool = True, max_side: int = 384):
    window_width, window_level = display_window(vol, window_width, window_level)
    axis = PLANES[plane]
    if slice_index < 0 or slice_index >= vol.ct.shape[axis]:
        raise ValueError("层号超出扫描范围")
    ct, label = [np.rot90(np.take(arr, slice_index, axis=axis)) for arr in (vol.ct, vol.label)]
    axes = [i for i in range(3) if i != axis][::-1]
    spacing = None if vol.spacing is None else vol.spacing[axes]
    canvas = panels(ct, label, window_width, window_level, max_side, spacing)
    axes_native = [i for i in range(3) if i != axis]
    labels = direction_labels(nib.aff2axcodes(vol.matrix) if vol.case.geometry == "verified_nifti_ras" else None, axes_native[0], axes_native[1], True)
    draw = ImageDraw.Draw(canvas)
    draw.text((2, canvas.height // 2), labels["left"], fill="white")
    draw.text((canvas.width // 3 - 12, canvas.height // 2), labels["right"], fill="white")
    draw.text((canvas.width // 6, 18), labels["top"], fill="white")
    if not overlay:
        tile_width = canvas.width // 3
        canvas = canvas.crop((0, 0, tile_width, canvas.height))
    ImageDraw.Draw(canvas).text((2, canvas.height - 16), f"{plane} index={slice_index} W/L={window_width:g}/{window_level:g}", fill="white")
    return encode(canvas, {"tool": "render_slice_view", "plane": plane, "voxel_axis": axis,
                          "slice_index": slice_index, "window_width": window_width, "window_level": window_level,
                          "has_mask_panels": overlay, "patient_direction_labels": labels}, vol)


def render_local_zoom_strip(vol: CaseVolume, center_vox: list[float], struct_a: str, struct_b: str, half_size_vox: int = 32, window_width: float | None = None, window_level: float | None = None):
    window_width, window_level = display_window(vol, window_width, window_level)
    point_inside(vol, center_vox)
    if half_size_vox < 1 or half_size_vox > 128:
        raise ValueError("局部半宽范围1至128体素")
    center = np.rint(center_vox).astype(int).tolist()
    box = [slice(max(0, c - half_size_vox), min(vol.ct.shape[i], c + half_size_vox + 1)) for i, c in enumerate(center)]
    indices = sorted(set(int(np.clip(center[2] + dz, 0, vol.ct.shape[2] - 1)) for dz in (-4, -2, 0, 2, 4)))
    tiles = []
    for index in indices:
        ct = np.rot90(vol.ct[box[0], box[1], index])
        mask = np.rot90(vol.label[box[0], box[1], index])
        tiles.append(panels(ct, mask, window_width, window_level, 160,
                            None if vol.spacing is None else vol.spacing[[1, 0]],
                            [ct.shape[0] - 1 - (center[1] - box[1].start), center[0] - box[0].start]))
    canvas = Image.new("RGB", (max(t.width for t in tiles), sum(t.height for t in tiles)))
    y = 0
    for index, tile in zip(indices, tiles):
        canvas.paste(tile, (0, y))
        ImageDraw.Draw(canvas).text((2, y + tile.height - 16), f"native z={index}", fill="white")
        y += tile.height
    crop = tuple(box)
    means = {}
    for name in (struct_a, struct_b):
        values = vol.ct[crop][vol.label[crop] == vol.names[name]] if name in vol.names else np.empty(0)
        means[name] = float(values.mean()) if values.size else None
    difference = None if any(v is None for v in means.values()) else abs(means[struct_a] - means[struct_b])
    return encode(canvas, {"tool": "render_local_zoom_strip", "pair": [struct_a, struct_b], "center_vox": center_vox,
                "center_mm": vol.coordinates(center_vox), "axial_slices": indices,
                "hu_means": means if vol.intensity["hu_verified"] else {name: None for name in means},
                "original_intensity_means": means,
                "relative_contrast_diff": None if difference is None else difference / vol.intensity["reference_std"],
                "window_width": window_width, "window_level": window_level,
                "roi_bbox_vox": [[s.start, s.stop] for s in box],
                "interpretation": "相近HU与掩膜相贴均不能单独证明连续管腔"}, vol)


def render_cpr(vol: CaseVolume, path_vox: list[list[float]], width_mm: float = 20, step_mm: float = 0.5):
    if vol.matrix is None:
        return {"state": "unevaluable", "reason": "CPR需要可信毫米尺度", **vol.metadata()}
    if not 2 <= len(path_vox) <= 1024 or width_mm <= 0 or step_mm <= 0 or width_mm / step_mm > 256:
        raise ValueError("CPR路径/宽度/采样步长无效")
    for point in path_vox:
        point_inside(vol, point)
    world_path = np.asarray(vol.coordinates(path_vox))
    tangent = np.gradient(world_path, axis=0)
    if (np.linalg.norm(tangent, axis=1) == 0).any():
        raise ValueError("路径包含重复点或退化切向量")
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    direction = np.cross(tangent, np.eye(3)[np.argmin(np.abs(tangent), axis=1)])
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    for i in range(1, len(direction)):
        if np.dot(direction[i], direction[i - 1]) < 0:
            direction[i] *= -1
    offsets = np.arange(-width_mm / 2, width_mm / 2 + step_mm / 2, step_mm)
    world = world_path[:, :, None] + direction[:, :, None] * offsets
    coords = nib_inverse(vol, world.transpose(1, 0, 2))
    if any(coords[i].min() < 0 or coords[i].max() > vol.ct.shape[i] - 1 for i in range(3)):
        return {"state": "unevaluable", "reason": "CPR采样范围超出扫描", **vol.metadata()}
    ct = ndimage.map_coordinates(vol.ct, coords, order=1, mode="constant", cval=-1024)
    mask = ndimage.map_coordinates(vol.label, coords, order=0, mode="constant", cval=0)
    ww, wl = display_window(vol, None, None)
    return encode(panels(ct, mask, ww, wl, 512), {"tool": "render_cpr", "path_vox": path_vox,
        "step_mm": step_mm, "width_mm": width_mm, "window_width": ww, "window_level": wl,
        "interpretation": "沿骨架的局部曲面采样；分支点方向需人工核查"}, vol)


def get_volume_overview(vol: CaseVolume):
    center = [(s.start + s.stop - 1) // 2 for s in vol.bbox]
    views = [render_slice_view(vol, plane, center[axis]) for plane, axis in PLANES.items()]
    return {"tool": "get_volume_overview", "state": "supported", "scope": "mask_inventory",
            "profile": vol.profile(), "views": views, "center_slices_xyz": center, **vol.metadata()}
