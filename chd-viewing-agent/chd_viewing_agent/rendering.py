# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 指定demo的全心与局部视图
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
from .rules.registry import load_thresholds

COLORS = ((0, 0, 0), (235, 64, 52), (52, 152, 235), (245, 166, 35), (46, 204, 113),
          (255, 80, 180), (0, 210, 211), (180, 180, 90), (155, 89, 182), (142, 68, 173), (255, 230, 0))
PLANES = {"axial": 2, "coronal": 1, "sagittal": 0}
WINDOWS = {"vessel": (800, 200), "soft": (400, 40), "lung": (1500, -600)}
STRUCTURE_COLORS = dict(zip(("LV", "RV", "LA", "RA", "AO", "PA", "Myo", "SVC", "IVC", "PV"), COLORS[1:]))


def prototype_rgb(vol, ct, mask, width, level, overlay):
    low, high = level - width / 2, level + width / 2
    gray = np.uint8((np.clip(ct, low, high) - low) / max(high - low, 1e-6) * 255)
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    if overlay:
        for name, label_id in vol.names.items():
            region = mask == label_id
            if not region.any():
                continue
            eroded = region.copy()
            eroded[1:, :] &= region[:-1, :]
            eroded[:-1, :] &= region[1:, :]
            eroded[:, 1:] &= region[:, :-1]
            eroded[:, :-1] &= region[:, 1:]
            rgb[region & ~eroded] = STRUCTURE_COLORS[name]
    return rgb


def prototype_resize(image, plane, spacing, max_side):
    spacing = np.ones(3) if spacing is None else spacing
    axis = PLANES[plane]
    remaining = [i for i in range(3) if i != axis]
    physical = np.asarray(image.size) * np.asarray(spacing)[remaining]
    target = tuple(max(32, round(float(value))) for value in physical * max_side / physical.max())
    return image.resize(target, Image.Resampling.BILINEAR)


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
                "structure_palette": {name: list(STRUCTURE_COLORS[name]) for name in vol.names},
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
    if window_width is None or not vol.intensity["hu_verified"]:
        low, high = vol.intensity["window"]
        return high - low, (low + high) / 2
    return window_width, window_level


def render_slice_view(vol: CaseVolume, plane: str, slice_index: int, window_width: float | None = None, window_level: float | None = None, overlay: bool = True, max_side: int = 384):
    window_width, window_level = display_window(vol, window_width, window_level)
    if window_width <= 0 or not 64 <= max_side <= 1024:
        raise ValueError("窗宽必须为正数，单图边长范围64至1024")
    axis = PLANES[plane]
    if slice_index < 0 or slice_index >= vol.ct.shape[axis]:
        raise ValueError("层号超出扫描范围")
    from .ct_only import slice_markers
    reversed_vertical, labels = slice_markers(vol.matrix, vol.calibration["patient_orientation_verified"], vol.geometry, axis)
    ct, label = [(np.rot90(plane) if reversed_vertical else plane.T) for plane in (np.take(arr, slice_index, axis=axis) for arr in (vol.ct, vol.label))]
    canvas = prototype_resize(Image.fromarray(prototype_rgb(vol, ct, label, window_width, window_level, overlay)), plane, vol.spacing, max_side)
    draw = ImageDraw.Draw(canvas)
    draw.text((2, canvas.height // 2), labels["left"], fill="white")
    draw.text((canvas.width - 12, canvas.height // 2), labels["right"], fill="white")
    draw.text((canvas.width//2, 17), labels["top"], fill="white")
    draw.text((canvas.width//2, canvas.height-12), labels["bottom"], fill="white")
    draw.rectangle((0, 0, canvas.width, 16), fill="black")
    draw.text((4, 2), f"{plane} idx={slice_index} [{window_level-window_width/2:.2f},{window_level+window_width/2:.2f}]", fill="white")
    return encode(canvas, {"tool": "render_slice_view", "plane": plane, "voxel_axis": axis,
                          "slice_index": slice_index, "window_width": window_width, "window_level": window_level,
                          "has_mask_panels": False, "overlay": overlay, "patient_direction_labels": labels}, vol)


def render_local_zoom_strip(vol: CaseVolume, center_vox: list[float], struct_a: str, struct_b: str, half_size_vox: int = 40, window_width: float | None = None, window_level: float | None = None):
    window_width, window_level = display_window(vol, window_width, window_level)
    point_inside(vol, center_vox)
    if half_size_vox < 1 or half_size_vox > 128:
        raise ValueError("局部半宽范围1至128体素")
    center = np.rint(center_vox).astype(int).tolist()
    box = [slice(max(0, c - half_size_vox), min(vol.ct.shape[i], c + half_size_vox)) for i, c in enumerate(center)]
    indices = [int(np.clip(center[2] + dz, 0, vol.ct.shape[2] - 1)) for dz in (-4, -2, 0, 2, 4)]
    canvas = Image.new("RGB", (len(indices) * 128, 276))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 3), f"Zoom {struct_a}-{struct_b} top=raw bottom=contour", fill="white")
    for column, index in enumerate(indices):
        ct, mask = [(array[box[0], box[1], index].T if vol.geometry == "imagechd_dataset_ras" else np.rot90(array[box[0], box[1], index])) for array in (vol.ct, vol.label)]
        for row in range(2):
            tile = Image.fromarray(prototype_rgb(vol, ct, mask, window_width, window_level, bool(row))).resize((128, 128), Image.Resampling.BILINEAR)
            canvas.paste(tile, (column * 128, 20 + row * 128))
        draw.text((column * 128 + 4, 22), f"z={index}", fill="yellow")
    crop = tuple(slice(max(0, c - 16), min(vol.ct.shape[i], c + 16)) for i, c in enumerate(center))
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
                "continuity_hint": "high_blood_pool_continuity" if difference is not None and difference / vol.intensity["reference_std"] < load_thresholds()["continuity_relative_diff"] else "moderate_or_boundary_contrast",
                "layout": "top_raw_bottom_contour", "z_offsets": [-4, -2, 0, 2, 4],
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
    center = [(s.start + s.stop) // 2 for s in vol.bbox]
    bz = vol.bbox[2]
    indices = [int(round(bz.start + fraction * (bz.stop - bz.start - 1))) for fraction in (.15, .35, .50, .65, .85)]
    width, level = display_window(vol, None, None)
    canvas = Image.new("RGB", (800, 178))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 2), f"Whole-Heart Axial Coverage z={indices}", fill="white")
    for column, index in enumerate(indices):
        ct, mask = [(array[vol.bbox[0], vol.bbox[1], index].T if vol.geometry == "imagechd_dataset_ras" else np.rot90(array[vol.bbox[0], vol.bbox[1], index])) for array in (vol.ct, vol.label)]
        tile = Image.fromarray(prototype_rgb(vol, ct, mask, width, level, True)).resize((160, 160), Image.Resampling.BILINEAR)
        canvas.paste(tile, (column * 160, 18))
        draw.text((column * 160 + 4, 20), f"z={index}", fill="yellow")
    strip = encode(canvas, {"tool": "get_volume_overview", "view": "whole_heart_axial_strip", "voxel_axis": 2,
        "axial_slices": indices, "heart_z_fraction_range": [.15, .85], "window_width": width,
        "window_level": level, "overview_is_sampled": True}, vol)
    views = [strip, render_slice_view(vol, "coronal", center[1]), render_slice_view(vol, "sagittal", center[0])]
    return {"tool": "get_volume_overview", "state": "supported", "scope": "mask_inventory",
            "profile": vol.profile(), "views": views, "center_slices_xyz": center,
            "whole_heart_bbox_vox": [[s.start, s.stop] for s in vol.bbox], **vol.metadata()}
