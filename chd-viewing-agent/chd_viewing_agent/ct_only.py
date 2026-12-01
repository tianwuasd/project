# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 无结构标签读取的CT缓存与主动原图观察
from collections import OrderedDict
from typing import Annotated, Literal

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw
from pydantic import Field

from .contracts import require_ct_only
from .datasets import case_fingerprint
from .metadata import calibrate_intensity, direction_labels
from .spatial import resolve_case_geometry
from .rendering import encode, PLANES, prototype_resize
from .volume import CaseVolume, Resources
from .input_guard import ensure_input_guard

Plane = Literal["axial", "coronal", "sagittal"]
Radius = Annotated[int, Field(gt=0, description="正整数体素半径；视野自动与当前CT边界相交，图像显示尺寸固定")]
VoxelPoint = Annotated[tuple[float, float, float], Field(description="当前local_shape内的三个原生体素坐标；使用体素坐标而非PNG像素或毫米坐标")]


class CTOnlyVolume(CaseVolume):
    def __init__(self, case, budget):
        require_ct_only(case)
        ensure_input_guard(case)
        self.ct_only = True
        self.case, self.budget = case, budget
        self.resources = Resources(budget)
        self.fingerprint = case_fingerprint(case)
        image = nib.load(case.image)
        if len(image.shape) != 3:
            raise ValueError("需要三维CT")
        self.source_shape = image.shape
        if case.roi_vox is not None and any(stop > image.shape[i] for i, (_, stop) in enumerate(case.roi_vox)):
            raise ValueError("CT局部区域超出原始体积")
        region = tuple(slice(a, b) for a, b in case.roi_vox) if case.roi_vox else (slice(None),)*3
        shape = [b-a for a, b in case.roi_vox] if case.roi_vox else image.shape
        self.resources.check(int(np.prod(shape))*12 + budget.cache_mb*1024**2)
        self.origin = np.asarray([a for a, _ in case.roi_vox] if case.roi_vox else [0, 0, 0])
        self.matrix, self.calibration, self.geometry = resolve_case_geometry(image, case)
        if self.matrix is not None:
            self.matrix[:3, 3] += self.matrix[:3, :3] @ self.origin
        self.ct = np.asarray(image.dataobj[region], dtype=np.float32)
        if not np.isfinite(self.ct).all():
            raise ValueError("CT含非有限强度")
        self.intensity = calibrate_intensity(self.ct, case.hu_verified, case.metadata.hu_provenance)
        self.names = {}
        self.cache, self.cache_bytes, self.profile_cache = OrderedDict(), 0, None
        self.resources.check()

    def metadata(self):
        return {**super().metadata(), "world_convention": "RAS+ mm; dataset-defined zero origin" if self.geometry == "imagechd_dataset_ras" else "RAS+ mm" if self.geometry == "verified_nifti_ras" else None,
                "input_mode": "prediction_assisted" if getattr(self, "prediction_only", False) else "ct_only",
                "mask_source": "prediction" if getattr(self, "prediction_only", False) else None,
                "label_access": "generated_prediction_only" if getattr(self, "prediction_only", False) else "forbidden",
                "structure_localization_source": "frozen_model_prediction" if getattr(self, "prediction_only", False) else "model_selected_CT_coordinates"}

    def profile(self):
        if getattr(self, "prediction_only", False):
            return super().profile()
        return {"tool": "ct_input_profile", "scope": "CT_only", "shape": list(self.ct.shape),
                "structures": {}, "automatic_structure_measurements": False, **self.metadata()}


def validate_point(vol, center):
    if len(center) != 3 or not np.isfinite(center).all() or any(x < 0 or x > vol.ct.shape[i]-1 for i, x in enumerate(center)):
        raise ValueError("模型选择的坐标需要位于当前CT范围内")
    return [float(x) for x in center]


def crop_selection(shape, axis, index, center=None, radius=48):
    if axis not in (0, 1, 2) or not 0 <= index < shape[axis]:
        raise ValueError("CT切片索引越界")
    if radius <= 0:
        raise ValueError(f"radius_vox必须为正整数，收到{radius!r}")
    selection = [slice(None)]*3
    if center is not None:
        for dimension in range(3):
            if dimension != axis:
                value = int(round(center[dimension]))
                selection[dimension] = slice(max(0, value-radius), min(shape[dimension], value+radius+1))
    selection[axis] = index
    return tuple(selection)


def slice_markers(matrix, orientation_verified, geometry, axis):
    axes = [i for i in range(3) if i != axis]
    vertical_reversed = not (geometry == "imagechd_dataset_ras" and axis == 2)
    codes = nib.aff2axcodes(matrix) if orientation_verified else None
    return vertical_reversed, direction_labels(codes, axes[0], axes[1], vertical_reversed)


def raw_tile(vol, axis, index, center=None, radius=48, side=384):
    selection = vol.ct[crop_selection(vol.ct.shape, axis, index, center, radius)]
    vertical_reversed, labels = slice_markers(vol.matrix, vol.calibration["patient_orientation_verified"], vol.geometry, axis)
    plane = np.rot90(selection) if vertical_reversed else selection.T
    low, high = vol.intensity["window"]
    pixels = np.uint8(np.clip((plane-low)/(high-low), 0, 1)*255)
    name = next(key for key, value in PLANES.items() if value == axis)
    image = prototype_resize(Image.fromarray(pixels), name, vol.spacing, side)
    canvas = Image.new("L", (image.width, image.height+22), 0)
    canvas.paste(image, (0, 22))
    draw = ImageDraw.Draw(canvas)
    draw.text((3, 3), f"axis={axis} index={index} | CT only", fill=255)
    for position, text in (((2, 22+image.height//2), labels["left"]), ((canvas.width-10, 22+image.height//2), labels["right"]),
                           ((canvas.width//2, 23), labels["top"]), ((canvas.width//2, canvas.height-12), labels["bottom"])):
        draw.text(position, text, fill=255)
    return canvas


def raw_image(vol, axis, indices, center=None, radius=48):
    tiles = [raw_tile(vol, axis, index, center, radius, 256 if len(indices)>1 else 512) for index in indices]
    sheet = Image.new("L", (sum(t.width for t in tiles), max(t.height for t in tiles)), 0)
    offset = 0
    for tile in tiles:
        sheet.paste(tile, (offset, 0))
        offset += tile.width
    _, labels = slice_markers(vol.matrix, vol.calibration["patient_orientation_verified"], vol.geometry, axis)
    selection = crop_selection(vol.ct.shape, axis, indices[0], center, radius)
    bounds = {str(i): [selection[i].start or 0, selection[i].stop or vol.ct.shape[i]] for i in range(3) if i != axis}
    return encode(sheet, {"tool": "ct_raw_view", "axis": axis, "indices": indices, "patient_direction_labels": labels,
        "overlay": False, "has_mask_panels": False, "center_vox": center,
        "requested_radius_vox": radius if center is not None else None,
        "in_plane_bounds_vox": bounds,
        "window_original_intensity": vol.intensity["window"], "localization_source": "uniform_input_sampling" if center is None else "model_selected_voxel"}, vol)


def response(vol, tool, images, center, summary, **metrics):
    return {"evidence_id": None, "tool": tool, "status": "supported", "summary": summary,
        "metrics": {"geometry": vol.metadata(), "label_access": "forbidden", **metrics},
        "coords_mm": vol.coordinates(center), "key_slices_xyz": [int(round(v)) for v in center],
        "images": images, "budget_remaining": None}


def look_whole_heart(vol):
    center = [(size-1)/2 for size in vol.ct.shape]
    indices = [int(round((vol.ct.shape[2]-1)*fraction)) for fraction in (.15, .325, .5, .675, .85)]
    images = [raw_image(vol, 2, indices)] + [raw_image(vol, axis, [int(round(center[axis]))]) for axis in (1, 0)]
    return response(vol, "look_whole_heart", images, center,
        "CT原图概览：按输入范围均匀取样；解剖识别与下一步坐标由模型根据原图选择", profile=vol.profile(), hints=[],
        sampling_scope="whole_input_uniform_samples", automatic_heart_localization=False)


def view_slice(vol, plane: Plane, target: Annotated[int, Field(ge=0)], overlay: Literal[False] = False):
    if overlay:
        raise PermissionError("CT只读推理禁止标签轮廓或标签面板")
    if plane not in PLANES:
        raise ValueError("平面必须为axial、coronal或sagittal原生轴名称")
    axis = PLANES[plane]
    center = [(size-1)/2 for size in vol.ct.shape]
    center[axis] = target
    validate_point(vol, center)
    return response(vol, "view_slice", [raw_image(vol, axis, [target])], center, "指定位置的CT原图", plane=plane, slice_index=target)


def local_view(vol, tool, center_vox, plane, radius_vox, **task):
    center = validate_point(vol, center_vox)
    if plane not in PLANES:
        raise ValueError(f"plane必须为axial/coronal/sagittal，收到{plane!r}")
    if radius_vox <= 0:
        raise ValueError(f"radius_vox必须为正整数，收到{radius_vox!r}")
    axis = PLANES[plane]
    middle = int(round(center[axis]))
    indices = [max(0, min(vol.ct.shape[axis]-1, middle+delta)) for delta in (-2, -1, 0, 1, 2)]
    return response(vol, tool, [raw_image(vol, axis, indices, center, radius_vox)], center,
        "模型指定位置的连续五层CT原图；解剖关系由视觉观察判断，不提供标签几何测量",
        indices=indices, requested_task=task, automatic_structure_measurements=False)


def check_connection(vol, struct_a: str, struct_b: str, center_vox: VoxelPoint, plane: Plane = "axial", radius_vox: Radius = 48):
    return local_view(vol, "check_connection", center_vox, plane, radius_vox, struct_a=struct_a, struct_b=struct_b)


def check_vessel(vol, structure: str, center_vox: VoxelPoint, plane: Plane = "axial", radius_vox: Radius = 48):
    return local_view(vol, "check_vessel", center_vox, plane, radius_vox, structure=structure)


TOOLS = {
    "look_whole_heart": (look_whole_heart, "无标签的CT均匀五层轴位及冠/矢状位概览；从原图识别解剖并选择下一步"),
    "view_slice": (view_slice, "只读取指定整数层号的CT原图；禁止overlay，不支持标签质心跳转"),
    "check_connection": (check_connection, "根据模型在CT中选择的center_vox查看连接疑点连续五层原图；无标签接触测量"),
    "check_vessel": (check_vessel, "根据模型在CT中选择的center_vox查看血管连续五层原图；无标签管径/连通域测量"),
}
