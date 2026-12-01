# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 纯原图、预测轮廓与双模型差异的内存审查图
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from ..rendering import encode, prototype_resize
from ..ct_only import slice_markers


def quality_view(vol, structure, index, coarse, fine, current):
    vol.resources.check(int(vol.ct.shape[0]*vol.ct.shape[1])*32)
    z = index
    low, high = vol.intensity["window"]
    reversed_vertical, labels = slice_markers(vol.matrix, vol.calibration["patient_orientation_verified"], vol.geometry, 2)
    def plane(array):
        value = array if array.ndim == 2 else array[:, :, z]
        return np.rot90(value) if reversed_vertical else value.T
    gray = np.uint8(np.clip((plane(vol.ct)-low)/(high-low), 0, 1)*255)
    raw = np.repeat(gray[:, :, None], 3, axis=2)
    contour, difference = raw.copy(), raw.copy()
    mask = plane(current).astype(bool)
    contour[mask & ~ndimage.binary_erosion(mask)] = (0, 255, 128)
    a = plane(coarse).astype(bool)
    if fine is None:
        difference[a] = (160, 255, 80)
        difference_caption = "coarse prediction; second model not run"
    else:
        b = plane(fine).astype(bool)
        difference[a & ~b] = (255, 80, 80)
        difference[b & ~a] = (80, 160, 255)
        difference_caption = "red=VoxTell only blue=MedSAM3 only"
    panels = [prototype_resize(Image.fromarray(value), "axial", vol.spacing, 320) for value in (raw, contour, difference)]
    width, height = panels[0].size
    canvas = Image.new("RGB", (width, 3*(height+22)), "black")
    draw = ImageDraw.Draw(canvas)
    for row, (panel, caption) in enumerate(zip(panels, ("raw CT", "current prediction contour", difference_caption))):
        top = row*(height+22)
        canvas.paste(panel, (0, top+22))
        draw.text((3, top+3), f"{structure} z={z} {caption}", fill="white")
        draw.text((2, top+22+height//2), labels["left"], fill="white")
        draw.text((width-10, top+22+height//2), labels["right"], fill="white")
    image = encode(canvas, {"tool": "segmentation_quality_view", "structure": structure, "axis": 2,
        "slice_index": z, "layout": "raw_prediction_contour_dual_difference", "patient_direction_labels": labels}, vol)
    image["comparison"] = "coarse_only" if fine is None else "dual_model_predictions"
    image.update(mask_source="prediction", label_access="generated_prediction_only", input_mode="prediction_assisted")
    return image
