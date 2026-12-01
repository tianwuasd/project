# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 单病例缓存与空间来源
from collections import OrderedDict
import hashlib
import json
import time

import nibabel as nib
import numpy as np
import psutil
from scipy import ndimage

from .contracts import Budget, CaseInput, DATASET_LABELS
from .datasets import case_fingerprint
from .metadata import assess_orientation, calibrate_intensity, orientation_hints, resolve_spacing

TOOL_VERSION = "chd-view-tools-0.4.0"


class Resources:
    def __init__(self, budget: Budget):
        self.budget = budget
        self.process = psutil.Process()
        self.started = time.monotonic()
        self.limit = budget.ram_gb * 1024**3
        self.peak_rss = self.process.memory_info().rss

    def check(self, additional_bytes=0):
        rss = self.process.memory_info().rss
        self.peak_rss = max(self.peak_rss, rss)
        memory = psutil.virtual_memory()
        reserve = memory.total * (1 - self.budget.available_fraction)
        if rss + additional_bytes > self.limit or memory.available - additional_bytes < reserve:
            raise MemoryError(f"内存需求超过任务/100GiB上限，或整机剩余内存低于{1-self.budget.available_fraction:.0%}保留量")
        if time.monotonic() - self.started > self.budget.max_seconds:
            raise TimeoutError("病例时间预算耗尽")


class CaseVolume:
    def __init__(self, case: CaseInput, budget: Budget):
        self.case = case
        self.budget = budget
        self.resources = Resources(budget)
        self.fingerprint = case_fingerprint(case)
        ct_image = nib.load(case.image)
        mask_image = nib.load(case.mask)
        if len(ct_image.shape) != 3 or ct_image.shape != mask_image.shape:
            raise ValueError("需要同形状三维CT与掩膜")
        self.source_shape = ct_image.shape
        self.header_axcodes = nib.aff2axcodes(ct_image.affine)
        if case.roi_vox is not None and any(stop > self.source_shape[i] for i, (_, stop) in enumerate(case.roi_vox)):
            raise ValueError("局部区域超出源图像范围")
        region = tuple(slice(start, stop) for start, stop in case.roi_vox) if case.roi_vox else (slice(None),) * 3
        self.origin = np.asarray([start for start, _ in case.roi_vox] if case.roi_vox else [0, 0, 0])
        selected_shape = [stop - start for start, stop in case.roi_vox] if case.roi_vox else self.source_shape
        self.resources.check(int(np.prod(selected_shape)) * 48 + budget.cache_mb * 1024**2)
        if not np.allclose(ct_image.affine, mask_image.affine, atol=1e-4):
            raise ValueError("CT和掩膜的affine不一致；请在独立预处理阶段核实重采样")
        self.matrix = None
        self.calibration = resolve_spacing(ct_image, case.metadata, case.local_spacing_mm, case.geometry == "verified_nifti_ras")
        self.geometry = case.geometry
        if case.geometry == "verified_nifti_ras":
            if ct_image.header.get_xyzt_units()[0] != "mm":
                raise ValueError("可信NIfTI必须声明毫米单位")
            if not (int(ct_image.header["sform_code"]) or int(ct_image.header["qform_code"])):
                raise ValueError("可信NIfTI需要有效qform或sform")
            if np.allclose(ct_image.affine, np.eye(4)):
                raise ValueError("identity affine不能作为患者世界坐标")
            if not np.isfinite(ct_image.affine).all() or abs(np.linalg.det(ct_image.affine[:3, :3])) < 1e-9:
                raise ValueError("affine无效")
            self.matrix = ct_image.affine.copy()
        elif case.geometry == "local_mm":
            self.matrix = np.diag([*case.local_spacing_mm, 1.0])
        elif self.calibration["spacing_mm"] is not None:
            self.matrix = np.diag([*self.calibration["spacing_mm"], 1.0])
            self.geometry = "local_mm"
        if self.matrix is not None:
            self.matrix[:3, 3] += self.matrix[:3, :3] @ self.origin
        self.names = {name: i for i, name in enumerate(DATASET_LABELS[case.dataset]) if i}
        raw_mask = np.asarray(mask_image.dataobj[region])
        if not np.issubdtype(raw_mask.dtype, np.integer):
            raise ValueError("掩膜必须为整数标签")
        if raw_mask.min() < 0 or raw_mask.max() > len(self.names):
            raise ValueError("掩膜标签超出数据集显式映射")
        self.label = raw_mask.astype(np.uint8, copy=False)
        self.ct = np.asarray(ct_image.dataobj[region], dtype=np.float32)
        if not np.isfinite(self.ct).all():
            raise ValueError("CT含非有限数值")
        self.boxes = ndimage.find_objects(self.label, max_label=len(self.names))
        if not any(box is not None for box in self.boxes):
            raise ValueError("掩膜前景为空")
        boxes = [box for box in self.boxes if box is not None]
        self.bbox = tuple(slice(max(0, min(b[i].start for b in boxes) - 4), min(self.ct.shape[i], max(b[i].stop for b in boxes) + 4)) for i in range(3))
        self.intensity = calibrate_intensity(self.ct, case.hu_verified, case.metadata.hu_provenance, self.label)
        self.cache = OrderedDict()
        self.cache_bytes = 0
        self.profile_cache = None
        self.resources.check()

    @property
    def spacing(self):
        return None if self.matrix is None else np.linalg.norm(self.matrix[:3, :3], axis=0)

    def coordinates(self, point):
        return None if self.matrix is None else nib.affines.apply_affine(self.matrix, point).tolist()

    def metadata(self):
        return {"tool_version": TOOL_VERSION, "coordinate_system": self.geometry,
                "geometry_provenance": "verified_source" if self.case.geometry != "voxel" else "resolved_local_metadata" if self.matrix is not None else "unverified",
                "world_convention": "RAS+ mm" if self.case.geometry == "verified_nifti_ras" else None,
                "spacing_mm": None if self.spacing is None else self.spacing.tolist(),
                "affine": None if self.matrix is None else self.matrix.tolist(),
                "voxel_origin_in_source": self.origin.tolist(), "source_shape": list(self.source_shape),
                "local_shape": list(self.ct.shape),
                "coverage": "partial_roi" if self.case.roi_vox else "whole_input_volume",
                "hu_verified": self.intensity["hu_verified"], "mask_source": self.case.mask_source,
                "data_calibration_summary": {**self.calibration, **self.intensity}}

    def profile(self):
        if self.profile_cache is not None:
            return self.profile_cache
        structures = {}
        voxel_ml = None if self.matrix is None else abs(np.linalg.det(self.matrix[:3, :3])) / 1000
        for name, label_id in self.names.items():
            box = self.boxes[label_id - 1]
            if box is None:
                structures[name] = {"present": False, "state": "unevaluable", "voxel_count": 0}
                continue
            mask = self.label[box] == label_id
            count = int(mask.sum())
            center = np.asarray(ndimage.center_of_mass(mask)) + [s.start for s in box]
            intensity = self.ct[box][mask] if self.intensity["hu_verified"] else None
            structures[name] = {"present": True, "state": "supported", "voxel_count": count,
                "volume_ml": None if voxel_ml is None else count * voxel_ml,
                "centroid_vox": center.tolist(), "centroid_mm": self.coordinates(center),
                "bbox_vox": [[s.start, s.stop] for s in box],
                "hu_mean": None if intensity is None else float(intensity.mean()),
                "hu_std": None if intensity is None else float(intensity.std()),
                "touches_scan_boundary": any(s.start == 0 or s.stop == self.ct.shape[i] for i, s in enumerate(box))}
        ratios = {}
        for a, b in (("PA", "AO"), ("LV", "RV"), ("LA", "RA")):
            numerator, denominator = structures[a]["voxel_count"], structures[b]["voxel_count"]
            ratios[f"{a}_to_{b}_volume_ratio"] = numerator / denominator if denominator and numerator else None
        orientation = assess_orientation(structures, self.spacing, self.header_axcodes)
        self.profile_cache = {"tool": "extract_anatomy_profile", "state": "supported", "scope": "mask_inventory",
            "shape": list(self.ct.shape), "structures": structures, "available_label_schema": list(self.names), "volume_ratios": ratios,
            "diagnosis_state": "unknown", "orientation_info": orientation,
            "orientation_hints": orientation_hints(structures), **self.metadata()}
        return self.profile_cache

    def cached(self, name, arguments, compute):
        self.resources.check()
        key = hashlib.sha256(json.dumps([TOOL_VERSION, name, arguments], sort_keys=True, allow_nan=False).encode()).hexdigest()
        if key in self.cache:
            result, size = self.cache.pop(key)
            self.cache[key] = (result, size)
            return result, True, key
        result = compute()
        size = len(json.dumps(result, allow_nan=False).encode())
        limit = self.budget.cache_mb * 1024**2
        if size <= limit:
            while self.cache and self.cache_bytes + size > limit:
                _, (_, removed_size) = self.cache.popitem(last=False)
                self.cache_bytes -= removed_size
            self.cache[key] = (result, size)
            self.cache_bytes += size
        self.resources.check()
        return result, False, key
