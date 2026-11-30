# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 白名单间距、强度域与方向来源
import numpy as np

from .contracts import MetadataInput


def positive_spacing(values):
    result = np.asarray(values, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all() or (result <= 0).any():
        raise ValueError("间距必须为三个有限正数，单位mm")
    return result.tolist()


def read_spacing_excel(path, key, layout):
    import openpyxl

    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheet = workbook.active
    matches = []
    try:
        if layout == "imagechd":
            if [str(sheet.cell(1, col).value).strip() for col in (1, 9, 12)] != ["idx", "PixelSpacing", "calculate_z_thick"]:
                raise ValueError("ImageCHD影像信息表布局无效")
            for row, cells in enumerate(sheet.iter_rows(min_col=2, max_col=2), 1):
                value = cells[0].value
                if value is not None and str(int(value)) == str(key):
                    values = [sheet.cell(row, col).value for col in (10, 11, 13)]
                    matches.append({"xy": values[:2], "z": values[2], "z_source": "excel_calculate_z_thick_estimate", "slice_thickness_mm": None})
        else:
            allowed = {"idx", "PixelSpacingX", "PixelSpacingY", "SpacingBetweenSlices", "SliceThickness", "Rows", "Cols"}
            columns = {str(cell.value).strip(): cell.column for cell in next(sheet.iter_rows(max_row=1)) if str(cell.value).strip() in allowed}
            if not {"idx", "PixelSpacingX", "PixelSpacingY"} <= columns.keys():
                raise ValueError("dicom2nii表缺少所需白名单字段")
            for row, cells in enumerate(sheet.iter_rows(min_row=2, min_col=columns["idx"], max_col=columns["idx"]), 2):
                if str(cells[0].value).strip() != str(key):
                    continue
                values = {name: sheet.cell(row, col).value for name, col in columns.items() if name != "idx"}
                explicit_z = values.get("SpacingBetweenSlices")
                matches.append({"xy": [values["PixelSpacingX"], values["PixelSpacingY"]],
                    "z": explicit_z if explicit_z is not None else values.get("SliceThickness"),
                    "z_source": "excel_spacing_between_slices" if explicit_z is not None else "excel_slice_thickness_estimate",
                    "slice_thickness_mm": values.get("SliceThickness"), "rows": values.get("Rows"), "cols": values.get("Cols")})
        if len(matches) != 1:
            raise ValueError("元数据键必须在影像间距表中唯一匹配")
        return matches[0]
    finally:
        workbook.close()


def resolve_spacing(image, metadata: MetadataInput, explicit_spacing=None, verified_geometry=False):
    row = None if metadata.spacing_excel is None else read_spacing_excel(metadata.spacing_excel, metadata.metadata_key, metadata.excel_layout)
    manifest = metadata.manifest_spacing_mm
    header = positive_spacing(image.header.get_zooms()[:3])
    header_valid = image.header.get_xyzt_units()[0] == "mm" and (verified_geometry or not np.allclose(header, [1, 1, 1]))
    spacing, sources = [None] * 3, [None] * 3
    if explicit_spacing is not None:
        spacing, sources = positive_spacing(explicit_spacing), ["explicit_local_spacing"] * 3
        if metadata.z_spacing_is_estimate:
            sources[2] = "explicit_local_spacing_estimate"
    elif verified_geometry:
        spacing, sources = header, ["verified_nifti_affine"] * 3
    else:
        for axis in range(3):
            if row is not None and axis < 2:
                spacing[axis], sources[axis] = row["xy"][axis], "excel_pixel_spacing"
            elif manifest is not None:
                spacing[axis], sources[axis] = manifest[axis], "verified_manifest_spacing"
            elif header_valid and header[axis] != 1:
                spacing[axis], sources[axis] = header[axis], "nifti_header_mm"
            elif row is not None and axis == 2:
                spacing[axis], sources[axis] = row["z"], row["z_source"]
        if all(value is not None for value in spacing):
            spacing = positive_spacing(spacing)
            order = metadata.array_axis_to_spacing_axis
            spacing, sources = [spacing[i] for i in order], [sources[i] for i in order]
        else:
            spacing = None
    return {"spacing_mm": spacing, "spacing_source_by_array_axis": sources,
            "spacing_is_estimate": any("estimate" in str(source) for source in sources),
            "slice_thickness_mm": None if row is None else row.get("slice_thickness_mm"),
            "patient_orientation_verified": verified_geometry,
            "orientation_status": "verified_source_affine" if verified_geometry else "unverified",
            "axis_mapping_recorded": bool(metadata.axis_mapping_provenance) or explicit_spacing is not None or verified_geometry}


def calibrate_intensity(array, hu_verified=False, hu_provenance="", mask=None):
    stride = max(1, int(np.ceil((np.prod(array.shape) / 262144) ** (1 / 3))))
    sample = np.asarray(array[tuple(slice(None, None, stride) for _ in array.shape)], dtype=np.float32)
    if not sample.size or not np.isfinite(sample).all():
        raise ValueError("强度采样为空或含非有限数值")
    low, high = (float(array.min()), float(array.max())) if mask is not None else (float(sample.min()), float(sample.max()))
    verified = bool(hu_verified and hu_provenance.strip())
    mode = "verified_HU" if verified else "normalized_0_1_like" if low >= 0 and high <= 1 else "unsigned_12bit_like" if low >= 0 and high <= 4095 and high > 2000 else "hu_like_uncalibrated" if low <= -500 else "uncalibrated_intensity"
    selected = sample.ravel()
    if mask is not None:
        selected = array[mask > 0]
    elif selected.size:
        selected = selected[selected > np.percentile(selected, 30)]
    if not selected.size:
        raise ValueError("缺少可用于自适应显示的强度样本")
    if verified:
        lo, hi = -200., 600.
    elif mode == "normalized_0_1_like":
        lo, hi = max(0., float(np.percentile(selected, 2)) - .15), min(1., float(np.percentile(selected, 99)) + .05)
    elif mode == "unsigned_12bit_like":
        lo, hi = float(np.percentile(selected, 2)) - 250., float(np.percentile(selected, 99)) + 150.
    else:
        lo, hi = tuple(float(v) for v in np.percentile(selected, (2, 99)))
    if hi <= lo:
        lo, hi = low, high
    if hi <= lo:
        raise ValueError("当前强度域无法形成有效显示窗口")
    return {"intensity_mode": mode, "hu_verified": verified, "range_is_sampled": mask is None,
            "sampled_range": [low, high], "window": [lo, hi],
            "reference_std": max(float(selected.std()), 1e-4),
            "calibration_basis": "verified_conversion_source" if verified else "sampled_range_hint_only"}


def orientation_hints(structures):
    pairs = (("SVC", "IVC", 2), ("RV", "LA", 1), ("PV", "LV", 1), ("RV", "LV", 0), ("RA", "LA", 0))
    hints = []
    for a, b, axis in pairs:
        if all(structures.get(name, {}).get("present") for name in (a, b)):
            delta = structures[a]["centroid_vox"][axis] - structures[b]["centroid_vox"][axis]
            hints.append({"pair": [a, b], "axis": axis, "delta_vox": delta})
    return {"centroid_consistency_hints": hints, "can_verify_patient_orientation": False,
            "caveat": "先心异构和转位可改变结构相对位置；质心符号不确定患者方向"}


def assess_orientation(structures, spacing, header_axcodes):
    def delta(a, b, axis):
        if not all(structures.get(name, {}).get("present") for name in (a, b)):
            return None
        scale = spacing[axis] if spacing is not None else 1.
        return round((structures[a]["centroid_vox"][axis] - structures[b]["centroid_vox"][axis]) * scale, 2)

    dk, rv_la, pv_lv = delta("SVC", "IVC", 2), delta("RV", "LA", 1), delta("PV", "LV", 1)
    rv_lv, ra_la = delta("RV", "LV", 0), delta("RA", "LA", 0)
    ivotes = [value for value in (rv_lv, ra_la) if value is not None]
    jvotes = ([rv_la] if rv_la is not None else []) + ([-pv_lv] if pv_lv is not None else [])
    k_up = dk is None or dk > 0
    if ivotes and jvotes and all(v > 0 for v in ivotes + jvotes) and k_up:
        status = "verified_ras"
    elif ivotes and jvotes and all(v < 0 for v in ivotes + jvotes) and k_up:
        status = "verified_lps"
    else:
        status = "ambiguous"
    return {"header_axcodes": list(header_axcodes), "orientation_status": status,
        "deltas_mm" if spacing is not None else "deltas_vox": {"SVC_minus_IVC_dk": dk, "RV_minus_LA_dj": rv_la,
            "RV_minus_LV_di": rv_lv, "RA_minus_LA_di": ra_la, "PV_minus_LV_dj": pv_lv},
        "method": "prototype_anatomical_centroid_votes", "patient_world_affine_verified": False}


def direction_labels(axis_codes, horizontal_axis, vertical_axis, vertical_reversed=False):
    if axis_codes is None:
        return {side: "?" for side in ("left", "right", "top", "bottom")}
    opposite = {"R": "L", "L": "R", "A": "P", "P": "A", "S": "I", "I": "S"}
    horizontal, vertical = axis_codes[horizontal_axis], axis_codes[vertical_axis]
    return {"left": opposite[horizontal], "right": horizontal,
            "top": vertical if vertical_reversed else opposite[vertical],
            "bottom": opposite[vertical] if vertical_reversed else vertical}
