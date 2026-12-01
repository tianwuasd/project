# 2026-11-30 | GPT-6 / 先心agent项目助手1 | CHD-Bench ImageCHD方向约定与来源
import numpy as np

from .metadata import resolve_spacing

IMAGECHD_ORIENTATION_SOURCE = "https://github.com/Maitri-Labs-Amrita/CHD-Bench/blob/main/src/chd_client/task/imagechd.py"
IMAGECHD_SOURCE_BLOB = "6125a99bddd7193f3a866e1cf4780d0944bcb802"


def imagechd_ras_from_spacing(spacing):
    if spacing is None or len(spacing) != 3 or not np.isfinite(spacing).all() or any(v <= 0 for v in spacing):
        raise ValueError("ImageCHD方向修正需要三个正数毫米间距")
    return np.diag([-float(spacing[0]), -float(spacing[1]), float(spacing[2]), 1.])


def resolve_case_geometry(image, case):
    verified_header = case.geometry == "verified_nifti_ras"
    calibration = resolve_spacing(image, case.metadata, case.local_spacing_mm, verified_header)
    if case.geometry == "imagechd_lps":
        if case.dataset != "imagechd" or not np.allclose(image.header.get_zooms()[:3], [1, 1, 1], atol=1e-6, rtol=0) or not np.isfinite(image.affine).all() or not np.allclose(image.affine[:3, :3], np.eye(3), atol=1e-6, rtol=0):
            raise ValueError("影像头不符合CHD-Bench所声明的原始ImageCHD约定；拒绝应用方向修正")
        matrix = imagechd_ras_from_spacing(calibration["spacing_mm"])
        calibration.update(patient_orientation_verified=True, orientation_status="imagechd_dataset_convention",
            orientation_source=IMAGECHD_ORIENTATION_SOURCE, orientation_source_blob=IMAGECHD_SOURCE_BLOB,
            native_axis_directions=["L", "P", "S"], original_dicom_origin_verified=False,
            header_origin_used=False,
            orientation_verification_scope="dataset_convention_and_expected_header",
            coordinate_origin="dataset_defined_zero_origin")
        return matrix, calibration, "imagechd_dataset_ras"
    if verified_header:
        if image.header.get_xyzt_units()[0] != "mm" or not (int(image.header["sform_code"]) or int(image.header["qform_code"])) or np.allclose(image.affine, np.eye(4)) or not np.isfinite(image.affine).all() or abs(np.linalg.det(image.affine[:3, :3])) < 1e-9:
            raise ValueError("患者空间需要有效、非identity且已核实来源的毫米affine")
        return image.affine.copy(), calibration, "verified_nifti_ras"
    matrix = None if calibration["spacing_mm"] is None else np.diag([*calibration["spacing_mm"], 1.])
    return matrix, calibration, "voxel" if matrix is None else "local_mm"
