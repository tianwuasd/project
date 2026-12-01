# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 方向矩阵、屏幕标记及可选只读影像头检查
import argparse
import json
from pathlib import Path
import time

import nibabel as nib
import numpy as np

from chd_viewing_agent.contracts import read_config
from chd_viewing_agent.ct_only import slice_markers
from chd_viewing_agent.datasets import load_cases
from chd_viewing_agent.spatial import imagechd_ras_from_spacing, resolve_case_geometry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    matrix = imagechd_ras_from_spacing((.3, .4, .7))
    assert nib.aff2axcodes(matrix) == ("L", "P", "S")
    assert np.allclose(nib.affines.apply_affine(matrix, [10, 20, 30]), [-3, -8, 21])
    point = [10.5, 20.5, 30.5]
    assert np.allclose(nib.affines.apply_affine(np.linalg.inv(matrix), nib.affines.apply_affine(matrix, point)), point)
    assert slice_markers(matrix, True, "imagechd_dataset_ras", 2) == (False, {"left": "R", "right": "L", "top": "A", "bottom": "P"})
    assert slice_markers(matrix, True, "imagechd_dataset_ras", 1)[1] == {"left": "R", "right": "L", "top": "S", "bottom": "I"}
    assert slice_markers(matrix, True, "imagechd_dataset_ras", 0)[1] == {"left": "A", "right": "P", "top": "S", "bottom": "I"}
    assert set(slice_markers(None, False, "voxel", 2)[1].values()) == {"?"}
    headers = []
    if args.config:
        config = read_config(args.config)
        for case in load_cases(config.cases, config.groups)[:2]:
            image = nib.load(case.image)
            corrected, calibration, geometry = resolve_case_geometry(image, case)
            assert geometry == "imagechd_dataset_ras" and calibration["patient_orientation_verified"]
            assert nib.aff2axcodes(corrected) == ("L", "P", "S")
            assert not calibration["original_dicom_origin_verified"]
            headers.append({"case_key": case.case_key, "shape": list(image.shape), "header_zooms": list(image.header.get_zooms()[:3]),
                "corrected_axis_codes": list(nib.aff2axcodes(corrected)), "spacing_mm": calibration["spacing_mm"]})
    print(json.dumps({"status": "passed", "headers": headers, "CT_voxel_array_reads": 0, "label_reads": 0,
        "model_calls": 0, "files_written": 0, "elapsed_sec": round(time.monotonic()-started, 3)}, default=float))


if __name__ == "__main__":
    main()
