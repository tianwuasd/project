from copy import deepcopy
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / ".deps/torchio0196")]

import nibabel as nib

from aaoca_reproduction.audit import load_frozen
from aaoca_reproduction.intensity_calibration import CALIBRATED_RECIPE, calibration_for_case
from aaoca_reproduction.labels import read_label_rows, reviewed_labels
from aaoca_reproduction.preprocessing import method, preprocessing_identity
from aaoca_reproduction.records import load_config, signature
from aaoca_reproduction.workflow import generate_run_configs


# 2026-12-03，GPT-6，先心代码助手4：真实两例头信息与内存合同，不生成病例或模型产物。
def main():
    path = ROOT / "course/datasets/three-source-20261128-v2/project.dataset.json"
    started = perf_counter()
    config = load_config(path)
    manifest = load_frozen(config)
    cases = [next(case for case in manifest["cases"] if case["dataset"] == name) for name in ("chd1282", "aaoca")]
    before = [[signature(case[key]) for key in ("image", "label")] for case in cases]
    registry = {"schema": "reader-to-HU-v1", "cases": {}}
    for case in cases:
        image = nib.load(case["image"])
        shifted = case["dataset"] == "chd1282"
        registry["cases"][case["case_id"]] = {
            "input_domain": "nifti_reader_scaled", "output_unit": "HU", "input": signature(case["image"]),
            "status": "research_approved", "source_value_state": "HU_plus_1024" if shifted else "HU",
            "scale": 1, "offset": -1024 if shifted else 0,
            "reader_scaling": {"slope": float(image.dataobj.slope), "intercept": float(image.dataobj.inter)},
            "reference": [{"date": "2026-12-03", "source": "CHD1282_user_confirmation" if shifted else "AAOCA_HU_identity_C1",
                           "scope": "research_input_contract_not_DICOM_calibration_certification"}]}
    corrected = {**deepcopy(config), "classification_recipe": CALIBRATED_RECIPE,
                 "prepared_input_policy": "calibrated", "_reader_to_HU": registry}
    for case in cases:
        original = preprocessing_identity(case, method(config))
        changed = preprocessing_identity(case, method(corrected, case))
        assert original != changed
        assert original == preprocessing_identity(case, method(config))
    case = cases[0]
    invalid = deepcopy(registry["cases"][case["case_id"]])
    invalid["offset"] = 0
    with TestCase().assertRaises(ValueError):
        calibration_for_case(case, invalid)
    planned = generate_run_configs(corrected, path, ROOT / "course/hu-corrected-metadata-plan", check=True)
    assert all(value["classification_recipe"] == CALIBRATED_RECIPE and value["prepared_input_policy"] == "calibrated"
               and "_reader_to_HU" not in value for value in planned["configurations"].values())
    assert all("hu-corrected-v1" in value["classification"]["run_directory"]
               for name, value in planned["configurations"].items() if name.endswith("train.json"))
    truth = reviewed_labels(read_label_rows(config["diagnoses"]), {**manifest, "cases": cases}, "corrected_research_sources")
    assert cases[0]["patient_key"] not in truth and truth[cases[1]["patient_key"]]["labels"]["aaoca_present"] == 1
    assert before == [[signature(case[key]) for key in ("image", "label")] for case in cases]
    print(json.dumps({"real_case_headers": 2, "mapping_identity_sensitive": True, "wrong_offset_refused": True,
        "old_method_unchanged": True, "generator_preserves_new_recipe": True, "new_files": 0,
        "CHD_source_not_reused_as_negative": True,
        "arrays_read": 0, "model_forwards": 0, "training_updates": 0,
        "formal_calibration_file_chain_tested": False, "seconds": perf_counter() - started}), flush=True)


if __name__ == "__main__":
    main()
