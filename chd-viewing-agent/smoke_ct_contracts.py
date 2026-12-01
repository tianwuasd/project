# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 无病例读入的CT推理隔离合同检查
from pathlib import Path
import json
import time
import unittest
import argparse
from pydantic import ValidationError

from chd_viewing_agent.contracts import BackendConfig, Budget, CaseInput, require_ct_only
from chd_viewing_agent.runtime import ViewingSession
from chd_viewing_agent.toolbox import argument_model, tool_schemas
from chd_viewing_agent.workbench import SlicerConnection


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    assertion = unittest.TestCase()
    case = CaseInput(dataset="imagechd", case_key="no-file-access", patient_key="no-file-access", split="test",
        image=Path("not-opened-CT.nii.gz"), mask=Path("not-opened-label.nii.gz"), mask_source="ground_truth")
    with assertion.assertRaises(PermissionError):
        require_ct_only(case)
    with assertion.assertRaises(PermissionError):
        ViewingSession(case, BackendConfig(backend_type="codex"), Budget())
    with assertion.assertRaises(PermissionError):
        SlicerConnection("http://127.0.0.1:2016").load_case(case, 1024, Budget())
    with assertion.assertRaises(PermissionError):
        tool_schemas(True, ct_only=True)
    schemas = {row["function"]["name"]: row["function"]["parameters"] for row in tool_schemas(ct_only=True)}
    assert len(schemas) == 5
    assert "center_vox" in schemas["check_connection"]["required"]
    assert "center_vox" in schemas["check_vessel"]["required"]
    assert schemas["view_slice"]["properties"]["target"]["type"] == "integer"
    assert schemas["view_slice"]["properties"]["overlay"]["default"] is False
    for name in ("view_slice", "check_connection", "check_vessel"):
        assert schemas[name]["properties"]["plane"]["enum"] == ["axial", "coronal", "sagittal"]
    connection = argument_model("check_connection", ct_only=True)
    params = {"struct_a": "AO", "struct_b": "PA", "center_vox": [1, 2, 3]}
    assert connection.model_validate({**params, "radius_vox": 160}).radius_vox == 160
    with assertion.assertRaises(ValidationError):
        connection.model_validate({**params, "radius_vox": 0})
    with assertion.assertRaises(ValidationError):
        connection.model_validate({**params, "plane": "unrecognized_plane"})
    from chd_viewing_agent.ct_only import crop_selection
    shape = (512, 512, 221)
    for radius in (1, 128, 160, 1024):
        slices = crop_selection(shape, 2, 110, (256, 256, 110), radius)
        assert slices[2] == 110
        assert all(0 <= slices[i].start < slices[i].stop <= shape[i] for i in (0, 1))
    assert crop_selection(shape, 2, 110, (256, 256, 110), 160)[0] == slice(96, 417)
    assert crop_selection(shape, 2, 110, (256, 256, 110), 1024)[0] == slice(0, 512)
    assert not set(schemas) & {"inspect_interface_contact", "components", "centerline", "render_cpr"}
    parsed = argument_model("check_connection", ct_only=True).model_validate({"struct_a": "AO", "struct_b": "PA", "center_vox": [1, 2, 3]})
    assert parsed.center_vox == (1, 2, 3)
    if args.config is not None:
        from chd_viewing_agent.datasets import load_cases
        from chd_viewing_agent.contracts import read_config
        from chd_viewing_agent.input_guard import audit_open, install_input_guard

        config = read_config(args.config)
        allowed = load_cases(config.cases, config.groups)[0]
        install_input_guard(allowed, config.backend.codex_workspace)
        audit_open("open", (str(allowed.image), "r", 0))
        for forbidden in ("blocked-label.nii.gz", "blocked-label.bin", "other-scan.nii.gz", "truth.local.json", "answers/derived.csv"):
            with assertion.assertRaises(PermissionError):
                Path(forbidden).read_bytes()
        with assertion.assertRaises(PermissionError):
            audit_open("open", (str(allowed.image), "wb", 0))
    print(json.dumps({"status": "passed", "schemas": len(schemas), "label_input_rejected_before_io": True,
        "expert_bypass_rejected": True, "read_guard_checks": 5 if args.config else 0,
        "clinical_cases": 0, "model_calls": 0, "files_written": 0,
        "elapsed_sec": round(time.monotonic()-started, 3)}))


if __name__ == "__main__":
    main()
