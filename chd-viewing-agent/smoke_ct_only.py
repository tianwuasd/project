# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 经单独许可的CT局部隔离复核；不执行模型或诊断
import argparse
import base64
import gc
import io
import json
from pathlib import Path
import sys
import time

import nibabel as nib
import numpy as np
from PIL import Image
import psutil

from chd_viewing_agent.cli import select_case
from chd_viewing_agent.contracts import AgentAction, BackendConfig, Budget, read_config
from chd_viewing_agent.runtime import ViewingSession
from chd_viewing_agent.toolbox import image_records, without_images


def main():
    parser = argparse.ArgumentParser(description="需要本批单独许可：仅1例CT中央ROI，5次观察，零模型/标签/输出文件")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--case-id", required=True)
    args = parser.parse_args()
    reads = set()

    def audit(event, values):
        if event == "open" and isinstance(values[0], (str, bytes)):
            path = str(values[0]).lower()
            if "_label.nii" in path or path.endswith(".xlsx") or "answers.original" in path or "truth.canonical" in path or "operator-map" in path:
                raise PermissionError("本次CT检查禁止打开标签或答案")
            if ".nii" in path:
                reads.add(str(Path(path).resolve()).lower())

    sys.addaudithook(audit)
    started = time.monotonic()
    config = read_config(args.config)
    original = select_case(config, "imagechd", args.case_id)
    shape = nib.load(original.image).shape
    begin = [max(0, (int(size)-width)//2) for size, width in zip(shape, (128, 128, 32))]
    roi = tuple((start, min(int(size), start+width)) for size, start, width in zip(shape, begin, (128, 128, 32)))
    case = original.model_copy(update={"roi_vox": roi})
    session = ViewingSession(case, BackendConfig(backend_type="codex", allow_external_data=False),
        Budget(ram_gb=1, cache_mb=4, max_tool_calls=6, max_seconds=120, no_gain_patience=16), control_mode="host")
    center = tuple((size-1)/2 for size in session.vol.ct.shape)
    first = session.execute(AgentAction(tool_name="check_connection", arguments={"struct_a": "AO", "struct_b": "PA", "center_vox": center}, call_id="connection"))
    repeated = session.execute(AgentAction(tool_name="check_connection", arguments={"struct_a": "PA", "struct_b": "AO", "center_vox": center}, call_id="cached_connection"))
    vessel = session.execute(AgentAction(tool_name="check_vessel", arguments={"structure": "AO", "center_vox": center}, call_id="vessel"))
    view = session.execute(AgentAction(tool_name="view_slice", arguments={"plane": "axial", "target": 16}, call_id="slice"))
    observations = [session.initial_result, first, repeated, vessel, view]
    assert session.used_calls == 5 and session.backend.request_count == 0
    assert repeated["evidence"]["cache_hit"]
    assert first["result"]["images"] == repeated["result"]["images"]
    assert not hasattr(session.vol, "label") and not session.vol.names
    assert session.vol.profile()["structures"] == {}
    image_count = 0
    for result in observations:
        for record in image_records(result):
            assert record["overlay"] is False and record["has_mask_panels"] is False
            with Image.open(io.BytesIO(base64.b64decode(record["image_base64"]))) as image:
                assert image.mode == "L"
            image_count += 1
    assert np.allclose(session.vol.origin, begin)
    if session.vol.matrix is not None:
        assert np.allclose(first["result"]["coords_mm"], session.vol.coordinates(center))
    serialized = json.dumps(without_images(session.ledger.entries))
    for forbidden in ("contact_area_mm2", "volume_ml", "centroid_vox", "volume_ratios", "touches_scan_boundary"):
        assert forbidden not in serialized
    assert reads == {str(original.image.resolve()).lower()}, sorted(reads)
    result = {"status": "passed", "case_count": 1, "roi_shape": list(session.vol.ct.shape), "source_voxel_origin": begin,
        "observations": session.used_calls, "actual_image_records_checked": image_count, "label_reads": 0,
        "diagnosis_truth_reads": 0, "nifti_files_read": len(reads), "model_calls": 0, "clinical_diagnosis_generated": False,
        "cache_hit": True, "all_images_grayscale": True, "elapsed_sec": round(time.monotonic()-started, 3),
        "sampled_peak_rss_bytes": max(session.vol.resources.peak_rss, psutil.Process().memory_info().rss),
        "temporary_files": 0, "gpu_used": False}
    del session, observations, first, repeated, vessel, view
    gc.collect()
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
