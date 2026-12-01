# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 零病例、零模型的分割配置与工具合同核对
import json
from pathlib import Path
import time

from pydantic import ValidationError
from unittest import TestCase

from chd_viewing_agent.config_io import loads_config, dumps_config
from chd_viewing_agent.segmentation_config import SegmentationConfig
from chd_viewing_agent.seg_workers.tools import Revision
from chd_viewing_agent.contracts import Budget
from chd_viewing_agent.runtime import require_segmentation_budget
from chd_viewing_agent.toolbox import tool_schemas, argument_model


def main():
    started = time.monotonic()
    raw = json.loads((Path(__file__).parent/"configs/segmentation.example.json").read_text(encoding="utf-8"))
    config = SegmentationConfig.model_validate(raw)
    for suffix in (".json", ".yaml"):
        assert SegmentationConfig.model_validate(loads_config(dumps_config(config.model_dump(mode="json", exclude_none=True), suffix), suffix)) == config
    toml = (Path(__file__).parent/"configs/segmentation.example.toml").read_text(encoding="utf-8")
    assert SegmentationConfig.model_validate(loads_config(toml, ".toml")) == config
    assert len(config.dataset_prompt_profiles["imagechd"]) == 7
    assert len(config.dataset_prompt_profiles["chd1282"]) == 10
    assert config.iterative_refinement.require_non_degradation_gate
    assertion = TestCase()
    for calls in (1, 2):
        with assertion.assertRaises(ValueError):
            require_segmentation_budget(Budget(max_tool_calls=calls))
    require_segmentation_budget(Budget(max_tool_calls=3))
    with assertion.assertRaises(ValidationError):
        SegmentationConfig.model_validate({**raw, "truth": "forbidden"})
    profiles = {**raw["dataset_prompt_profiles"], "imagechd": raw["dataset_prompt_profiles"]["chd1282"]}
    with assertion.assertRaises(ValidationError):
        SegmentationConfig.model_validate({**raw, "dataset_prompt_profiles": profiles})
    with assertion.assertRaises(ValidationError):
        Revision(structure="AO", slice_idx=-1, action="adjust_box")
    schemas = tool_schemas(segmentation_enabled=True)
    assert len(schemas) == 8
    assert len(tool_schemas(ct_only=True)) == 5
    assert len(tool_schemas(ct_only=True, segmentation_enabled=True)) == 8
    assert argument_model("iterate_refine_defects", segmentation_enabled=True).model_validate({"revisions": [
        {"structure": "AO", "slice_idx": 0, "action": "add_points", "pos_points": [[1, 2]], "neg_points": [[3, 4]]}]})
    from chd_viewing_agent.seg_workers.medsam3_worker import grouped_tasks
    tasks = [{"slice_idx": 2, "structure": "AO"}, {"slice_idx": 1, "structure": "PA"}, {"slice_idx": 2, "structure": "PA"}]
    groups = grouped_tasks(tasks)
    assert [z for z, _ in groups] == [1, 2]
    assert [[index for index, _ in rows] for _, rows in groups] == [[1], [0, 2]]
    print(json.dumps({"status": "passed", "formats": 3, "segmentation_tools": 3, "total_tools": 8,
        "clinical_cases": 0, "model_calls": 0, "files_created": 0, "elapsed_sec": time.monotonic()-started}))


if __name__ == "__main__":
    main()
