# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 输入、空间及证据合同
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

DATASET_LABELS = {
    "imagechd": ("background", "LV", "RV", "LA", "RA", "Myo", "AO", "PA"),
    "chd1282": ("background", "LV", "RV", "LA", "RA", "AO", "PA", "Myo", "SVC", "IVC", "PV"),
}
State = Literal["supported", "refuted", "unknown", "unevaluable"]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class RecordMetadata(Contract):
    date: str
    model: str
    identity: str
    topic: str


class CaseInput(Contract):
    dataset: Literal["imagechd", "chd1282"]
    case_key: str = Field(min_length=1)
    patient_key: str = Field(min_length=1)
    split: Literal["train", "validation", "test"]
    image: Path
    mask: Path
    mask_source: Literal["ground_truth", "prediction", "manual"]
    geometry: Literal["verified_nifti_ras", "local_mm", "voxel"] = "voxel"
    geometry_provenance: str = "unverified"
    hu_verified: bool = False
    local_spacing_mm: tuple[float, float, float] | None = None
    roi_vox: tuple[tuple[int, int], tuple[int, int], tuple[int, int]] | None = None

    @model_validator(mode="after")
    def geometry_contract(self):
        if self.geometry != "voxel" and self.geometry_provenance == "unverified":
            raise ValueError("毫米坐标必须记录核实来源")
        if self.geometry == "local_mm" and self.local_spacing_mm is None:
            raise ValueError("本地毫米坐标需要明确间距")
        if self.local_spacing_mm is not None and any(x <= 0 for x in self.local_spacing_mm):
            raise ValueError("间距必须为正数")
        if self.geometry != "local_mm" and self.local_spacing_mm is not None:
            raise ValueError("local_spacing_mm仅用于本地毫米坐标")
        if self.roi_vox is not None and any(start < 0 or stop <= start for start, stop in self.roi_vox):
            raise ValueError("局部区域需要三个有效的半开体素区间")
        return self


class Budget(Contract):
    max_tool_calls: int = Field(default=16, ge=1, le=256)
    max_model_calls: int = Field(default=16, ge=1, le=256)
    max_seconds: float = Field(default=300, gt=0)
    ram_gb: float = Field(default=100, gt=0, le=100)
    available_fraction: float = Field(default=0.8, gt=0, le=0.8)
    cache_mb: int = Field(default=64, ge=1, le=2048)
    max_output_tokens: int = Field(default=2048, ge=128, le=32768)


class BackendConfig(Contract):
    backend_type: Literal["deterministic", "openai_compat", "anthropic", "gemini", "cli_agent"] = "deterministic"
    base_url: str = "http://127.0.0.1:11434/v1"
    model: str = ""
    api_key_env: str = "CHD_BACKEND_API_KEY"
    cli_command: tuple[str, ...] = ()
    timeout_sec: float = Field(default=60, gt=0, le=120)
    max_retries: int = Field(default=1, ge=0, le=2)
    allow_external_data: bool = False
    proxy_url: str | None = None
    input_usd_per_million: float | None = Field(default=None, ge=0)
    output_usd_per_million: float | None = Field(default=None, ge=0)
    gpu_uuid: str | None = None
    gpu_min_free_mb: int = Field(default=0, ge=0)
    cancel_file: Path | None = None


class AgentAction(Contract):
    tool_name: str
    arguments: dict
    call_id: str


class Config(Contract):
    schema_version: Literal[1] = 1
    record: RecordMetadata | None = None
    cases: Path
    groups: Path
    backend: BackendConfig = BackendConfig()
    budget: Budget = Budget()


class Judgment(Contract):
    code: str
    state: State
    evidence_ids: tuple[str, ...] = ()
    reason: str
    probability: float | None = Field(default=None, ge=0, le=1)
    anatomical_observation: str = ""
    coverage_complete: bool = False
    landmarks_vox: dict[str, tuple[float, float, float]] = Field(default_factory=dict)


def read_config(path: str | Path) -> Config:
    import json

    source = Path(path).resolve(strict=True)
    if source.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    else:
        raw = json.loads(source.read_text(encoding="utf-8"))
    config = Config.model_validate(raw)
    return config.model_copy(update={
        "cases": (source.parent / config.cases).resolve(strict=True),
        "groups": (source.parent / config.groups).resolve(strict=True),
    })
