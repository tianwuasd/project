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


class MetadataInput(Contract):
    spacing_excel: Path | None = None
    excel_layout: Literal["imagechd", "dicom2nii"] = "imagechd"
    metadata_key: str | None = None
    manifest_spacing_mm: tuple[float, float, float] | None = None
    manifest_provenance: str = ""
    array_axis_to_spacing_axis: tuple[int, int, int] = (0, 1, 2)
    axis_mapping_provenance: str = ""
    hu_provenance: str = ""
    z_spacing_is_estimate: bool = False

    @model_validator(mode="after")
    def metadata_contract(self):
        if sorted(self.array_axis_to_spacing_axis) != [0, 1, 2]:
            raise ValueError("数组轴映射必须为0、1、2的排列")
        if self.spacing_excel is not None and (not self.metadata_key or not self.axis_mapping_provenance.strip()):
            raise ValueError("Excel间距需要明确元数据键及数组轴映射来源")
        if self.manifest_spacing_mm is not None and (any(v <= 0 for v in self.manifest_spacing_mm) or not self.manifest_provenance.strip()):
            raise ValueError("manifest间距需要三个正数及核实来源")
        return self


class CaseInput(Contract):
    dataset: Literal["imagechd", "chd1282"]
    case_key: str = Field(min_length=1)
    patient_key: str = Field(min_length=1)
    split: Literal["train", "validation", "test"]
    image: Path
    mask: Path | None = None
    mask_source: Literal["ground_truth", "prediction", "manual"] | None = None
    geometry: Literal["verified_nifti_ras", "local_mm", "voxel", "imagechd_lps"] = "voxel"
    geometry_provenance: str = "unverified"
    hu_verified: bool = False
    local_spacing_mm: tuple[float, float, float] | None = None
    roi_vox: tuple[tuple[int, int], tuple[int, int], tuple[int, int]] | None = None
    metadata: MetadataInput = MetadataInput()
    coronary_mask: Path | None = None
    coronary_mask_source: Literal["ground_truth", "prediction", "manual"] | None = None
    coronary_labels: dict[str, int] = Field(default_factory=dict)

    @model_validator(mode="after")
    def geometry_contract(self):
        if self.coronary_mask is not None and (self.coronary_mask_source is None or not self.coronary_labels or any(name not in {"LCA", "RCA"} or value <= 0 for name, value in self.coronary_labels.items()) or len(set(self.coronary_labels.values())) != len(self.coronary_labels)):
            raise ValueError("冠脉专项掩膜需要来源及不重复的LCA/RCA正整数标签")
        if self.metadata.spacing_excel is not None and self.metadata.excel_layout != ("imagechd" if self.dataset == "imagechd" else "dicom2nii"):
            raise ValueError("间距表布局与数据集不一致")
        if self.geometry != "voxel" and self.geometry_provenance == "unverified":
            raise ValueError("毫米坐标必须记录核实来源")
        if self.geometry in {"local_mm", "imagechd_lps"} and self.local_spacing_mm is None:
            raise ValueError("本地毫米坐标需要明确间距")
        if self.local_spacing_mm is not None and any(x <= 0 for x in self.local_spacing_mm):
            raise ValueError("间距必须为正数")
        if self.geometry not in {"local_mm", "imagechd_lps"} and self.local_spacing_mm is not None:
            raise ValueError("local_spacing_mm仅用于本地间距或ImageCHD方向修正")
        if self.geometry == "imagechd_lps" and self.dataset != "imagechd":
            raise ValueError("CHD-Bench ImageCHD方向约定仅适用于原始ImageCHD输入")
        if self.roi_vox is not None and any(start < 0 or stop <= start for start, stop in self.roi_vox):
            raise ValueError("局部区域需要三个有效的半开体素区间")
        return self


def require_ct_only(case):
    if case.mask is not None or case.mask_source is not None or case.coronary_mask is not None or case.coronary_mask_source is not None or case.coronary_labels:
        raise PermissionError("推理病例只能提供CT；结构标签、冠脉标签及其路径必须移至独立评价配置")


class Budget(Contract):
    max_tool_calls: int = Field(default=32, ge=1, le=256)
    max_model_calls: int = Field(default=16, ge=1, le=256)
    max_seconds: float = Field(default=300, gt=0)
    ram_gb: float = Field(default=100, gt=0, le=100)
    # 2026-12-01 | GPT-6 / 先心agent项目助手1 | 可显式调整整机保留量，最低5%。
    available_fraction: float = Field(default=0.8, gt=0, le=0.95)
    cache_mb: int = Field(default=64, ge=1, le=2048)
    max_output_tokens: int = Field(default=2048, ge=128, le=32768)
    min_rounds: int = Field(default=2, ge=1, le=64)
    max_rounds: int = Field(default=12, ge=1, le=64)
    no_gain_patience: int = Field(default=2, ge=1, le=16)

    @model_validator(mode="after")
    def rounds_contract(self):
        if self.min_rounds > self.max_rounds:
            raise ValueError("min_rounds不能超过max_rounds")
        return self


class BackendConfig(Contract):
    backend_type: Literal["deterministic", "openai_compat", "anthropic", "gemini", "cli_agent", "codex"] = "deterministic"
    codex_workspace: Path | None = None
    codex_executable: str = "codex"
    base_url: str = "http://127.0.0.1:11434/v1"
    model: str = ""
    api_key_env: str = "CHD_BACKEND_API_KEY"
    cli_command: tuple[str, ...] = ()
    timeout_sec: float = Field(default=60, gt=0, le=300)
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
    segmentation_config_file: Path | None = None


class Judgment(Contract):
    code: str
    state: State
    evidence_ids: tuple[str, ...] = ()
    reason: str
    probability: float | None = Field(default=None, ge=0, le=1)
    anatomical_observation: str = ""
    coverage_complete: bool = False
    landmarks_vox: dict[str, tuple[float, float, float]] = Field(default_factory=dict)
    certainty_level: Literal["high", "medium", "low", "unspecified"] = "unspecified"
    certainty_score: float | None = Field(default=None, ge=0, le=1)
    score_kind: Literal["uncalibrated_model", "uncalibrated_rule"] = "uncalibrated_model"
    subtype_hint: str | None = None
    certainty_rationale: str = ""


def read_config(path: str | Path) -> Config:
    from .config_io import load_config_file

    source = Path(path).resolve(strict=True)
    raw = load_config_file(source)
    config = Config.model_validate(raw)
    return config.model_copy(update={
        "cases": (source.parent / config.cases).resolve(strict=True),
        "groups": (source.parent / config.groups).resolve(strict=True),
        "segmentation_config_file": None if config.segmentation_config_file is None else (source.parent / config.segmentation_config_file).resolve(strict=True),
        "backend": config.backend.model_copy(update={"codex_workspace": None if config.backend.codex_workspace is None else (source.parent / config.backend.codex_workspace).resolve(strict=True)}),
    })
