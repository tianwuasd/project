# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 独立分割配置与数据集提示词合同
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from .config_io import load_config_file
from .contracts import Contract, DATASET_LABELS

PROMPTS = {"LV": "left ventricle blood pool", "RV": "right ventricle blood pool", "LA": "left atrium",
    "RA": "right atrium", "Myo": "left ventricular myocardium", "AO": "aorta", "PA": "pulmonary artery and branches",
    "SVC": "superior vena cava", "IVC": "inferior vena cava", "PV": "pulmonary veins"}


class VoxTellSettings(Contract):
    python: Path
    source_root: Path
    weights_dir: Path
    embedding_bank: Path
    pad_mm: float = Field(default=10., ge=0, le=100)
    min_free_vram_mb: int = Field(default=4500, gt=0)
    timeout_sec: float = Field(default=300, gt=0)
    max_calls: int = Field(default=1, ge=1, le=8)


class MedSAMSettings(Contract):
    python: Path
    adapter_root: Path
    official_root: Path
    official_config: Path
    bpe_path: Path
    checkpoint: Path
    lora_weights: Path | None = None
    min_free_vram_mb: int = Field(default=4500, gt=0)
    timeout_sec: float = Field(default=300, gt=0)
    detection_threshold: float = Field(default=.5, gt=0, lt=1)
    precision: Literal["bf16", "fp32"] = "bf16"
    max_initial_calls: int = Field(default=1, ge=1, le=8)


class FusionSettings(Contract):
    policy: Literal["medsam3_guided_with_voxtell_prior"] = "medsam3_guided_with_voxtell_prior"
    low_agreement_dice_threshold: float = Field(default=.65, ge=0, le=1)
    save_individual_masks: bool = False


class RefinementSettings(Contract):
    enabled: bool = True
    max_iters: int = Field(default=3, ge=0, le=3)
    max_defect_slices_per_iter: int = Field(default=10, ge=1, le=12)
    slice_dice_threshold: float = Field(default=.70, ge=0, le=1)
    neighbor_area_jump_ratio: float = Field(default=.40, gt=0, le=1)
    box_adjust_step_mm: float = Field(default=6., gt=0, le=50)
    require_non_degradation_gate: Literal[True] = True


class SegmentationConfig(Contract):
    enabled: bool = True
    dataset_prompt_profiles: dict[str, dict[str, str]] = Field(default_factory=lambda: {
        key: {name: PROMPTS[name] for name in names[1:]} for key, names in DATASET_LABELS.items()})
    voxtell: VoxTellSettings
    medsam3: MedSAMSettings
    fusion: FusionSettings = FusionSettings()
    iterative_refinement: RefinementSettings = RefinementSettings()
    output_dir: Path | None = None
    temp_root: Path | None = None
    gpu_index: int = Field(default=0, ge=0)
    total_timeout_sec: float = Field(default=1200, gt=0)

    @model_validator(mode="after")
    def profiles(self):
        if set(self.dataset_prompt_profiles) != set(DATASET_LABELS):
            raise ValueError("必须分别定义imagechd和chd1282提示词")
        for dataset, names in DATASET_LABELS.items():
            profile = self.dataset_prompt_profiles[dataset]
            if set(profile) != set(names[1:]) or any(not text.strip() for text in profile.values()):
                raise ValueError(f"{dataset}提示词必须严格覆盖其{len(names)-1}类字典")
        return self


def read_segmentation_config(path):
    source = Path(path).resolve(strict=True)
    config = SegmentationConfig.model_validate(load_config_file(source))
    updates = {}
    for name in ("voxtell", "medsam3"):
        value = getattr(config, name)
        updates[name] = value.model_copy(update={key: (source.parent / item).resolve()
            for key, item in value if isinstance(item, Path)})
    updates.update({key: (source.parent / getattr(config, key)).resolve() for key in ("output_dir", "temp_root") if getattr(config, key) is not None})
    return config.model_copy(update=updates)


def preflight(config):
    for settings in (config.voxtell, config.medsam3):
        for key, value in settings:
            if isinstance(value, Path) and not value.exists():
                raise FileNotFoundError(f"分割依赖缺失：{key}={value}")
            if isinstance(value, Path):
                directory = key in {"source_root", "weights_dir", "adapter_root", "official_root"}
                if directory and not value.is_dir() or not directory and not value.is_file():
                    raise ValueError(f"分割依赖类型不符：{key}")
                if not directory and value.stat().st_size == 0:
                    raise ValueError(f"分割依赖为空：{key}")
    checkpoint = config.voxtell.weights_dir/"fold_0/checkpoint_final.pth"
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise FileNotFoundError("VoxTell权重目录缺少非空fold_0/checkpoint_final.pth")
    for path in (config.output_dir, config.temp_root):
        if path is None:
            raise ValueError("分割需要显式私有output_dir与temp_root")
        public = Path(__file__).resolve().parent.parent
        if path.resolve().is_relative_to(public):
            raise ValueError("临床分割产物必须位于公开源码目录之外")
        if any(part.lower() in {"answers", "truth", "ground_truth", "labels", "masks"} for part in path.parts):
            raise PermissionError("预测输出不能放入人工标签或答案目录")
    if config.output_dir.resolve() == config.temp_root.resolve():
        raise ValueError("保留结果和临时工作目录必须分离")
    return config
