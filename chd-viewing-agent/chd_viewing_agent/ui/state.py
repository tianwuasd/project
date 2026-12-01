# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 不可变界面快照与私有人工复核
from dataclasses import dataclass, field
from threading import RLock
from types import MappingProxyType


def freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({key: freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(freeze(item) for item in value)
    return value


@dataclass(frozen=True)
class CaseSessionState:
    case_key: str = ""
    phase: str = "尚未载入"
    tool_calls: int = 0
    model_calls: int = 0
    calibration: object = field(default_factory=lambda: freeze({}))
    evidence: tuple = ()
    diagnoses: tuple = ()
    unevaluable: tuple = ()
    diagnosis_source: str = "未提供"


@dataclass(frozen=True)
class ReadingBatchState:
    phase: str = "排队"
    current: int = 0
    cases: tuple = ()
    model_calls: int = 0
    views: int = 0
    elapsed_sec: float = 0
    sampled_rss: int = 0


@dataclass(frozen=True)
class ReviewAnnotation:
    case_key: str
    evidence_id: str
    view_hash: str | None
    source_voxel: tuple | None
    conclusion: str
    notes: str


class SessionState:
    def __init__(self):
        self.lock = RLock()
        self.snapshot = CaseSessionState()
        self.entries, self.images, self.annotations = {}, {}, []

    def update(self, payload, case_key=""):
        with self.lock:
            for row in payload.get("evidence_ledger", [payload["evidence"]] if "evidence" in payload else []):
                self.entries[row["evidence_id"]] = row
            result = payload.get("result", payload)
            final = payload.get("final_report") or result.get("final_report") or {}
            calibration = result.get("metrics", {}).get("geometry", {}).get("data_calibration_summary", result.get("data_calibration_summary", payload.get("inventory", {}).get("data_calibration_summary", {})))
            self.snapshot = CaseSessionState(case_key or self.snapshot.case_key, payload.get("status", "工具完成"),
                payload.get("tool_calls_used", len(self.entries)), payload.get("usage", {}).get("model_requests", 0),
                freeze(calibration or dict(self.snapshot.calibration)), tuple(freeze(row) for row in self.entries.values()),
                tuple(freeze(row) for row in final["diagnoses"]) if final else self.snapshot.diagnoses,
                tuple(freeze(row) for row in final.get("unevaluable_diseases", [])) if final else self.snapshot.unevaluable,
                final.get("diagnosis_basis", "模型观察") if final else self.snapshot.diagnosis_source)
            return self.snapshot

    def review(self, annotation):
        with self.lock:
            self.annotations.append(annotation)


def source_point(entry):
    result = entry.get("result", entry)
    point = result.get("key_slices_xyz") or result.get("center_vox")
    if point is None:
        return None
    origin = result.get("metrics", {}).get("geometry", {}).get("voxel_origin_in_source", result.get("voxel_origin_in_source", [0, 0, 0]))
    return tuple(float(a) + float(b) for a, b in zip(point, origin))


def calibration_text(payload):
    result = payload.get("result", payload.get("inventory", payload))
    c = result.get("data_calibration_summary", result.get("calibration", {}))
    orientation = "患者方向已核实" if c.get("patient_orientation_verified") else "患者方向未核实"
    if c.get("orientation_status") == "imagechd_dataset_convention":
        orientation = "方向按CHD-Bench ImageCHD约定校正"
    spacing = c.get("spacing_mm", result.get("spacing_mm"))
    return f"空间 {result.get('coordinate_system', 'voxel')} · 间距 {spacing} · {orientation} · 强度 {c.get('intensity_mode', '未载入')} · 窗 {c.get('window', '—')}"
