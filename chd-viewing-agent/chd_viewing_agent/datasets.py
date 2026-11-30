# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 无真值病例索引与冻结患者划分
import hashlib
import json
from pathlib import Path

from .contracts import CaseInput


def load_cases(manifest_path: Path, groups_path: Path) -> list[CaseInput]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    groups = json.loads(groups_path.read_text(encoding="utf-8"))
    if set(manifest) - {"record"} != {"schema_version", "cases"} or manifest["schema_version"] != 1:
        raise ValueError("病例清单需要schema_version=1和cases；真值必须独立保存")
    if set(groups) - {"record"} != {"schema_version", "patients"} or groups["schema_version"] != 1:
        raise ValueError("患者划分需要schema_version=1和patients")
    if any(x not in {"train", "validation", "test"} for x in groups["patients"].values()):
        raise ValueError("患者划分无效")
    cases = [CaseInput.model_validate(row) for row in manifest["cases"]]
    keys = [(c.dataset, c.case_key) for c in cases]
    if len(set(keys)) != len(keys):
        raise ValueError("病例键重复")
    result = []
    for case in cases:
        if groups["patients"][case.patient_key] != case.split:
            raise ValueError("病例划分与冻结患者划分不一致")
        metadata = case.metadata
        if metadata.spacing_excel is not None:
            metadata = metadata.model_copy(update={"spacing_excel": (manifest_path.parent / metadata.spacing_excel).resolve(strict=True)})
        result.append(case.model_copy(update={
            "image": (manifest_path.parent / case.image).resolve(strict=True),
            "mask": (manifest_path.parent / case.mask).resolve(strict=True),
            "metadata": metadata,
            "coronary_mask": None if case.coronary_mask is None else (manifest_path.parent / case.coronary_mask).resolve(strict=True),
        }))
    return result


def case_fingerprint(case: CaseInput) -> str:
    paths = [case.image, case.mask]
    if case.coronary_mask is not None:
        paths.append(case.coronary_mask)
    if case.metadata.spacing_excel is not None:
        paths.append(case.metadata.spacing_excel)
    files = [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
    payload = {"case": case.model_dump(mode="json"), "files": files}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
