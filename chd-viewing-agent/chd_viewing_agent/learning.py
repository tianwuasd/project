# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 冻结训练原型及错题检索
import json
from pathlib import Path

import numpy as np

from .knowledge import SPECS
from .ledger import write_checkpoint, read_checkpoint

FEATURES = ("PA_to_AO_volume_ratio", "LV_to_RV_volume_ratio", "LA_to_RA_volume_ratio")


def feature_vector(report):
    values = report["inventory"]["volume_ratios"]
    return [values.get(name) for name in FEATURES]


class TrainingMemory:
    def __init__(self, payload=None):
        self.payload = payload or {"schema_version": 1, "patients": [], "episodes": [], "prototype_samples": []}

    @classmethod
    def load(cls, path):
        return cls(read_checkpoint(Path(path)))

    def context(self, case, profile, max_lessons=3):
        if case.split != "train" and case.patient_key in self.payload["patients"]:
            raise ValueError("留出病例患者已出现在训练记忆中")
        query = np.asarray([profile["volume_ratios"].get(k) if profile["volume_ratios"].get(k) is not None else np.nan for k in FEATURES])
        ranked = []
        for episode in self.payload["episodes"]:
            if episode["patient_key"] == case.patient_key or episode["dataset"] != case.dataset or episode["mask_source"] != case.mask_source:
                continue
            vector = np.asarray([np.nan if v is None else v for v in episode["features"]])
            valid = np.isfinite(query) & np.isfinite(vector)
            if valid.any():
                distance = float(np.mean(np.abs(query[valid] - vector[valid]) / (1 + np.abs(vector[valid]))))
                ranked.append((distance, episode["code"], episode["lesson"]))
        prototypes = {}
        for code in SPECS:
            samples = [row["features"] for row in self.payload["prototype_samples"]
                       if row["dataset"] == case.dataset and row["mask_source"] == case.mask_source and row["patient_key"] != case.patient_key and code in row["codes"]]
            if samples:
                means = [float(np.mean([row[i] for row in samples if row[i] is not None])) if any(row[i] is not None for row in samples) else None for i in range(len(FEATURES))]
                prototypes[code] = {"sample_count": len(samples), "mean_features": means}
        return {"features": list(FEATURES), "prototypes": prototypes,
                "reminders": [{"distance": d, "code": code, "lesson": text} for d, code, text in sorted(ranked)[:max_lessons]]}

    def learn(self, case, report, truth_codes):
        if case.split != "train" or report["split"] != "train":
            raise PermissionError("原型与错题记忆只允许写入冻结训练集")
        if report["status"] != "completed":
            raise ValueError("仅允许使用完整提交后的训练样本")
        if report["case_fingerprint"] in {r["fingerprint"] for r in self.payload["prototype_samples"]}:
            raise ValueError("训练样本已经写入，拒绝重复更新")
        features = feature_vector(report)
        sample = {"fingerprint": report["case_fingerprint"], "patient_key": case.patient_key, "dataset": case.dataset,
                  "mask_source": case.mask_source, "features": features, "codes": sorted(truth_codes)}
        self.payload["prototype_samples"].append(sample)
        self.payload["patients"] = sorted(set(self.payload["patients"]) | {case.patient_key})
        for judgment in report["submission"]["judgments"]:
            code, state = judgment["code"], judgment["state"]
            if (state == "supported") == (code in truth_codes) and state in {"supported", "refuted"}:
                continue
            error = "coverage_gap" if state == "unevaluable" else "missed_inspection" if state == "unknown" else "interpretation_error"
            self.payload["episodes"].append({"patient_key": case.patient_key, "dataset": case.dataset, "mask_source": case.mask_source, "features": features,
                "code": code, "error_type": error, "lesson": f"优先核查{SPECS[code][1]}；保持原图证据与范围记录"})

    def save(self, path):
        write_checkpoint(Path(path), self.payload)

    def validate_groups(self, groups_path):
        groups = json.loads(Path(groups_path).read_text(encoding="utf-8"))["patients"]
        if any(groups.get(patient) != "train" for patient in self.payload["patients"]):
            raise ValueError("记忆来源患者不属于当前冻结训练划分")


def static_feature_baseline(memory, case, profile):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    from .knowledge import baseline_judgments

    samples = [row for row in memory.payload["prototype_samples"] if row["dataset"] == case.dataset
               and row["mask_source"] == case.mask_source and row["patient_key"] != case.patient_key]
    query = [[np.nan if profile["volume_ratios"].get(key) is None else profile["volume_ratios"][key] for key in FEATURES]]
    judgments = baseline_judgments(case.dataset, {k for k, v in profile["structures"].items() if v["present"]})
    if not samples:
        return {"classifier": "logistic_regression", "trained_samples": 0, "judgments": judgments, "scores": {}}
    x = [[np.nan if v is None else v for v in row["features"]] for row in samples]
    scores = {}
    for code in SPECS:
        y = [int(code in row["codes"]) for row in samples]
        if len(set(y)) < 2:
            scores[code] = None
            continue
        classifier = make_pipeline(SimpleImputer(keep_empty_features=True), LogisticRegression(random_state=0, max_iter=1000))
        classifier.fit(x, y)
        scores[code] = float(classifier.predict_proba(query)[0, 1])
    return {"classifier": "logistic_regression", "trained_samples": len(samples), "judgments": judgments,
            "scores": scores, "scope": "统计特征分类得分；缺少原图核查的疾病状态保留unknown/unevaluable"}
