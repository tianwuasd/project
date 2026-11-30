# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 提交后真值与分数据集同预算评价
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from pydantic import Field
from sklearn.metrics import average_precision_score, brier_score_loss

from .contracts import Contract, Judgment
from .knowledge import NON_CT_LABELS, SPECS


class TruthRow(Contract):
    codes: tuple[str, ...]
    non_ct_labels: tuple[str, ...] = ()
    derived_labels: tuple[str, ...] = ()


def declared_judgments(report):
    final = report.get("final_report") or {}
    if final.get("overall_status") not in {"abnormality_detected", "no_abnormality"} or not final.get("diagnoses"):
        return report["submission"]["judgments"]
    positive = {row["code"]: row for row in final["diagnoses"] if row["code"] != "NO_ABNORMALITY"}
    unavailable = {row if isinstance(row, str) else row["code"] for row in final.get("unevaluable_diseases", [])}
    implemented = set(final.get("evaluated_rule_codes", final.get("implemented_rule_codes", SPECS)))
    return [{"code": code, "state": "unevaluable" if code in unavailable else "unknown" if code not in implemented else "supported" if code in positive else "refuted",
        "probability": positive.get(code, {}).get("certainty_score") if code in implemented else None,
        "certainty_level": positive.get(code, {}).get("certainty_level", "unspecified") if code in implemented else "unspecified"} for code in SPECS]


def read_truth_after_submission(path: Path, case, report) -> TruthRow:
    if report["submission"] is None or report["status"] not in {"completed", "budget_exhausted"}:
        raise ValueError("推理提交后才能读取真值")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if set(raw) - {"record"} != {"schema_version", "truth"} or raw["schema_version"] != 1:
        raise ValueError("真值文件需要schema_version=1和truth")
    row = TruthRow.model_validate(raw["truth"][case.dataset + ":" + case.case_key])
    if not set(row.codes) <= SPECS.keys() or not set(row.non_ct_labels) <= NON_CT_LABELS:
        raise ValueError("真值包含未映射病种；请显式规范化，AVSD等派生项单列")
    return row


def metrics(reports_with_truth):
    groups = defaultdict(list)
    for report, truth in reports_with_truth:
        groups[(report["dataset"], report["mask_source"], report["backend"], report["model"])].append((report, truth))
    output = []
    for (dataset, mask_source, backend, model), rows in groups.items():
        terminations = defaultdict(int)
        certainty = defaultdict(lambda: {"count": 0, "correct": 0})
        for report, truth in rows:
            terminations[report.get("termination_reason", "unrecorded")] += 1
            for judgment in declared_judgments(report):
                if judgment["state"] in {"supported", "refuted"}:
                    key = judgment.get("certainty_level", "unspecified")
                    certainty[key]["count"] += 1
                    certainty[key]["correct"] += int((judgment["state"] == "supported") == (judgment["code"] in truth.codes))
        by_disease = {}
        totals = {k: 0 for k in ("tp", "fp", "fn", "tn", "unknown", "unevaluable", "positive_abstentions")}
        for code in SPECS:
            counts = dict.fromkeys(totals, 0)
            scores, labels = [], []
            for report, truth in rows:
                judgment = next(j for j in declared_judgments(report) if j["code"] == code)
                positive = code in truth.codes
                state = judgment["state"]
                if state in {"unknown", "unevaluable"}:
                    counts[state] += 1
                    counts["positive_abstentions"] += int(positive)
                    continue
                predicted = state == "supported"
                counts["tp" if predicted and positive else "fp" if predicted else "fn" if positive else "tn"] += 1
                if judgment.get("probability") is not None:
                    scores.append(judgment["probability"])
                    labels.append(int(positive))
            tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
            precision = tp / (tp + fp) if tp + fp else None
            recall = tp / (tp + fn) if tp + fn else None
            f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
            by_disease[code] = {**counts, "precision_evaluable": precision, "recall_evaluable": recall,
                "f1_evaluable": f1, "recall_all_positives": tp / (tp + fn + counts["positive_abstentions"]) if tp + fn + counts["positive_abstentions"] else None,
                "evaluable_fraction": (counts["tp"] + counts["fp"] + counts["fn"] + counts["tn"]) / len(rows),
                "scored_count": len(scores), "auprc_scored": float(average_precision_score(labels, scores)) if labels and len(set(labels)) == 2 else None,
                "brier_scored": float(brier_score_loss(labels, scores)) if labels else None}
            for key in totals:
                totals[key] += counts[key]
        tp, fp, fn = totals["tp"], totals["fp"], totals["fn"]
        f1s = [v["f1_evaluable"] for v in by_disease.values() if v["f1_evaluable"] is not None]
        output.append({"dataset": dataset, "mask_source": mask_source, "backend": backend, "model": model,
            "case_count": len(rows), "by_disease": by_disease,
            "micro_f1_evaluable": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            "macro_f1_evaluable": float(np.mean(f1s)) if f1s else None,
            "macro_f1_defined_disease_count": len(f1s), "state_counts": totals,
            "elapsed_sec": sum(r["elapsed_sec"] for r, _ in rows),
            "tool_calls": sum(r["tool_calls_used"] for r, _ in rows),
            "termination_reasons": dict(terminations), "certainty_groups": {level: {**counts, "accuracy": counts["correct"] / counts["count"]} for level, counts in certainty.items()},
            "certainty_scores_calibrated": False,
            "prediction_source": "declared_final_diagnoses_if_present",
            "independent_external_test_verified": False})
    return output


def compare_same_budget(named_runs: dict[str, list[dict]]):
    reference = None
    summaries = {}
    for name, reports in named_runs.items():
        if not reports or len({r["case_fingerprint"] for r in reports}) != len(reports):
            raise ValueError("对照需要非空且无重复的病例清单")
        identity = sorted((r["case_fingerprint"], json.dumps(r["budget"], sort_keys=True), r["mask_source"]) for r in reports)
        if reference is None:
            reference = identity
        if identity != reference:
            raise ValueError("对照的病例、掩膜来源或预算不一致")
        summaries[name] = {"cases": len(reports), "tool_calls": sum(r["tool_calls_used"] for r in reports),
                           "seconds": sum(r["elapsed_sec"] for r in reports),
                           "budget_exhausted": sum(r["status"] == "budget_exhausted" for r in reports)}
    return {"cohort_budget_fingerprint": hashlib.sha256(json.dumps(reference).encode()).hexdigest(), "runs": summaries}


def faithfulness_delta(original, perturbed):
    if original["case_fingerprint"] != perturbed["case_fingerprint"] or original["budget"] != perturbed["budget"]:
        raise ValueError("忠实度比较需要同病例同预算")
    left = {j["code"]: j for j in original["submission"]["judgments"]}
    right = {j["code"]: j for j in perturbed["submission"]["judgments"]}
    return {code: {"state_changed": left[code]["state"] != right[code]["state"],
        "probability_drop": left[code]["probability"] - right[code]["probability"] if left[code].get("probability") is not None and right[code].get("probability") is not None else None} for code in SPECS}


def markdown_metrics(summary):
    lines = ["# 分数据集评价", "", "日期：2026-11-29；模型：GPT-6；身份：先心agent项目助手1。", ""]
    for item in summary:
        lines.extend([f"## {item['dataset']} / {item['mask_source']} / {item['backend']}", "",
                      "|病种|可评价F1|unknown|unevaluable|可评价比例|", "|---|---:|---:|---:|---:|"])
        lines.extend(f"|{code}|{row['f1_evaluable']}|{row['unknown']}|{row['unevaluable']}|{row['evaluable_fraction']:.4f}|" for code, row in item["by_disease"].items())
        lines.append("")
    return "\n".join(lines)
