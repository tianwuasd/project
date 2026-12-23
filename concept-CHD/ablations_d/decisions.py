# 2026-12-23 先心代码助手3。D1/D2-22～25，仅消费内存中的基线分数并返回聚合评价。
from math import fsum

import numpy as np
import torch
from scipy.special import expit, logsumexp
from sklearn.metrics import average_precision_score

from e3metrics import GROUPS, _counts, _metrics


METRICS = ("sensitivity", "specificity", "accuracy", "auc", "f1")
MIN_FIT_CLASS = 5


def _array(value, name):
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu":
            raise ValueError(f"{name} 须为 CPU 张量")
        value = value.detach().double().numpy()
    value = np.asarray(value, dtype=np.float64)
    if not np.isfinite(value).all():
        raise ValueError(f"{name} 存在非有限值")
    return value


def _inputs(data, val_q, test_q, smoke):
    if not isinstance(smoke, bool):
        raise TypeError("smoke 须为布尔值")
    names = data["diseases"]
    expected = {name for group in GROUPS for name in group} | {"DAA"}
    if len(names) != 21 or len(set(names)) != 21 or set(names) != expected:
        raise ValueError("疾病轴须为原二十病种加 DAA")
    columns = {name: j for j, name in enumerate(names)}
    splits = data["splits"]
    if len(splits) != (1 if smoke else 3):
        raise ValueError("正式输入须含训练、验证、预测三折；短测仅含两条训练样本")
    batches = (splits[0], splits[0]) if smoke else splits[1:]
    results = []
    for role, batch, q in zip(("validation", "test"), batches, (val_q, test_q), strict=True):
        logits = _array(q, role + " logits")
        y = _array(batch["y"], role + " y")
        weight = _array(batch["y_weight"], role + " y_weight")
        if logits.ndim != 2 or not len(logits) or logits.shape != y.shape or y.shape != weight.shape or y.shape[1] != 21:
            raise ValueError("每折须为同形、非空的 N×21 分数、标签和疾病权重")
        if not np.isin(y, (0, 1)).all() or (weight < 0).any() or (weight[:, columns["DAA"]] != 0).any():
            raise ValueError("标签须为二元值，权重非负，DAA 无监督资格")
        results.append((logits, y.astype(bool), weight.any(axis=1)))
    if smoke and (len(results[0][0]) != 2 or not np.array_equal(results[0][0], results[1][0])):
        raise ValueError("短测两处须传入相同两条训练样本的相同分数")
    return columns, results


def _groups(logits, y, columns):
    values = []
    for number, names in enumerate(GROUPS, 1):
        js = [columns[name] for name in names]
        z, truth = logits[:, js], y[:, js]
        lse = logsumexp(z, axis=1)
        p = np.exp(z - np.logaddexp.reduce(np.column_stack((z, np.zeros(len(z)))), axis=1)[:, None])
        values.append(dict(
            group=f"G{number}", names=names, truth=truth,
            score=expit(lse), adjusted_score=expit(lse - np.log(len(names))), p=p,
            order=np.argsort(-z, axis=1, kind="stable"), k=2 if number in (3, 4) else 1,
        ))
    return values


def _selection(group, arm, threshold=.5, second_threshold=.5):
    score = group["adjusted_score"] if arm == "25" else group["score"]
    gate = score >= threshold
    selected = np.zeros_like(group["truth"])
    k = 1 if arm in ("22", "23") else group["k"]
    selected[np.arange(len(score))[:, None], group["order"][:, :k]] = gate[:, None]
    if arm == "23" and group["k"] == 2:
        second = group["order"][:, 1]
        selected[np.arange(len(score)), second] = gate & (group["p"][np.arange(len(score)), second] >= second_threshold)
    return score, gate, selected


def _fraction(a, b):
    return float(a / b) if b else None


def _fit(scores, positive, hit, *, enabled):
    # 门槛候选与目标只依赖验证折；阳性不足或仅单类时明确保留固定门槛。
    n, pos = len(scores), int(positive.sum())
    info = dict(n=n, positive=pos, negative=n - pos, minimum_per_class=MIN_FIT_CLASS,
                threshold=.5, fitted=False, candidates=0, tie_break="closest_to_0.5_then_higher")
    if not enabled:
        info["reason"] = "smoke_training_rows_no_threshold_fit"
        return info
    if min(pos, n - pos) < MIN_FIT_CLASS:
        info["reason"] = "insufficient_validation_positive_or_negative"
        return info
    candidates = np.unique(np.concatenate((scores, np.array([0., .5, 1.]))))
    chosen = None
    for threshold in candidates:
        gate = scores >= threshold
        tp = int((gate & hit).sum())
        fp = int((gate & ~positive).sum())
        fn = pos - tp
        value = _fraction(2 * tp, 2 * tp + fp + fn)
        key = (value, -abs(float(threshold) - .5), float(threshold))
        if chosen is None or key > chosen[0]:
            chosen = (key, float(threshold))
    info.update(threshold=chosen[1], fitted=True, candidates=len(candidates),
                validation_f1=chosen[0][0], reason="validation_only")
    return info


def _thresholds(groups, smoke):
    second_scores, second_truth = [], []
    per_group = {}
    for group in groups:
        truth = group["truth"]
        rows = np.arange(len(truth))
        top = group["order"][:, :group["k"]]
        hit = np.take_along_axis(truth, top, axis=1).any(1)
        info = _fit(group["score"], truth.any(1), hit, enabled=not smoke)
        info["objective"] = "group_any_correct_subtype_f1"
        info["members"] = list(group["names"])
        per_group[group["group"]] = info
        if group["k"] == 2:
            gate = group["score"] >= .5
            j = group["order"][:, 1]
            second_scores.append(group["p"][rows, j][gate])
            second_truth.append(truth[rows, j][gate])
    scores, truth = np.concatenate(second_scores), np.concatenate(second_truth)
    second = _fit(scores, truth, truth, enabled=not smoke)
    second.update(objective="pooled_second_rank_label_f1", groups=["G3", "G4"],
                  score="softmax_with_none_class", eligibility="group_existence_at_least_0.5")
    return second, per_group


def _macro(rows):
    means, counts = {}, {}
    for name in METRICS:
        available = [row[name] for row in rows if row[name] is not None]
        counts[name] = len(available)
        means[name] = _fraction(fsum(available), len(available))
    return means, counts


def _score(groups, selections, use):
    per_group, per_label, total = {}, {}, {}
    truths, scores = [], []
    for group, (score, gate, selected) in zip(groups, selections, strict=True):
        truth, score, gate, selected = group["truth"][use], score[use], gate[use], selected[use]
        positive, multiple = truth.any(1), truth.sum(1) > 1
        matched = selected & truth
        hit = matched.any(1)
        wrong = positive & gate & ~hit
        counts = _counts(positive, hit, gate)
        counts.update(wrong_subtype=int(wrong.sum()), multiple_wrong_subtype=int((multiple & wrong).sum()),
                      multiple_included=int(multiple.sum()), multiple_hit=int((multiple & hit).sum()))
        per_group[group["group"]] = _metrics(counts, positive, score)
        for key, value in counts.items():
            total[key] = total.get(key, 0) + value
        truths.append(positive)
        scores.append(score)
        for j, name in enumerate(group["names"]):
            target, probability = truth[:, j], group["p"][use, j]
            row = _metrics(_counts(target, matched[:, j], selected[:, j]), target, probability)
            row.update(group=group["group"], recall=row["sensitivity"],
                       ap=float(average_precision_score(target, probability)) if target.any() else None)
            per_label[name] = row
    macro, valid = _macro(list(per_group.values()))
    label_macro, label_valid = _macro(list(per_label.values()))
    return dict(overall=_metrics(total, np.concatenate(truths), np.concatenate(scores)),
                macro=macro, macro_valid=valid, per_group=per_group, per_label=per_label,
                per_label_macro=label_macro, per_label_macro_valid=label_valid)


def _multiple(groups, selections):
    per_group = {}
    totals = dict(scans_with_multiple_per_group=0, true_labels=0, hit_labels=0,
                  missed_labels=0, false_labels=0, any_hit=0, all_true_selected=0)
    for group, (_, _, selected) in zip(groups, selections, strict=True):
        truth = group["truth"]
        use = truth.sum(1) > 1
        truth, chosen = truth[use], selected[use]
        matched = truth & chosen
        row = dict(scans_with_multiple_per_group=int(use.sum()), true_labels=int(truth.sum()),
                   hit_labels=int(matched.sum()), missed_labels=int((truth & ~chosen).sum()),
                   false_labels=int((~truth & chosen).sum()), any_hit=int(matched.any(1).sum()),
                   all_true_selected=int((~(truth & ~chosen).any(1)).sum()))
        for key in totals:
            totals[key] += row[key]
        row["per_label"] = {
            name: dict(positive=int(truth[:, j].sum()), hit=int(matched[:, j].sum()),
                       miss=int((truth[:, j] & ~chosen[:, j]).sum()),
                       fp=int((~truth[:, j] & chosen[:, j]).sum()),
                       recall=_fraction(int(matched[:, j].sum()), int(truth[:, j].sum())))
            for j, name in enumerate(group["names"])
        }
        per_group[group["group"]] = row
    totals["label_recall"] = _fraction(totals["hit_labels"], totals["true_labels"])
    return dict(overall=totals, per_group=per_group, unit="scan_group_with_at_least_two_positive_labels")


def _changes(groups, selections, defaults):
    totals, per_group, per_label = {}, {}, {}
    for group, (_, gate, chosen), (_, base_gate, base) in zip(groups, selections, defaults, strict=True):
        truth = group["truth"]
        positive = truth.any(1)
        hit, old_hit = (truth & chosen).any(1), (truth & base).any(1)
        added, removed = chosen & ~base, base & ~chosen
        row = dict(added_group_hits=int((hit & ~old_hit).sum()), removed_group_hits=int((old_hit & ~hit).sum()),
                   added_negative_group_alarms=int((~positive & gate & ~base_gate).sum()),
                   removed_negative_group_alarms=int((~positive & base_gate & ~gate).sum()),
                   added_true_labels=int((added & truth).sum()), removed_true_labels=int((removed & truth).sum()),
                   added_false_labels=int((added & ~truth).sum()), removed_false_labels=int((removed & ~truth).sum()),
                   changed_scan_groups=int((chosen != base).any(1).sum()))
        for key, value in row.items():
            totals[key] = totals.get(key, 0) + value
        per_group[group["group"]] = row
        for j, name in enumerate(group["names"]):
            per_label[name] = dict(added_hits=int((added[:, j] & truth[:, j]).sum()),
                                   removed_hits=int((removed[:, j] & truth[:, j]).sum()),
                                   added_false_positives=int((added[:, j] & ~truth[:, j]).sum()),
                                   removed_false_positives=int((removed[:, j] & ~truth[:, j]).sum()))
    return dict(overall=totals, per_group=per_group, per_label=per_label,
                reference="existence_0.5_G3_G4_top2_other_top1")


def _seconds(groups, selections):
    result = {}
    for group, (_, _, selected) in zip(groups, selections, strict=True):
        if group["k"] != 2:
            continue
        truth = group["truth"]
        rows, second = np.arange(len(truth)), group["order"][:, 1]
        chosen = selected[rows, second]
        first_only = selected.copy()
        first_only[rows, second] = False
        first_hit = (first_only & truth).any(1)
        row = dict(selected=int(chosen.sum()), true_labels=int((chosen & truth[rows, second]).sum()),
                   false_labels=int((chosen & ~truth[rows, second]).sum()),
                   additional_group_hits=int(((selected & truth).any(1) & ~first_hit).sum()),
                   multiple_positive_true_labels=int((chosen & truth[rows, second] & (truth.sum(1) > 1)).sum()))
        result[group["group"]] = row
    return result


def evaluate(data, val_q, test_q, smoke=False):
    columns, arrays = _inputs(data, val_q, test_q, smoke)
    groups = [_groups(q, y, columns) for q, y, _ in arrays]
    second, gates = _thresholds(groups[0], smoke)
    rules = {
        "22": dict(existence="sigmoid_logsumexp", threshold=.5, topk="all_groups_top1"),
        "23": dict(existence="sigmoid_logsumexp", threshold=.5, topk="top1_plus_validated_second", second=second),
        "24": dict(existence="sigmoid_logsumexp", threshold="per_group_validation_f1", groups=gates,
                   topk="G3_G4_top2_other_top1"),
        "25": dict(existence="sigmoid_logsumexp_minus_log_group_size", threshold=.5,
                   topk="G3_G4_top2_other_top1", ranking="unchanged"),
    }
    results = {}
    for arm, rule in rules.items():
        result = dict(rule=rule, smoke=smoke, threshold_source="fixed_in_smoke" if smoke else "validation_only",
                      threshold_fit_uses_test=False, independent_test=False,
                      metric_unit="scan_group", auc_missing="None_when_positive_or_negative_absent",
                      label_auc_score="original_with_none_softmax_probability",
                      group_order={f"G{i}": list(names) for i, names in enumerate(GROUPS, 1)})
        for role, gs, (_, _, old_use) in zip(("validation", "test"), groups, arrays, strict=True):
            selections = [_selection(g, arm,
                                     gates[g["group"]]["threshold"] if arm == "24" else .5,
                                     second["threshold"]) for g in gs]
            defaults = [_selection(g, "default") for g in gs]
            use = np.ones(len(gs[0]["truth"]), dtype=bool)
            full = _score(gs, selections, use)
            default = _score(gs, defaults, use)
            result[role] = dict(
                source_role="training_smoke" if smoke else role,
                full_any=full, old_any=_score(gs, selections, old_use), xu_per_label=full["per_label"],
                default_reference=dict(overall=default["overall"], macro=default["macro"],
                                       macro_valid=default["macro_valid"]),
                relative_default=_changes(gs, selections, defaults),
                same_group_multiple_positive=_multiple(gs, selections), second_rank=_seconds(gs, selections),
            )
        results[arm] = result
    return results
