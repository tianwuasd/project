# 2026-12-23 先心代码助手1-2。D2-50 的三种决策对照，仅消费内存中的分数。
from fractions import Fraction

import numpy as np
from scipy.special import logsumexp

from ablations_d import decisions as rules
from e3metrics import GROUPS, _diseases


TAUS = (0., .15, .30, .45, .60)
W = .45


def _priors(train, columns):
    y = rules._array(train["y"], "训练标签")
    w = rules._array(train["patient_weight"], "训练患者权重")
    if (y.shape != (len(w), 21) or w.ndim != 1 or not np.isin(y, (0, 1)).all()
            or (w <= 0).any()):
        raise ValueError("训练标签或患者权重无效")
    priors, report = {}, {}
    for i, names in enumerate(GROUPS[:4], 1):
        t = y[:, [columns[name] for name in names]]
        mass = (w[:, None] * t / t.sum(1, keepdims=True).clip(min=1)).sum(0)
        prob = (mass + 1.) / (mass.sum() + len(names))
        priors[f"G{i}"] = np.log(prob)
        report[f"G{i}"] = dict(names=list(names), weighted_mass=mass.tolist(), prior=prob.tolist())
    return priors, report


def _choose(groups, logits, columns, priors, smoke):
    chosen, diagnostics = {}, {}
    for g in groups[:4]:
        key, names, truth = g["group"], g["names"], g["truth"]
        support = truth.sum(0).tolist()
        info = diagnostics[key] = dict(names=list(names), positives=support, curve=[])
        chosen[key] = 0.
        if smoke or min(support) < 5:
            info["reason"] = "smoke_no_selection" if smoke else "subtype_positive_below_5"
            continue
        z = logits[:, [columns[name] for name in names]]
        best = None
        for tau in TAUS:
            order = np.argsort(-(z - tau * priors[key]), axis=1, kind="stable")
            _, _, selected = rules._selection(dict(g, order=order), "default")
            tp = (selected & truth).sum(0)
            den = selected.sum(0) + truth.sum(0)
            # 用分数精确判平，候选递增，平分保留较小的 tau。
            macro = sum(Fraction(2 * int(t), int(d)) for t, d in zip(tp, den)) / len(names)
            info["curve"].append(dict(tau=tau, label_macro_f1=float(macro)))
            if best is None or macro > best:
                best, chosen[key] = macro, tau
        info["reason"] = "validation_label_macro_f1"
    return chosen, diagnostics


def _transform(logits, truth, columns, original, priors, offsets, taus):
    z = logits.copy()
    ranks = {}
    for i, g in enumerate(original):
        key = g["group"]
        js = [columns[name] for name in g["names"]]
        if taus is None:
            z[:, js] -= offsets[i]
        elif taus.get(key, 0.) != 0:
            before = logits[:, js]
            shift = before - taus[key] * priors[key]
            ranks[key] = np.argsort(-shift, axis=1, kind="stable")
            z[:, js] = shift + (logsumexp(before, axis=1) - logsumexp(shift, axis=1))[:, None]
    groups = rules._groups(z, truth, columns)
    for g, old in zip(groups, original, strict=True):
        if taus is None:
            # 组内同减一个常数，保留并列顺序。
            g["order"] = old["order"]
        else:
            if not np.allclose(g["score"], old["score"], atol=1.e-12, rtol=0):
                raise ValueError("亚型调整改变了组存在概率")
            # 避免 LSE 舍入将恰好等于 0.5 的样本跨门槛，或改变组间 AUC 的并列。
            g["score"] = old["score"]
            g["order"] = ranks.get(g["group"], old["order"])
    return groups


def adjust(data, net, val_q, test_q, smoke=False, *, w=W):
    """67 去组正负权偏移，68 固定亚型修正，69 仅在验证集选择各组修正量。"""
    columns, arrays = rules._inputs(data, val_q, test_q, smoke)
    if not smoke and tuple(len(x[0]) for x in arrays) != (128, 456):
        raise ValueError("正式评价要求完整验证和预测轴")
    neg = float(net.cfg["neg"])
    positive = rules._array(net.pos_factor, "组阳性权重")
    axes = [[columns[name] for name in names] for names in GROUPS]
    if (net.spec.get("arm") != "D2-50" or net.code != 28 or net.group_js != axes
            or neg != .4 or positive.shape != (12,) or (positive <= 0).any()):
        raise ValueError("需要原 D2-50 的十二组顺序与有效阴性权重 0.4")
    if not np.isfinite(w) or w < 0:
        raise ValueError("固定亚型修正系数必须有限非负")
    offsets = np.log(positive / neg)
    priors, source = _priors(data["splits"][0], columns)
    val_z, val_y, _ = arrays[0]
    selected, curve = _choose(rules._groups(val_z, val_y, columns), val_z, columns, priors, smoke)
    fixed = {key: float(w) for key in priors}
    common = dict(parent="D2-50", threshold=.5, top2=["G3", "G4"], top_other=1,
                  multiple="any", smoke=smoke, new_fits=0, negative=neg)
    result = {
        "67": dict(**common, positive=positive.tolist(), subtract_log_ratio=offsets.tolist(),
                   policy="只扣组阳性权重相对阴性权重的偏移，保留亚型重权影响"),
        "68": dict(**common, tau=fixed, training_prior=source, smoothing=1., preserve_gate=True),
        "69": dict(**common, tau=selected, training_prior=source, smoothing=1., preserve_gate=True,
                   candidates=list(TAUS), validation_curve=curve, minimum_positive=5,
                   tie_break="smaller_tau", selection="disabled" if smoke else "validation_only"),
    }
    for role, (z, y, old) in zip(("validation", "test"), arrays, strict=True):
        original = rules._groups(z, y, columns)
        defaults = [rules._selection(g, "default") for g in original]
        baseline = _diseases(z, y, columns)
        use = np.ones(len(y), dtype=bool)
        for key, tau in (("67", None), ("68", fixed), ("69", selected)):
            groups = _transform(z, y, columns, original, priors, offsets, tau)
            predictions = [rules._selection(g, "default") for g in groups]
            full = rules._score(groups, predictions, use)
            changes = rules._changes(groups, predictions, defaults)
            diff = changes["overall"]
            if (full["overall"]["hit"] - baseline["overall"]["hit"]
                    != diff["added_group_hits"] - diff["removed_group_hits"]):
                raise ValueError("病组命中变化与基线不一致")
            if tau is not None and any(not np.array_equal(a[1], b[1])
                                       for a, b in zip(predictions, defaults, strict=True)):
                raise ValueError("亚型修正改变了组门控")
            row = dict(full_any=full, relative_default=changes)
            if old.any():
                row["old_any"] = rules._score(groups, predictions, old)
            if key == "67":
                row["baseline"] = dict(full_any=baseline)
            result[key][role] = row
    return result
