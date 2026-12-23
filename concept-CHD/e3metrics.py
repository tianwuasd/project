# 2026-12-23 科研助手1-2。A4、B1 共用的 Xu＋3 分组与概念评价。
from math import fsum

import numpy as np
import torch
from scipy.special import expit, logsumexp
from sklearn.metrics import average_precision_score, roc_auc_score

from losses import _columns


# 分数相同时保持组内次序。DAA 无训练阳性，不在本次评价轴内。
GROUPS = (
    ("VSD", "SV"), ("ASD", "SA"), ("ToF", "DORV", "TGA", "TAC", "PuA"),
    ("IAA", "AAH", "CoA"), ("RAA",), ("APVC",), ("DSVC",), ("PS",),
    ("PDA",), ("AVSD",), ("PAS",), ("AAOCA",),
)
_METRICS = ("sensitivity", "specificity", "accuracy", "auc", "f1")
_SPINE = {"M12", "M13", "M14"}
_DISABLED = {"C239", "C242", "C246", "C248"}
_UNSUPPORTED = {"C066", "C135"}


def _ratio(a, b):
    return float(a / b) if b else None


def _metrics(counts, truth, scores):
    n, pos, neg = (counts[k] for k in ("n", "positive", "negative"))
    hit, miss, tn, fp = (counts[k] for k in ("hit", "miss", "tn", "fp"))
    if hit + miss != pos or tn + fp != neg or pos + neg != n or truth.size != n:
        raise ValueError("评价总数与分组计数不一致")
    pairs = pos * neg
    den = 2 * hit + miss + fp
    return dict(
        counts,
        sensitivity=_ratio(hit, pos), specificity=_ratio(tn, neg),
        accuracy=_ratio(hit + tn, n), f1=_ratio(2 * hit, den),
        auc=float(roc_auc_score(truth, scores)) if pairs else None,
        denominators=dict(sensitivity=pos, specificity=neg, accuracy=n, auc=pairs, f1=den),
    )


def _counts(truth, hit, gate):
    return dict(n=len(truth), positive=int(truth.sum()), negative=int((~truth).sum()),
                hit=int(hit.sum()), miss=int((truth & ~hit).sum()),
                tn=int((~truth & ~gate).sum()), fp=int((~truth & gate).sum()))


def _diseases(logits, y, columns, threshold=.5):
    """每组只计一次。亚型全错计漏报，组内任一真亚型被选中即为命中。"""
    per_group, per_label, totals = {}, {}, {}
    truths, scores = [], []
    for i, names in enumerate(GROUPS, 1):
        group = f"G{i}"
        js = [columns[key] for key in names]
        z, truth = logits[:, js], y[:, js].astype(bool)
        positive, multiple = truth.any(1), truth.sum(1) > 1
        # 额外的“本组无病”分数为 0。组门限适用于该组所有候选。
        score = expit(logsumexp(z, axis=1))
        gate = score >= threshold
        k = 2 if i in (3, 4) else 1
        order = np.argsort(-z, axis=1, kind="stable")[:, :k]
        selected = np.zeros_like(truth)
        selected[np.arange(len(z))[:, None], order] = gate[:, None]
        matched = selected & truth
        hit = matched.any(1)
        wrong = positive & gate & ~hit
        counts = _counts(positive, hit, gate)
        counts.update(wrong_subtype=int(wrong.sum()), multiple_wrong_subtype=int((multiple & wrong).sum()),
                      multiple_included=int(multiple.sum()), multiple_hit=int((multiple & hit).sum()))
        per_group[group] = _metrics(counts, positive, score)
        truths.append(positive)
        scores.append(score)
        for key, value in counts.items():
            totals[key] = totals.get(key, 0) + value

        # 逐病种 AUC 使用含“本组无病”的组内 softmax 概率，命中统计用实际入选项。
        p = np.exp(z - np.logaddexp.reduce(np.column_stack((z, np.zeros(len(z)))), axis=1)[:, None])
        for j, name in enumerate(names):
            target = truth[:, j]
            row = _metrics(_counts(target, matched[:, j], selected[:, j]), target, p[:, j])
            row.update(group=group, recall=row["sensitivity"],
                       ap=float(average_precision_score(target, p[:, j])) if target.any() else None)
            per_label[name] = row

    overall = _metrics(totals, np.concatenate(truths), np.concatenate(scores))
    macro, macro_valid = {}, {}
    for name in _METRICS:
        values = [row[name] for row in per_group.values() if row[name] is not None]
        macro_valid[name] = len(values)
        macro[name] = _ratio(fsum(values), len(values))
    return dict(overall=overall, macro=macro, macro_valid=macro_valid,
                per_group=per_group, per_label=per_label)


def common_math(validation, names):
    # 沿用引入脊柱概念前的验证口径。名单只由验证折确定。
    y, valid = validation["m"], validation["m_mask"].bool()
    pos = (valid & y.bool()).sum(0)
    neg = (valid & ~y.bool()).sum(0)
    keys = [key for key, n in zip(names, torch.minimum(pos, neg)) if key not in _SPINE and n >= 5]
    if len(keys) != 19:
        raise ValueError("验证折的常见数学概念数量变化")
    return keys


def math_risk(rows):
    # 只用验证集确定可接受的不确定度，边界并列的预测一并保留。
    v, errors = rows["validation"]
    if not len(v):
        raise ValueError("验证折没有可用数学概念")
    order = np.argsort(v, kind="stable")
    scores = v[order]
    last = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True])
    risk = np.cumsum(errors[order])[last] / (last + 1)
    result = {}
    for maximum in (.05, .1, .2):
        pos = np.flatnonzero((risk <= maximum) & (last >= 19))
        cutoff = float(scores[last[pos[-1]]]) if len(pos) else None
        item = dict(cutoff=cutoff)
        for role, (value, wrong) in rows.items():
            selected = value <= cutoff if cutoff is not None else np.zeros_like(value, dtype=bool)
            kept, misses = int(selected.sum()), int(wrong[selected].sum())
            item[role] = dict(n=len(value), kept=kept, coverage=_ratio(kept, len(value)),
                              errors=misses, risk=_ratio(misses, kept))
        result[str(maximum)] = item
    return result


def _medical_ranking(p, recorded):
    # 同概念的记录阳性与未记录位置两两比较，并列计半。未记录不作确认阴性。
    ranks = []
    for col, marked in zip(p.T, recorded.T):
        if marked.any() and (~marked).any():
            diff = col[marked, None] - col[~marked][None, :]
            ranks.append(((diff > 0).float() + .5 * (diff == 0)).mean(1))

    def distribution(v):
        return dict(n=v.numel(), mean=float(v.mean()) if v.numel() else None,
                    hit=int((v >= .5).sum()), ge50=_ratio(int((v >= .5).sum()), v.numel()),
                    ge95=_ratio(int((v >= .95).sum()), v.numel()))

    return dict(all_scores=distribution(p), recorded=distribution(p[recorded]),
                unrecorded=distribution(p[~recorded]), sd=float(p.std(0, unbiased=False).mean()),
                pairs_valid=len(ranks), pair_weighted=float(torch.cat(ranks).mean()) if ranks else None,
                pair_macro=_ratio(fsum(float(r.mean()) for r in ranks), len(ranks)))


def _math(batch, out, names, active, p, tri):
    scores, detail = {}, {}
    w, labels = batch["patient_weight"].detach().cpu(), batch["m"].detach().cpu()
    mask = batch["m_mask"].detach().cpu() * active
    if labels.shape != p.shape or mask.shape != p.shape or w.shape != (len(p),):
        raise ValueError("数学概念或患者权重维度不一致")
    if not torch.isfinite(w).all() or (w <= 0).any() or not ((mask == 0) | (mask == 1)).all():
        raise ValueError("患者权重或有效性掩码错误")
    for j in torch.where(active)[0].tolist():
        valid = mask[:, j].bool()
        value = labels[valid, j]
        if not ((value == 0) | (value == 1)).all():
            raise ValueError("有效数学标签须为 0 或 1")
        y = value.bool().numpy()
        z = p[valid, j].numpy()
        weight = w[valid].numpy()
        pred = z >= .5
        item = _metrics(_counts(y, y & pred, pred), y, z)
        auc, ap = None, None
        if y.any() and (~y).any():
            auc = float(roc_auc_score(y, z, sample_weight=weight))
            ap = float(average_precision_score(y, z, sample_weight=weight))
        scores[names[j]] = dict(n=len(y), positive=int(y.sum()), auc=auc, ap=ap)
        item.update(valid=len(y), weighted_auc=auc, weighted_ap=ap)
        if tri:
            state = tri["state"][:, 134 + j]
            direction = tri["direction"][:, 134 + j]
            unknown = state == 0
            certain = valid & ~unknown
            correct = (state > 0) == labels[:, j].bool()
            item.update(yes=int((state > 0).sum()), no=int((state < 0).sum()),
                        unknown=int(unknown.sum()), toward_yes=int((unknown & (direction > 0)).sum()),
                        toward_no=int((unknown & (direction < 0)).sum()),
                        neutral=int((unknown & (direction == 0)).sum()),
                        certain_valid=int(certain.sum()), certain_correct=int((certain & correct).sum()))
        detail[names[j]] = item

    def average(keys):
        valid = [scores[k] for k in keys if scores[k]["auc"] is not None]
        return dict(n=len(valid), **{k: _ratio(fsum(r[k] for r in valid), len(valid)) for k in ("auc", "ap")})

    ref = [k for k in scores if k not in _SPINE]
    summary = dict(per_label=scores, active=average(scores), reference28=average(ref),
                   spine=average(k for k in scores if k in _SPINE))
    if "r" in out:
        bce = _columns(out["r"].detach().cpu()[:, 134:], labels, mask, w)
        summary["m_bce"] = float(bce) if bce is not None else None
    # 常见列名单由验证折确定，评价当前批时不可重新挑选。
    if "common19" in batch:
        keys = list(batch["common19"])
        if len(set(keys)) != 19 or len(keys) != 19 or not set(keys) <= set(ref):
            raise ValueError("验证折的常见数学列名单不合法")
        summary["m19"] = average(keys)
    return summary, detail


def _signed(x, p):
    signs = np.sign(x).astype(int) + 1
    raw = np.sign(p - .5).astype(int) + 1
    mag = np.searchsorted(np.array([.05, .1, .25], dtype=x.dtype), np.abs(x), side="right")
    return dict(n=x.size, positive=int((x > 0).sum()), zero=int((x == 0).sum()), negative=int((x < 0).sum()),
                signed_bins=np.bincount(signs * 4 + mag, minlength=12).reshape(3, 4).tolist(),
                cross_probability=np.bincount(signs * 3 + raw, minlength=9).reshape(3, 3).tolist(),
                mean=float(x.mean()) if x.size else None, mean_abs=float(np.abs(x).mean()) if x.size else None)


def _medical_states(names, tri, p, recorded, seen):
    keep = ~np.isin(names, list(_DISABLED))
    support = keep & ~np.isin(names, list(_UNSUPPORTED))
    if (seen & ~support).any():
        raise ValueError("已记录概念落在关闭的概念轴上")
    state = tri["state"][:, :134].numpy()
    u = tri["uncertainty"][:, :134].numpy()
    m = tri["m"].numpy()
    unknown = (state == 0) & keep
    masks = dict(recorded=seen & recorded, unrecorded=seen & ~recorded, zero_record=support & ~seen,
                 unsupported=keep & ~support, disabled=~keep)

    def stats(mask):
        mask = np.broadcast_to(mask, p.shape)
        unsure = mask & unknown
        return dict(n=int(mask.sum()), yes=int((mask & (state > 0)).sum()),
                    no=int((mask & (state < 0)).sum()), unknown=int(unsure.sum()),
                    recorded=int((mask & recorded).sum()), recorded_yes=int((mask & recorded & (state > 0)).sum()),
                    recorded_no=int((mask & recorded & (state < 0)).sum()),
                    u=float(u[mask].mean()) if mask.any() else None,
                    unknown_abs_m=float(np.abs(m[unsure]).mean()) if unsure.any() else None)

    medical = dict(scans=len(p), groups={key: stats(mask) for key, mask in masks.items()}, per_concept={})
    direction = dict(groups={}, per_concept={}, bin_edges=[.05, .1, .25], sign_order=["negative", "zero", "positive"])
    for group, mask in masks.items():
        if group != "disabled":
            ix = unknown & mask
            direction["groups"][group] = _signed(m[ix], p[ix])
    ix = unknown & support
    direction["all_supported"] = _signed(m[ix], p[ix])
    for j, key in enumerate(names):
        medical["per_concept"][key] = stats(np.arange(len(names)) == j)
        un = unknown[:, j]
        direction["per_concept"][key] = {
            k: _signed(m[v, j], p[v, j]) for k, v in (
                ("unknown", un), ("recorded", un & recorded[:, j]), ("unrecorded", un & ~recorded[:, j]))
        }
    return medical, direction


@torch.no_grad()
def report(q, batch, out, concepts, diseases, active, seen):
    """按扫描统计疾病，数学概念排名按患者加权。只返回汇总值。"""
    logits = q.detach().cpu().double().numpy()
    truth = batch["y"].detach().cpu().numpy()
    weight = batch["y_weight"].detach().cpu().numpy()
    p = out["p"].detach().cpu()
    active = torch.as_tensor(active, dtype=torch.bool, device="cpu")
    seen = torch.as_tensor(seen, dtype=torch.bool, device="cpu")
    columns = {name: j for j, name in enumerate(diseases)}
    if len(diseases) != 21 or set(columns) != {name for group in GROUPS for name in group} | {"DAA"}:
        raise ValueError("疾病轴须为 Xu＋3 二十个病种加 DAA")
    if not len(q) or truth.shape != logits.shape or weight.shape != logits.shape or logits.shape != (len(q), 21):
        raise ValueError("疾病输入须为同一批非空的 21 列张量")
    used = [columns[key] for group in GROUPS for key in group]
    if not np.isfinite(logits[:, used]).all() or not np.isin(truth[:, used], (0, 1)).all():
        raise ValueError("疾病分数须有限，参评标签须为 0 或 1")
    if not np.isfinite(weight).all() or (weight < 0).any():
        raise ValueError("疾病权重须非负且有限")
    if len(concepts) != 171 or len(set(concepts)) != 171 or p.shape != (len(q), 171):
        raise ValueError("概念轴或分数形状错误")
    if active.shape != (37,) or int(active.sum()) != 31 or seen.shape != (134,) or not seen.any():
        raise ValueError("数学或医学概念分组错误")
    if not ((p >= 0) & (p <= 1)).all():
        raise ValueError("概念分数超出范围")
    recorded = batch["weak"].detach().cpu().bool()
    if recorded.shape != (len(q), 134):
        raise ValueError("医学概念记录应有 134 列")

    tri = {}
    if "state" in out:
        tri = {k: out[k].detach().cpu() for k in ("state", "direction", "uncertainty")}
        if any(v.shape != p.shape or not torch.isfinite(v).all() for v in tri.values()):
            raise ValueError("三态分数形状错误或数值异常")
        if not np.isin(tri["state"].numpy(), (-1, 0, 1)).all() or not ((tri["uncertainty"] >= 0) & (tri["uncertainty"] <= 1)).all():
            raise ValueError("三态或不确定性取值异常")
        if "direction_evidence" in out:
            tri["m"] = out["direction_evidence"]["m"].detach().cpu()[:, :134]
        else:
            tri["m"] = ((1 - tri["uncertainty"]) * tri["direction"])[:, :134]
        if tri["m"].shape != recorded.shape or not torch.isfinite(tri["m"]).all():
            raise ValueError("医学概念未知方向分数异常")

    full = _diseases(logits, truth, columns)
    use = weight.any(axis=1)
    old = _diseases(logits[use], truth[use], columns)
    summary, maths = _math(batch, out, concepts[134:], active, p[:, 134:], tri)
    summary["c48"] = _medical_ranking(p[:, :134][:, seen], recorded[:, seen])
    result = dict(full_any=full, old_any=old, xu_per_label=full["per_label"], concepts=summary, math_detail=maths)
    result["thresholds"] = {}
    for threshold in (.3, .4, .5, .6, .7):
        cut = full if threshold == .5 else _diseases(logits, truth, columns, threshold)
        result["thresholds"][str(threshold)] = {key: cut[key] for key in ("overall", "macro")}
    result["medical_ranking"] = {name: _medical_ranking(p[:, j:j+1], recorded[:, j:j+1])
                                 for j, name in enumerate(concepts[:134])}
    if tri:
        result["medical"], result["direction"] = _medical_states(
            concepts[:134], tri, p[:, :134].numpy(), recorded.numpy(), seen.numpy())
    return result
