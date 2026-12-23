# 2026-12-23 科研助手1-2。两轮 E3 概念监督、组内诊断和三表正则。
import torch
import torch.nn.functional as F

from losses import _columns, stage1


def shrink(net, *keys):
    if hasattr(net, "relation_shrink"):
        return net.relation_shrink(keys)
    # 保持原实验定义。支持度只减弱这一项的惩罚，非零初值另有独立约束。
    return sum(.01 * (layer.delta.square() / (1 + 9 * layer.strength)).mean()
               for layer in (net.relations[k] for k in keys))


def _first(net, batch, out):
    parts = {}
    loss = stage1(net.relations, out, batch, weak_weight=1., reg=.001, keep=.01, parts=parts)
    if loss is None:
        raise ValueError("当前批没有可用概念监督")
    r = out["r"][:, :134]
    weak, w = batch["weak"], batch["patient_weight"][:, None]
    if parts["medical"] is not None:
        ref = (r / .5).mean(0) if net.training else net.reference
        weight = weak * w
        relative = (weight * F.softplus(ref - r / .5)).sum() / weight.sum()
        original = parts["medical"]
        combined = .5 * original + .5 * relative
        loss = loss - original + combined
    unknown = (1 - weak) * w
    diff = r - out["s0"][:, :134].detach()
    mass = unknown.sum(0)
    valid = mass > 0
    if valid.any():
        loss = loss + .05 * (unknown * diff.square()).sum() / unknown.sum()
        loss = loss + .01 * ((diff * unknown).sum(0)[valid] / mass[valid]).square().mean()
    if parts["medical"] is not None:
        loss = loss + (.1 - 1) * combined
    return loss


def concept(net, batch, out):
    if not net.second:
        return _first(net, batch, out)
    w = batch["patient_weight"][:, None]
    weak = batch["weak"]
    pos = weak * w * net.keep
    r = out["r"][:, :134]
    math = _columns(out["r"][:, 134:], batch["m"], batch["m_mask"], batch["patient_weight"])
    if math is None:
        raise ValueError("缺少数学概念监督")
    loss = math + .001 * net.relations["CC"].penalty()
    if pos.any():
        ref = r.mean(0) if net.training else net.reference * .5
        loss = loss + .05 * (F.softplus(-r) * pos).sum() / pos.sum()
        loss = loss + .05 * (F.softplus((ref - r) / .5) * pos).sum() / pos.sum()
    unknown = w * (1 - weak) * net.keep
    diff = r - out["s0"][:, :134]
    change = out["s"][:, :134] - out["s0"][:, :134]
    loss = loss + .01 * (change.square() * unknown).sum() / unknown.sum()
    loss = loss + .05 * (diff.square() * unknown).sum() / unknown.sum()
    loss = loss + .01 * ((diff * unknown).sum(0) / unknown.sum(0).clamp_min(1.e-8))[net.keep].square().mean()
    if net.training and pos[:, net.src].any():
        i, j = net.src, net.dst
        derived = torch.zeros_like(r).scatter_add_(1, j.expand(len(r), -1), weak[:, i])
        dw = (derived > 0) * w * (1 - weak)
        if dw.any():
            loss = loss + .1 * (F.softplus(-r) * dw).sum() / dw.sum()
        gap = (out["p"][:, i].detach() - out["p"][:, j]).relu()
        loss = loss + .1 * (gap.square() * pos[:, i]).sum() / pos[:, i].sum()
    return loss


def disease(net, batch, q):
    if hasattr(net, "study_disease"):
        return net.study_disease(batch, q, disease_default)
    return disease_default(net, batch, q)


def disease_default(net, batch, q):
    terms = []
    for j, js in enumerate(net.group_js):
        truth = batch["y"][:, js]
        n = truth.sum(1)
        has = n > 0
        z = q[:, js]
        logits = torch.cat((z, torch.zeros_like(z[:, :1])), 1)
        accepted = torch.cat((truth.bool(), ~has[:, None]), 1)
        multi = logits.logsumexp(1) - logits.masked_fill(~accepted, -torch.inf).logsumexp(1)
        weight = batch["patient_weight"]
        if net.second:
            loss = multi
        else:
            # 第一轮的验证沿用原疾病资格和同组单阳性要求。
            valid = (batch["y_weight"][:, js] > 0).all(1)
            if net.training and net.profile.full:
                valid = torch.ones_like(valid)
            sets = net.training and net.profile.sets
            if not sets:
                valid = valid & (n <= 1)
            if not valid.any():
                continue
            weight = weight * valid
            target = torch.where(has, truth.argmax(1), len(js))
            loss = F.cross_entropy(logits, target, reduction="none")
            if sets:
                loss = torch.where(n > 1, multi, loss)
        weight = weight * torch.where(has, net.pos_factor[j], net.cfg["neg"])
        if not net.second:
            rarity = (truth * net.rare[js]).sum(1) / n.clamp_min(1)
            weight = weight * torch.where(has, rarity, 1.)
        terms.append((loss * weight).sum() / weight.sum().clamp_min(1.e-12))
    if not terms:
        raise ValueError("没有有效的疾病组")
    return torch.stack(terms).mean() + .001 * (net.relations["CY"].penalty() + net.relations["YY"].penalty())


def population(p, intervals, evidence=None, *, second=False):
    # 群体平均与个体标签分开。每组只在训练集的匹配患者中统计。
    if not intervals:
        return p.new_zeros(()), p.new_zeros(())
    cols, weights, low, high, reliability = zip(*intervals)
    w = torch.stack(weights)
    lo, hi, rel = map(p.new_tensor, (low, high, reliability))
    if not torch.allclose(w.sum(1), torch.ones_like(rel)) or rel.sum() <= 0:
        raise ValueError("群体患者权重或可靠度异常")
    if second:
        means = torch.stack([weight @ p[:, j] for j, weight in zip(cols, weights)])
    else:
        means = (w * p[:, list(cols)].T).sum(1)
    outside = (means - hi).relu().square() + (lo - means).relu().square()
    group = (outside @ rel) / rel.sum()
    compat = p.new_zeros(())
    if evidence is not None:
        d, h = (evidence[key][:, list(cols)].T for key in ("d", "h"))
        lower = (w * h * (1 + d) / 2).sum(1)
        upper = 1 - (w * h * (1 - d) / 2).sum(1)
        compat = ((rel / rel.sum()) * ((lower - hi).relu().square() + (lo - upper).relu().square())).sum()
    return group, compat
