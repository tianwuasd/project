# 2026-12-23 科研助手1-2。历史局部批次和全折参照训练，共用主工程的监督与优化器。
import math
import time

import torch

from e3loss import concept, disease, population, shrink
from e3train import Updates


def _regularizer(net, *keys):
    extra = shrink(net, *keys)
    if net.variant.first_e3:
        for key in keys:
            layer = net.relations[key]
            original = layer.delta[layer.original_nonzero].square().mean()
            extra = extra + .001 * (original - layer.penalty())
    return extra


def _diagnosis(net, batch, q):
    if net.variant.archive != "first1":
        return disease(net, batch, q)
    # 第一轮纯 CT 的分组目标已纳入可靠记录中的全阴性扫描，验证亦然。
    parts = []
    for j, js in enumerate(net.group_js):
        truth = batch["y"][:, js].bool()
        positive = truth.any(1)
        accepted = torch.cat((truth, ~positive[:, None]), 1)
        z = q[:, js]
        logits = torch.cat((z, torch.zeros_like(z[:, :1])), 1)
        loss = logits.logsumexp(1) - logits.masked_fill(~accepted, -torch.inf).logsumexp(1)
        w = batch["patient_weight"] * torch.where(positive, net.pos_factor[j], 1.)
        parts.append((loss * w).sum() / w.sum())
    return torch.stack(parts).mean() + .001 * (net.relations["CY"].penalty() + net.relations["YY"].penalty())


def _local(net, batch, out, anchor, ix, intervals, pre):
    if not pre:
        y = disease(net, batch, net.predict(out, batch))
        total = y + _regularizer(net, "CY", "YY")
        return total, total, y
    total = concept(net, batch, out) + _regularizer(net, "CC")
    if net.variant.group:
        g, _ = population(anchor["p"].index_copy(0, ix, out["p"]), intervals)
        total = total + net.variant.group * (g.detach() + (g - g.detach()) * len(anchor["p"]) / len(ix))
    return total, total, None


def _global(net, train, batch, out, anchor, baseline, ix, intervals, pre, smoke):
    # 仅批内患者提供梯度。批外参照来自轮初未遮蔽的训练集。
    full = {k: anchor[k].index_copy(0, ix, out[k]) for k in ("s0", "s", "r", "p")}
    cfg = net.variant
    scale = len(train["v"]) / len(ix)
    y = aux = full["p"].new_zeros(())
    ev = None
    if not pre:
        q = baseline.index_copy(0, ix, net.predict(out, batch))
        y = _diagnosis(net, train, q)
        if net.second and cfg.mode:
            ev = {k: anchor["direction_evidence"][k].index_copy(0, ix, value)
                  for k, value in out["direction_evidence"].items()}
            if cfg.mode == 3:
                aux = net.direction_score.loss(ev, train, net.direction_support)[0]
    yr = .001 * (net.relations["CY"].penalty() + net.relations["YY"].penalty())
    if cfg.r1 and not pre:
        value = y + shrink(net, "CY", "YY")
        reg = value - y + yr
    else:
        cl = concept(net, train, full)
        reg = .001 * net.relations["CC"].penalty()
        if not pre:
            reg = reg + yr
        extra = shrink(net, "CC") if pre else shrink(net, "CC", "CY", "YY")
        reg = reg + extra
        g, compat = population(full["p"], intervals, ev if cfg.compat and not smoke else None, second=True)
        value = cl + y + extra + cfg.group * g + cfg.unc * aux + cfg.compat * compat
    return reg + scale * (value - reg), value, y * scale


def _optimizers(net, pre):
    head = [net.b_Y, net.relations["CY"].delta, net.relations["YY"].delta]
    if net.reader is not None:
        head.extend(net.reader.parameters())
    for p in head:
        p.requires_grad_(not pre)
    if net.second and net.direction_score is not None:
        net.direction_score.requires_grad_(not pre)
    ids = {id(p) for p in head}
    base = [p for p in net.parameters() if p.requires_grad and id(p) not in ids]
    if pre:
        return [Updates(base, .001)]
    return [Updates(base, net.variant.lr_c), Updates(head, net.variant.lr)]


def _epoch(net, number):
    if net.variant.archive == "ev":
        net.direction_score.epoch = number


@torch.no_grad()
def validation(net, batch, pre):
    net.eval()
    out = net(batch)
    cl = concept(net, batch, out) + _regularizer(net, "CC")
    if pre:
        return float(cl), float(cl), None
    q = net.predict(out, batch)
    y = _diagnosis(net, batch, q) + _regularizer(net, "CY", "YY")
    if net.second and net.variant.mode == 3:
        cl = cl + net.variant.unc * net.direction_score.loss(
            out["direction_evidence"], batch, net.direction_support)[0]
    if not torch.isfinite(cl + y):
        raise ValueError("验证损失非有限")
    return float(cl + y if net.second else y), float(cl), float(y)


def _evidence_grad(net):
    norms = {}
    for name in ("a", "b"):
        layer = getattr(net.direction_score, name)
        norms[name] = math.hypot(float(layer.weight.grad.norm()), float(layer.bias.grad.norm()))
    if not all(math.isfinite(v) and v > 0 for v in norms.values()):
        raise ValueError("证据头首步缺少有效梯度")
    return norms


def fit(net, data, pre, smoke):
    start = time.monotonic()
    cfg = net.variant
    tr = data["splits"][0]
    select = torch.arange(len(tr["v"]))
    if cfg.first_e3 and not pre and not smoke:
        select = torch.where(tr["y_weight"].any(1))[0]
    if len(select) != (2 if smoke else 648 if cfg.first_e3 and not pre else 686):
        raise ValueError("训练组数量变化")
    seed = cfg.seed + (2 if cfg.r1 and not pre else 1)
    generator = torch.Generator().manual_seed(seed)
    if cfg.first_e3 and not pre:
        torch.manual_seed(seed)
        net.f_drop = 0.
    opt = _optimizers(net, pre)
    row = dict(updates=0, train_n=len(select), curve=[], learning_rates=[o.lr for o in opt])
    net.refresh(tr)
    best = None
    for epoch in range(1, 2 if smoke else cfg.epochs + 1):
        _epoch(net, epoch)
        rate = .5 * (1 + math.cos(math.pi * (epoch - 1) / 200))
        net.eval()
        with torch.no_grad():
            anchor = net(tr) if pre or not cfg.first_e3 else None
            baseline = net.predict(anchor, tr) if not pre and not cfg.first_e3 else None
        net.train()
        order = select[torch.randperm(len(select), generator=generator)]
        if smoke:
            batches = [order]
        elif pre or cfg.first_e3:
            batches = order.split(32)
        else:
            batches = order.tensor_split(cfg.steps)
        if len(batches) != (1 if smoke else 22 if pre else cfg.steps):
            raise ValueError("每轮更新步数不符")
        total = 0.
        for ix in batches:
            net.zero_grad(set_to_none=True)
            batch = {k: v[ix] for k, v in tr.items()}
            out = net(batch)
            if cfg.first_e3:
                loss, value, y = _local(net, batch, out, anchor, ix, data["intervals"], pre)
            else:
                loss, value, y = _global(net, tr, batch, out, anchor, baseline, ix, data["intervals"], pre, smoke)
            if not torch.isfinite(loss):
                raise ValueError("训练损失非有限")
            if not row["updates"] and not pre:
                gr = torch.autograd.grad(y, (out["r"], net.relations["CC"].delta), retain_graph=True)
                row.update(y_to_r=float(gr[0].norm()), y_to_cc=float(gr[1].norm()))
            loss.backward()
            if cfg.archive == "ev" and not row["updates"]:
                row["evidence_grad"] = _evidence_grad(net)
            for optimizer in opt:
                optimizer.step(rate)
            total += float(value.detach())
            row["updates"] += 1
        row["epochs"] = epoch
        if smoke:
            if row["updates"] != 1:
                raise ValueError("短测阶段更新次数异常")
            row.update(loss=total, seconds=time.monotonic() - start)
            net.refresh(tr)
            return row
        if cfg.first_e3 and pre:
            net.eval()
            with torch.no_grad():
                net.reference.copy_((net(tr)["r"][:, :134] / .5).mean(0))
        else:
            net.refresh(tr)
        score, cl, y = validation(net, data["splits"][1], pre)
        if not math.isfinite(score):
            raise ValueError("验证目标非有限")
        row["curve"].append([epoch, total / len(batches), score, cl, y])
        if best is None or score < row["validation_loss"]:
            best = {k: p.detach().clone() for k, p in net.named_parameters()}
            row.update(best_epoch=epoch, validation_loss=score)
        if epoch - row["best_epoch"] >= 50:
            break
        if cfg.first_e3 and pre:
            with torch.no_grad():
                net.mu.copy_(net(tr)["s"].sigmoid().mean(0))
    with torch.no_grad():
        for k, p in net.named_parameters():
            p.copy_(best[k])
    net.zero_grad(set_to_none=True)
    _epoch(net, row["best_epoch"])
    net.refresh(tr)
    if not (cfg.first_e3 and pre):
        if abs(validation(net, data["splits"][1], pre)[0] - row["validation_loss"]) > 1.e-6:
            raise ValueError("恢复最佳轮后验证损失不符")
    row["seconds"] = time.monotonic() - start
    return row
