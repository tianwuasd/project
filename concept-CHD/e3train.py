# 2026-12-23 科研助手1-2。A4 两阶段回传与 B1 全训练集参照的分批更新。
import math
import time

import torch
from torch.optim.adamw import adamw

from e3loss import concept, disease, population, shrink


class Updates:
    def __init__(self, params, lr):
        self.params, self.lr = params, lr
        self.m = [torch.zeros_like(p) for p in params]
        self.v = [torch.zeros_like(p) for p in params]
        self.steps = [torch.zeros(()) for p in params]

    @torch.no_grad()
    def step(self, rate):
        if any(p.grad is None for p in self.params):
            raise ValueError("训练参数缺少梯度")
        torch.nn.utils.clip_grad_norm_(self.params, float("inf"), error_if_nonfinite=True)
        adamw(self.params, [p.grad for p in self.params], self.m, self.v, [], self.steps,
              foreach=False, fused=False, amsgrad=False, beta1=.9, beta2=.999, eps=1.e-8,
              lr=self.lr * rate, weight_decay=.0001, maximize=False)


def optimizers(net, pre):
    head = [net.b_Y, net.relations["CY"].delta, net.relations["YY"].delta]
    extra = list(net.reader.parameters()) if hasattr(net, "reader") else []
    excluded = {id(p) for p in head + extra}
    base = [p for p in net.parameters() if id(p) not in excluded]
    if net.second:
        net.direction_score.requires_grad_(not pre and not getattr(net, "flip_schedule", False))
    for p in head:
        p.requires_grad_(not pre and net.profile.use_cy)
    if pre:
        return [Updates([p for p in base if p.requires_grad], .001)]
    groups = ((base, .01 if net.second else .00001), (head, .01 if net.second else .003),
              (extra, .0005 if net.profile.vector else .01))
    return [Updates(params, lr) for group, lr in groups if (params := [p for p in group if p.requires_grad])]


def _uncertainty(net, out, batch):
    term = net.direction_score.loss(out["direction_evidence"], batch, net.direction_support)[0]
    # 可选消融同时作用于训练和验证。保持零梯度连接，兼容按参数检查的优化器。
    return term if net.cfg.get("unc", True) else term * 0


def _joint(net, train, b, out, anchor, baseline, ix, intervals, epoch, pre, smoke):
    # 每次只替换当前批的行，其余行使用本轮开始时干净训练集的预测。
    whole = {k: anchor[k].index_copy(0, ix, out[k]) for k in ("s0", "s", "r", "p")}
    cl = concept(net, train, whole)
    reg = .001 * net.relations["CC"].penalty()
    y = aux = extra = cl.new_zeros(())
    keys = ("CC",)
    evidence = None
    if not pre:
        q = baseline.index_copy(0, ix, net.predict(out, b, net.profile.addon))
        y = disease(net, train, q)
        reg = reg + .001 * (net.relations["CY"].penalty() + net.relations["YY"].penalty())
        keys = ("CC", "CY", "YY")
        if net.second:
            whole["direction_evidence"] = {
                k: anchor["direction_evidence"][k].index_copy(0, ix, v)
                for k, v in out["direction_evidence"].items()}
            aux = _uncertainty(net, whole, train)
            if not smoke and net.cfg.get("compat", True):
                evidence = whole["direction_evidence"]
        if net.profile.addon:
            extra = .1 * net.profile.addon.loss(net, out, b, epoch)[0]
    penalty = shrink(net, *keys)
    reg = reg + penalty
    group, compat = population(whole["p"], intervals, evidence, second=net.second)
    value = cl + y + penalty + .1 * group + aux + .02 * compat
    # 全局正则只计一次。消融模块的辅助项已经在当前批内取平均。
    scale = len(train["v"]) / len(ix)
    return reg + (value - reg) * scale + extra, value + extra, y * scale


def _first(net, train, b, out, anchor, ix, intervals, pre):
    if pre:
        loss = concept(net, b, out) + shrink(net, "CC")
        g, _ = population(anchor["p"].index_copy(0, ix, out["p"]), intervals)
        loss = loss + .1 * (g.detach() + (g - g.detach()) * len(train["v"]) / len(ix))
        return loss, loss, None
    y = disease(net, b, net.predict(out, b))
    loss = y + shrink(net, "CY", "YY")
    return loss, loss, y


@torch.no_grad()
def validate(net, batch, epoch, pre):
    net.eval()
    out = net(batch)
    cl = concept(net, batch, out) + shrink(net, "CC")
    y = cl.new_zeros(())
    if not pre:
        q = net.predict(out, batch, net.profile.addon)
        y = disease(net, batch, q) + shrink(net, "CY", "YY")
        if net.second:
            cl = cl + _uncertainty(net, out, batch)
            if net.profile.addon:
                cl = cl + .1 * net.profile.addon.loss(net, out, batch, epoch)[0]
    if not torch.isfinite(cl + y):
        raise ValueError("验证损失非有限")
    include_concept = net.second != getattr(net, "flip_validation", False)
    return float(cl if pre else cl + y if include_concept else y), float(cl), float(y)


def fit(net, data, *, pre, smoke, epochs):
    start = time.monotonic()
    train = data["splits"][0]
    if not smoke:
        validation = data["splits"][1]
    seed = net.seed + (1 if pre or net.second else 2)
    gen = torch.Generator().manual_seed(seed)
    joint = net.second != getattr(net, "flip_schedule", False)
    if not pre and not joint:
        torch.manual_seed(seed)
        net.f_drop = 0.
    opt = optimizers(net, pre)
    selected = torch.arange(len(train["v"]))
    if not pre and not net.profile.full and not smoke:
        selected = selected[train["y_weight"].any(1)]
    expected = data.get("oof_train_n", 686)
    if "oof_train_n" in data and (not net.second or not 1 < expected < 686 or len(data["splits"]) != 2):
        raise ValueError("训练子折要求独立验证且不加载预测分组")
    if len(selected) != (2 if smoke else expected if pre or net.profile.full else 648):
        raise ValueError("训练数量与配置不符")
    row = dict(train_n=len(selected), updates=0, curve=[], learning_rates=[o.lr for o in opt],
               phase="pretrain" if pre else "joint" if joint else "disease")
    net.refresh(train, net.profile.addon)
    best = None
    for epoch in range(1, 2 if smoke else epochs + 1):
        rate = .5 * (1 + math.cos(math.pi * (epoch - 1) / 200))
        net.eval()
        with torch.no_grad():
            anchor = net(train) if pre or joint else None
            baseline = net.predict(anchor, train, net.profile.addon) if joint and not pre else None
        net.train()
        order = selected[torch.randperm(len(selected), generator=gen)]
        batches = [order] if smoke else order.tensor_split(8) if joint and not pre else order.split(32)
        total = 0.
        for ix in batches:
            net.zero_grad(set_to_none=True)
            b = {k: v[ix] for k, v in train.items()}
            out = net(b)
            if (net.second if pre else joint):
                loss, value, y = _joint(net, train, b, out, anchor, baseline, ix,
                                        data["intervals"], epoch, pre, smoke)
            else:
                loss, value, y = _first(net, train, b, out, anchor, ix, data["intervals"], pre)
            if not torch.isfinite(loss):
                raise ValueError("训练损失非有限")
            if not pre and row["updates"] == 0:
                gr = torch.autograd.grad(y, (out["r"], net.relations["CC"].delta), retain_graph=True)
                row.update(y_to_r=float(gr[0].norm()), y_to_cc=float(gr[1].norm()))
            loss.backward()
            for optimizer in opt:
                optimizer.step(rate)
            row["updates"] += 1
            total += float(value.detach())
        row["epochs"] = epoch
        if row["updates"] != epoch * len(batches) or len(batches) > 22:
            raise ValueError("实际更新次数异常")
        if smoke:
            row.update(loss=total, seconds=time.monotonic() - start)
            if row["updates"] != 1:
                raise ValueError("短测超出一步")
            net.refresh(train, net.profile.addon)
            return row
        if pre and not net.second:
            net.eval()
            with torch.no_grad():
                net.reference.copy_((net(train)["r"][:, :134] / .5).mean(0))
        else:
            net.refresh(train, net.profile.addon)
        score, cl, y = validate(net, validation, epoch, pre)
        row["curve"].append([epoch, total / len(batches), score, cl, y])
        if best is None or score < row["validation_loss"]:
            best = {k: p.detach().clone() for k, p in net.named_parameters()}
            row.update(best_epoch=epoch, validation_loss=score)
        if epoch - row["best_epoch"] >= 50:
            break
        if pre and not net.second:
            with torch.no_grad():
                net.mu.copy_(net(train)["s"].sigmoid().mean(0))
    with torch.no_grad():
        for key, p in net.named_parameters():
            p.copy_(best[key])
    net.zero_grad(set_to_none=True)
    net.refresh(train, net.profile.addon)
    if net.second or not pre:
        check = validate(net, validation, row["best_epoch"], pre)[0]
        if abs(check - row["validation_loss"]) > 1.e-6:
            raise ValueError("恢复最佳轮后验证损失不符")
    row["seconds"] = time.monotonic() - start
    return row
