# 2026-12-23 先心代码助手1-2。D2-17 至 21，保留 B2 的概念损失和连续主读出。
from dataclasses import replace

import torch
from torch import nn

from e3model import E3


CHANNELS = {
    "D2-17": ("u",),
    "D2-18": ("u", "d"),
    "D2-19": ("unknown",),
    "D2-20": ("u", "d", "d_reliability"),
    "D2-21": ("unknown",),
}
ARMS = frozenset(CHANNELS)


def _check(test, message):
    if not test:
        raise ValueError(message)


@torch.no_grad()
def oof_thresholds(train, folds, support, *, same_direction=False):
    """仅传训练折。每折为 (拟合行号, 留出行号, 留出行的 direction_evidence['v'])。

    调用方须在每个拟合折内独立完成预处理、校准、模型训练及选轮。
    这里核验分折索引与患者隔离，无法仅凭响应张量证明模型的训练来源。
    """
    ids = train["patient_index"].detach().cpu()
    n = ids.numel()
    _check(ids.shape == (686,) and train["weak"].shape == (n, 134), "只接受完整训练折")
    axis = torch.as_tensor(support).detach().cpu()[:134]
    _check(axis.shape == (134,) and axis.dtype == torch.bool and int(axis.sum()) == 128,
           "医学支持轴错误")
    values = torch.zeros(n, 134, 2, dtype=torch.float64)
    filled = torch.zeros(n, dtype=torch.bool)
    sizes = []
    for fit, held, scores in folds:
        fit, held = [torch.as_tensor(ix).detach().cpu() for ix in (fit, held)]
        _check(all(ix.ndim == 1 and ix.numel() and ix.dtype == torch.long for ix in (fit, held)),
               "折内行号需为非空 int64 向量")
        _check(torch.equal(torch.cat((fit, held)).sort().values, torch.arange(n)),
               "每折必须恰好覆盖完整训练集一次")
        _check(not filled[held].any() and not torch.isin(ids[held], ids[fit]).any(),
               "重复留出或拟合患者与留出患者重叠")
        v = torch.as_tensor(scores).detach().cpu().double()
        _check(v.shape in ((len(held), 171, 2), (len(held), 134, 2)), "折外方向强度形状错误")
        v = v[:, :134]
        _check(torch.isfinite(v).all() and (v >= 0).all() and (v <= 1/.7 + 1.e-5).all()
               and not ((v > 0).sum(-1) > 1).any(), "折外方向强度无效")
        values[held] = v
        filled[held] = True
        sizes.append(len(held))
    _check(len(sizes) >= 2 and filled.all(), "训练患者折外覆盖不完整")
    # 同一患者各次扫描先取平均。每方向的反向、异号响应都以零计入分位数。
    _, group = torch.unique(ids, return_inverse=True)
    count = torch.bincount(group)
    patients = len(count)
    mean = values.new_zeros(patients, 134, 2).index_add_(0, group, values) / count[:, None, None]
    recorded = values.new_zeros(patients, 134).index_add_(0, group, train["weak"].detach().cpu().double())
    positives = (recorded > 0).sum(0).double()[:, None]
    # 21b 在患者聚合之后只考虑实际指向该方向的响应，保留原收缩和下限。
    if same_direction:
        counts = (mean > 0).sum(0)
        _check((counts[axis] > 0).all(), "方向没有可用患者，不能拟合条件分位数")
        quant = torch.zeros_like(mean[0])
        for j in torch.where(axis)[0]:
            for d in range(2):
                x = mean[:, j, d]
                quant[j, d] = torch.quantile(x[x > 0], .9)
    else:
        quant = torch.quantile(mean, .9, dim=0)
    pool = torch.quantile(quant[axis], .5, dim=0)
    t = ((positives * quant + 20 * pool) / (positives + 20)).clamp_min(.5)
    t[~axis] = 1.
    return dict(source="train_patient_oof", order=("positive", "negative"),
                support=axis.tolist(), values=t.tolist(), patients=patients, folds=sizes,
                pool=pool.tolist(), quantile=.9, shrinkage=20,
                conditional=same_direction, direction_counts=(mean > 0).sum(0).tolist())


class UncertaintyE3(E3):
    def __init__(self, data, cfg, seed, calibrator, smoke):
        _check(cfg.name in ARMS and cfg.second and not cfg.warm and cfg.use_cy and not cfg.vector,
               "需要第二轮 B2 联合配置")
        super().__init__(data, replace(cfg, addon=None), seed, calibrator, smoke)
        self.arm = cfg.name
        self.channels = CHANNELS[self.arm]
        self.readout = "logit"
        self.register_buffer("labels_used", torch.arange(21) != self.daa)
        self.register_buffer("cut", torch.ones(134, 2))
        self.threshold_source = "fixed"
        if self.arm == "D2-21":
            if smoke:
                self.threshold_source = "smoke_fixed_only"
            else:
                t = data.get("thresholds")
                _check(isinstance(t, dict) and t.get("source") == "train_patient_oof"
                       and tuple(t.get("order", ())) == ("positive", "negative"),
                       "D2-21 需要 data['thresholds']，禁止用全训练拟合内响应替代折外门槛")
                supported = torch.as_tensor(t["support"])
                cut = torch.as_tensor(t["values"]).detach().to(self.cut)
                _check(supported.dtype == torch.bool and torch.equal(supported.cpu(), self.input_axis[:134].cpu())
                       and cut.shape == self.cut.shape and torch.isfinite(cut).all()
                       and ((cut >= .5) & (cut <= 1/.7 + 1.e-5)).all(), "门槛数值或支持轴错误")
                self.cut.copy_(cut)
                self.threshold_source = t["source"]
        # 每个新增通道只训练 159×20。零初始化不改变基线随机流和初始预测。
        self.reader = nn.ParameterDict({
            k: nn.Parameter(self.b_Y.new_zeros(159, 20)) for k in self.channels
        })
        self.residual_parameters = sum(p.numel() for p in self.reader.parameters())
        self.register_buffer("extra_mu", self.b_Y.new_zeros(len(self.channels), 159))
        self.register_buffer("extra_sd", self.b_Y.new_ones(len(self.channels), 159))
        self.spec.update(arm=self.arm, readout=self.readout, channels=list(self.channels),
                         threshold_source=self.threshold_source)

    def response(self, out):
        super().response(out)
        ev = out["direction_evidence"]
        if self.arm == "D2-21" and self.threshold_source == "train_patient_oof":
            # 医学门槛只改变路由与状态统计。数学仍用原严格校准器。
            certain = (ev["v"][:, :134] >= self.cut).any(-1) & self.input_axis[:134]
            d = ev["d"][:, :134]
            state = d.detach().sign() * certain
            ev["state"] = torch.cat((state, ev["state"][:, 134:]), 1)
            x = torch.where(certain, state + (d - d.detach()), ev["h"][:, :134].detach() * d)
            ev["x"] = torch.cat((x, ev["x"][:, 134:]), 1)
            out["state"] = torch.cat((state, out["state"][:, 134:]), 1)
            out["direction"] = torch.cat((d * ~certain * self.keep, out["direction"][:, 134:]), 1)
        # 原 direction 对确定态医学列置零，扩展通道须保留其完整方向。
        out["read_direction"] = torch.cat((ev["d"][:, :134], 2 * out["p"][:, 134:] - 1), 1)
        return out["r"]

    @torch.no_grad()
    def refresh(self, train, addon=None):
        _check(addon is None, "D2 读出不能叠加其他插件")
        super().refresh(train)
        if "unknown" not in self.channels:
            # eval 下重取干净训练响应，不使用验证或预测折的均值。
            out = self(train)
            self.response(out)
            u, d = out["uncertainty"], out["read_direction"]
            raw = {"u": u, "d": d, "d_reliability": d * (1 - u)}
            values = torch.stack([raw[k][:, self.input_axis] for k in self.channels])
            self.extra_mu.copy_(values.mean(1))
            self.extra_sd.copy_(values.std(1, unbiased=False).clamp_min(.05))

    def predict(self, out, batch, addon=None):
        _check(addon is None, "D2 读出不能叠加其他插件")
        raw = self.response(out)
        back = self.spec["back"]
        scaled = raw.detach() + back * (raw - raw.detach())
        out["x"] = x = ((scaled - self.cy_mu) / self.cy_sd) * self.input_axis
        # 各通道共享原疾病层的一次 dropout，19/21 只在未知处加差量，
        # 等价于确定态 W、未知态 W+Δ 两套映射，起点相同。
        mask = self.drop(torch.ones_like(x))
        q = (x * mask) @ self.relations["CY"]() + self.b_Y
        axis = self.input_axis
        u, d = out["uncertainty"].detach(), out["read_direction"]
        signals = {"u": u, "d": d, "d_reliability": d * (1 - u)}
        inc = q.new_zeros(len(q), 20)
        for i, key in enumerate(self.channels):
            if key == "unknown":
                feature = x[:, axis] * (out["state"][:, axis] == 0)
            else:
                value = signals[key][:, axis]
                value = value.detach() + back * (value - value.detach())
                feature = (value - self.extra_mu[i]) / self.extra_sd[i]
            inc = inc + (feature * mask[:, axis]) @ self.reader[key]
        delta = torch.zeros_like(q)
        delta[:, self.labels_used] = inc
        q = q + delta
        return q + self.cfg["yy_scale"] * (q.sigmoid() @ self.relations["YY"]())


def build(data, cfg, seed, calibrator, smoke):
    return UncertaintyE3(data, cfg, seed, calibrator, smoke)


@torch.no_grad()
def reconstruct(net, out):
    """仅在 eval 下从概念重建疾病分数，不复用 predict、out['x'] 或中间疾病分数。"""
    _check(not net.training, "仅可在评估模式复核")
    active = net.input_axis
    z = (out["r"] - net.cy_mu) / net.cy_sd
    base = (z * active) @ net.relations["CY"]() + net.b_Y
    ev = out["direction_evidence"]
    d = torch.cat((ev["d"][:, :134], 2 * out["p"][:, 134:] - 1), 1)
    u = torch.cat((ev["u"][:, :134], out["uncertainty"][:, 134:]), 1)
    extra = base.new_zeros(len(z), 20)
    for i, key in enumerate(net.channels):
        if key == "unknown":
            uncertain = ~out["state"].bool()
            if net.arm == "D2-21":
                medical = (ev["v"][:, :134] < net.cut).all(-1)
                uncertain = torch.cat((medical, uncertain[:, 134:]), 1)
            val = (z * uncertain)[:, active]
        else:
            signal = {"u": u, "d": d, "d_reliability": (1 - u) * d}[key]
            val = (signal[:, active] - net.extra_mu[i]) / net.extra_sd[i]
        extra = extra + val @ net.reader[key]
    base[:, net.labels_used] += extra
    return base + net.cfg["yy_scale"] * (torch.sigmoid(base) @ net.relations["YY"]())
