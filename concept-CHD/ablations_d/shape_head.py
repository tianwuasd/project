# 2026-12-23 科研助手1-2。D2-71 至 74，疾病层使用分割的局部和全心形状。
import math

import torch
from torch import nn

from ablations_d.paired import Paired
from ablations_d.shape_input import LABELS


# 每行依次是病种、指定部位、保留行列计数的重排部位。预先指定，不按拟合结果调整。
ROUTES = (
    ("VSD", "LV RV Myo", "RA AO PA"),
    ("SV", "LV RV Myo", "AO PA SVC"),
    ("ASD", "LA RA", "RV PA"),
    ("SA", "LA RA", "AO PA"),
    ("AVSD", "LV RV LA RA Myo", "RV AO PA SVC PV"),
    ("ToF", "RV AO PA Myo", "LV RV LA RA"),
    ("DORV", "LV RV AO PA", "LA Myo SVC IVC"),
    ("TGA", "LV RV AO PA", "RV RA AO Myo"),
    ("TAC", "LV RV AO PA", "LA RA AO Myo"),
    ("PuA", "RV PA AO", "LV RA AO"),
    ("PS", "RV PA", "LV AO"),
    ("PAS", "PA LA AO", "LV RV AO"),
    ("IAA", "AO", "RV"),
    ("AAH", "AO", "PA"),
    ("CoA", "AO", "RV"),
    ("RAA", "AO SVC PA", "LV RV LA"),
    ("APVC", "PV LA RA SVC IVC", "LV RV AO PA Myo"),
    ("DSVC", "SVC RA", "AO PA"),
    ("PDA", "AO PA", "LV RV"),
    ("AAOCA", "AO LV RV", "LA AO PA"),
)
ARMS = ("D2-71", "D2-72", "D2-73", "D2-74")


def routing(names, scrambled):
    if tuple(names) != tuple(t[0] for t in ROUTES):
        raise ValueError("病种轴与分配表不一致")
    a, b = [torch.tensor([[k in t[i].split() for k in LABELS] for t in ROUTES]) for i in (1, 2)]
    if (int(a.sum()) != 57 or int((a & b).sum()) != 8 or
            any(not torch.equal(a.sum(i), b.sum(i)) for i in (0, 1))):
        raise ValueError("重排必须保持相同的行列计数")
    return b if scrambled else a


class ShapeStudy(Paired):
    def __init__(self, data, cfg, seed, cal, smoke, arm):
        if arm not in ARMS:
            raise ValueError("实验编号无效")
        super().__init__(data, cfg, seed, cal, smoke, "D2-50")
        self.names = [name for j, name in enumerate(data["diseases"]) if j != self.daa]
        self.register_buffer("route", routing(self.names, arm == "D2-73"))
        self.width = 1 if arm == "D2-74" else 129
        self.gated = arm == "D2-72"
        self.register_buffer("divisor", (self.route.sum(1).float() * self.width).sqrt())
        train = data["splits"][0]
        w = train["patient_weight"].double()[:, None] * train["visible3d"].double()
        values = train["shape3d"].double()
        if not smoke and (w.sum(0) <= 0).any():
            raise ValueError("存在训练全缺失的结构")
        w = (w / w.sum(0).clamp_min(1.e-12)).unsqueeze(-1)
        mean = (w * values).sum(0)
        sd = (w * (values - mean).square()).sum(0).sqrt()
        self.register_buffer("shape_mean", mean.float())
        self.register_buffer("shape_scale", sd.float().clamp_min(.02))
        self.reader["shape"] = nn.Parameter(torch.zeros(57, self.width))
        if self.gated:
            self.reader["gate"] = nn.Parameter(torch.zeros(159, 20))
        n = sum(p.numel() for p in self.reader.parameters())
        self.residual_parameters += n
        self.spec.update(arm=arm, fusion="shape", fusion_parameters=n, fusion_width=self.width,
                         shape_sd_floor=.02, shape_cap=4., shape_gate=self.gated,
                         shape_route={r[0]: r[2 if arm == "D2-73" else 1].split() for r in ROUTES})

    def features(self, batch):
        v = batch["visible3d"].unsqueeze(2)
        if self.width == 1:
            return v
        z = (batch["shape3d"] - self.shape_mean) / self.shape_scale
        return torch.cat([z.clamp(-4., 4.) * v, v], 2)

    def predict(self, out, batch, addon=None):
        if addon is not None:
            raise ValueError("形状实验只接受原概念读出")
        raw = self.response(out)
        x = raw.detach() + self.spec["back"] * (raw - raw.detach())
        out["x"] = x = ((x - self.cy_mu) / self.cy_sd) * self.input_axis
        dropped = self.drop(x)
        base = dropped @ self.relations["CY"]() + self.b_Y
        weights = base.new_zeros(20, 10, self.width)
        weights[self.route] = self.reader["shape"]
        corr = self.features(batch).flatten(1) @ weights.flatten(1).T / self.divisor
        if self.gated:
            a = dropped[:, self.input_axis] @ self.reader["gate"] / math.sqrt(159)
            corr = corr * (1. + .5 * a.tanh())
        z = base.clone()
        z[:, self.fusion_js] += corr
        return z + self.cfg["yy_scale"] * (z.sigmoid() @ self.relations["YY"]())

    @torch.no_grad()
    def verify(self, out, batch, q):
        if self.training:
            raise ValueError("复核需要关闭训练模式")
        x = ((out["r"] - self.cy_mu) / self.cy_sd) * self.input_axis
        z = x @ self.relations["CY"]() + self.b_Y
        feats = self.features(batch)
        start = 0
        report = {}
        for j, name in enumerate(self.names):
            ids = self.route[j].nonzero().flatten()
            coef = self.reader["shape"][start:start+len(ids)]
            start += len(ids)
            raw = (feats[:, ids] * coef).sum((1, 2)) / math.sqrt(coef.numel())
            gate = torch.ones_like(raw)
            if self.gated:
                h = (x[:, self.input_axis] * self.reader["gate"][:, j]).sum(1) / math.sqrt(159)
                gate = 1. + .5 * h.tanh()
            value = raw * gate
            z[:, j + int(j >= self.daa)] += value
            report[name] = dict(mean_abs=float(value.abs().mean()), mean=float(value.mean()),
                                gate_mean=float(gate.mean()), gate_sd=float(gate.std(unbiased=False)))
        ref = z + self.cfg["yy_scale"] * (z.sigmoid() @ self.relations["YY"]())
        if start != 57 or not torch.allclose(q, ref, atol=1.e-5, rtol=1.e-6):
            raise ValueError("按病种独立计算与矩阵前向不符")
        return dict(per_label=report, max_abs=float((q - ref).abs().max()),
                    norms={k: float(p.norm()) for k, p in self.reader.items()})
