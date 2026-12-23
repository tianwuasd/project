# 2026-12-23 科研助手1-2。历史三表、输入范围和疾病读出。
import math

import torch
from torch import nn

from e3model import E3, Profile
from e3score import strict_math


class Agreement(nn.Module):
    """用两个方向的一致性和平均幅度决定证据强度，不拟合置信参数。"""

    def forward(self, a, b, support):
        d = (a + b) / 2
        h = (1 - (a - b).abs() / 2) * (a.abs() + b.abs()) / 2
        h = torch.where(support, h.clamp(0, 1 - torch.finfo(a.dtype).eps), 0.)
        d = torch.where(support, d, 0.)
        certain = support & (a * b > 0) & (d.detach().abs() >= .5) & (h.detach() >= .7)
        state = torch.where(certain, d.detach().sign(), 0.)
        x = torch.where(certain, state + (d - d.detach()), h.detach() * d)
        return dict(x=x, state=state, d=d, h=h, u=1-h, m=h*d)


class Residual(nn.Module):
    """第一轮的四维正负原型残差。被随机遮蔽的位置在训练均值处响应为零。"""

    def __init__(self):
        super().__init__()
        self.ends = nn.Parameter(torch.empty(171, 2, 4).uniform_(-.5, .5))
        self.project = nn.Parameter(torch.zeros(4, 21))

    def forward(self, x, mu, sd, count, dropout):
        scale = 1. - dropout if self.training else 1.
        p = (mu + x * sd * scale).clamp(0., 1.)
        neg, pos = self.ends.unbind(1)

        def mix(value):
            return torch.tanh(neg + value.unsqueeze(-1) * (pos - neg))

        delta = (mix(p) - mix(mu)) / sd[:, None]
        return delta.sum(1) @ self.project / (scale * math.sqrt(count))


class Tokens(nn.Module):
    """第二轮每个概念有自己的八维原型，首维进 CY，其他维度使用共享或展平投影。"""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        table = torch.empty(171, 3, 8).uniform_(-.25, .25)
        table[:, :, 0] = torch.tensor([-1., 0., 1.])
        if cfg.readout == "mix":
            table = table[:, [0, 2], :].clone()
            table[:, :, 0] = torch.tensor([0., 1.])
        self.table = nn.Parameter(table)
        self.project = nn.Parameter(torch.zeros(171 * 8 if cfg.head == "flat" else 7, 21))
        if cfg.readout == "vector_prob":
            self.probability = nn.Parameter(torch.zeros(171, 21))
        if cfg.readout == "vector_score":
            self.direction_gain = nn.Parameter(torch.ones(171))

    def forward(self, out, raw):
        cfg, t = self.cfg, self.table
        p = out["p"]
        if cfg.readout == "mix":
            prob = p.detach() + cfg.back * (p - p.detach())
            code = t[:, 0] + prob[:, :, None] * (t[:, 1] - t[:, 0])
            return code[:, :, 0], code[:, :, 1:]
        state = out["state"].detach()
        unknown = state == 0
        code = t[torch.arange(171), state.long() + 1]
        ref = torch.cat((out["direction_evidence"]["d"][:, :134], 2 * p[:, 134:] - 1), 1)
        direct = (ref - ref.detach()) * cfg.back
        if cfg.readout == "vector_score":
            direct = direct * (~unknown)
        code = code + direct[:, :, None] * ((t[:, 2] - t[:, 0]) * .5)
        x = code[:, :, 0]
        if cfg.readout == "vector_score":
            score = raw.detach() + cfg.back * (raw - raw.detach())
            x = x + torch.where(unknown, score, 0.) * self.direction_gain
        return x, code[:, :, 1:]


class LegacyModel(E3):
    def __init__(self, data, cfg, calibrator, smoke):
        profile = Profile(cfg.name, second=not cfg.r1, warm=cfg.warm,
                          full=not cfg.first_e3, sets=not cfg.first_e3)
        super().__init__(data, profile, cfg.seed, calibrator, smoke,
                         with_features=cfg.e3, require_calibration=cfg.needs_calibration)
        self.variant = cfg
        self.spec.update(back=cfg.back, mode=cfg.mode)
        self.cfg.update(neg=cfg.neg, cc_scale=cfg.cc_scale, yy_scale=.25 if cfg.use_yy else 0.)
        self.f_drop = cfg.f_drop
        self._priors(data["plan"])
        train = data["splits"][0]
        if self.second and cfg.mode == 0:
            self.direction_score = None
        elif cfg.mode == 2:
            self.direction_score = Agreement()
        elif cfg.archive == "ev":
            from .evidence import install
            install(self)
        # 第一轮 E1 和第二轮的发生率统计都使用完整训练折。
        if not cfg.first_e3:
            self._rates(train, smoke)
        if cfg.subset == "seenM":
            self.input_axis[:134] &= self.seen
        elif cfg.subset == "M":
            self.input_axis[:134] = False
        elif cfg.subset == "C":
            self.input_axis[134:] = False
        expected = {"all": 159, "seenM": 79, "M": 31, "C": 128}
        if int(self.input_axis.sum()) != expected[cfg.subset]:
            raise ValueError("疾病输入范围不符")
        if not cfg.mask:
            self.P_m.register_forward_hook(_zero_projection)
        self.register_buffer("valid_y", torch.arange(21) != self.daa)
        self.reader = None
        with torch.random.fork_rng(devices=[]):
            if cfg.head == "mlp":
                self.reader = nn.Sequential(nn.Linear(171, 32), nn.GELU(), nn.Linear(32, 21))
                nn.init.zeros_(self.reader[-1].weight)
                nn.init.zeros_(self.reader[-1].bias)
            elif cfg.head == "vector":
                self.reader = Residual()
            elif cfg.readout != "scalar":
                self.reader = Tokens(cfg)
                self.register_buffer("vec_mean", torch.zeros(171, 7))
                if cfg.readout == "vector_prob":
                    self.register_buffer("prob_mu", torch.zeros(171))
                    self.register_buffer("prob_sd", torch.ones(171))

    @torch.no_grad()
    def _priors(self, plan):
        cfg = self.variant
        for key, layer in self.relations.items():
            layer.register_buffer("original_nonzero", layer.prior_edges.ne(0))
            if cfg.prior in ("none", "no" + key):
                layer.prior.zero_()
            if not cfg.weak:
                # 只保留 CC 层级和 YY 定义。原支持度与原非零惩罚集合照常使用。
                for edge in plan["ledger"]:
                    if edge["matrix"] == key and not edge["strong"]:
                        layer.prior[edge["i"], edge["j"]] = 0.
                if int(layer.prior.count_nonzero()) != {"CC": 184, "CY": 0, "YY": 2}[key]:
                    raise ValueError("强结构边数量异常")
            layer.prior_edges.copy_(layer.prior[layer.rows, layer.columns])

    @torch.no_grad()
    def _rates(self, tr, smoke):
        self.rare.fill_(1.)
        w = tr["patient_weight"]
        for i, js in enumerate(self.group_js):
            y = tr["y"][:, js]
            n = y.sum(1)
            pos = n > 0
            if not smoke:
                self.pos_factor[i] = (w[~pos].sum() / w[pos].sum()) ** self.variant.power
            mass = (y * w[:, None] / n.clamp_min(1)[:, None]).sum(0)
            self.b_Y[js] = ((mass + .5) / (w[~pos].sum() + .5)).log()

    def response(self, out):
        if self.variant.mode:
            return super().response(out)
        p = out["p"]
        if self.variant.medical_only:
            math_x, state, u = strict_math(p[:, 134:], self.calibrator, self.active)
            out["math_only"] = (state, u)
            p = torch.cat((p[:, :134], math_x), 1)
        return p * self.direction_support

    @torch.no_grad()
    def refresh(self, train):
        super().refresh(train)
        vector = isinstance(self.reader, Tokens)
        if vector or self.variant.archive == "first1":
            out = self(train)
            value = self.response(out)
            if vector:
                value, aux = self.reader(out, value)
                self.vec_mean.copy_(aux.mean(0))
                if hasattr(self.reader, "probability"):
                    self.prob_mu.copy_(out["p"].mean(0))
                    self.prob_sd.copy_(out["p"].std(0, unbiased=False).clamp_min(.05))
            self.cy_mu.copy_(value.mean(0))
            self.cy_sd.copy_(value.std(0, unbiased=False).clamp_min(.05))

    def predict(self, out, batch):
        cfg = self.variant
        raw = self.response(out)
        vector = isinstance(self.reader, Tokens)
        if vector:
            value, aux = self.reader(out, raw)
            vec = (aux - self.vec_mean) * self.input_axis[:, None]
        else:
            value = raw.detach() + cfg.back * (raw - raw.detach())
        x = out["x"] = ((value - self.cy_mu) / self.cy_sd) * self.input_axis
        if vector:
            mask = self.drop(torch.ones_like(x))
            z = x * mask
        else:
            z = self.drop(x)
        q = z @ self.relations["CY"]() + self.b_Y
        if vector:
            masked = vec * mask[:, :, None]
            if cfg.head == "flat":
                pooled = torch.cat((z[:, :, None], masked), dim=-1).flatten(1)
            else:
                pooled = masked.sum(1) / math.sqrt(int(self.input_axis.sum()))
            if cfg.readout == "vector_prob":
                p = out["p"]
                p = p.detach() + cfg.back * (p - p.detach())
                prob = ((p - self.prob_mu) / self.prob_sd) * self.input_axis
                q = q + ((prob * mask) @ self.reader.probability) * self.valid_y
            q = q + (pooled @ self.reader.project) * self.valid_y
        elif isinstance(self.reader, Residual):
            q = q + self.reader(z, self.cy_mu, self.cy_sd, int(self.input_axis.sum()), self.drop.p) * self.valid_y
        elif self.reader is not None:
            q = q + self.reader(z) * self.valid_y
        return q + self.cfg["yy_scale"] * (q.sigmoid() @ self.relations["YY"]())


def _zero_projection(module, inputs, output):
    # 保留测量填补和随机流，只去掉有效性标记的独立投影。
    return output * 0.
