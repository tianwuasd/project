# 2026-12-23 科研助手1-2。D2-50 上的疾病查询解码器，冻结视觉编码，训练输入保持原样。
import math

import torch
from torch import nn
from torch.nn import functional as F

from ablations_d.paired import Paired

WIDTH = 16
HEADS = 2
SCALE = .25


class LabelQuery(nn.Module):
    def __init__(self, with_image):
        super().__init__()
        self.identity = nn.Parameter(torch.randn(159, WIDTH))
        self.slope = nn.Parameter(torch.randn(159, WIDTH))
        self.query = nn.Parameter(torch.randn(20, WIDTH))
        self.block = nn.TransformerDecoderLayer(
            WIDTH, HEADS, dim_feedforward=32, dropout=0., activation="gelu",
            batch_first=True, norm_first=True)
        self.norm = nn.LayerNorm(WIDTH)
        self.read = nn.Parameter(torch.zeros(20, WIDTH))
        if with_image:
            self.image = nn.Linear(512, WIDTH, bias=False)
            self.tag = nn.Parameter(torch.randn(WIDTH))

    def tokens(self, x, v):
        # 每项的身份和方向分别学习。离群概念分数只在注意力支路做平滑限制。
        tokens = self.identity + torch.tanh(.5 * x[..., None]) * self.slope
        if v is None:
            return tokens
        image = self.tag + self.image(v)
        return torch.cat((tokens, image[:, None, :]), dim=1)

    def forward(self, x, v):
        context = self.tokens(x, v)
        labels = self.query.unsqueeze(0).expand(len(x), -1, -1)
        y = self.norm(self.block(labels, context))
        return SCALE * (y * self.read).sum(-1) / math.sqrt(WIDTH)

    @torch.no_grad()
    def independent(self, x, v):
        # 评价时逐项校验两头注意力、残差和前馈计算，返回批内注意力均值。
        if self.training:
            raise ValueError("只在评价模式校验注意力")
        memory = self.tokens(x, v)
        layer = self.block
        def attend(m, q, kv):
            wq, wk, wv = m.in_proj_weight.chunk(3)
            bq, bk, bv = m.in_proj_bias.chunk(3)
            def projection(a, w, b):
                return F.linear(a, w, b).reshape(len(a), a.shape[1], HEADS, -1).transpose(1, 2)
            query = projection(q, wq, bq)
            key = projection(kv, wk, bk)
            value = projection(kv, wv, bv)
            prob = (query @ key.transpose(-2, -1) / math.sqrt(WIDTH // HEADS)).softmax(-1)
            weights = prob.mean((0, 1))
            context = (prob @ value).transpose(1, 2).reshape(len(q), q.shape[1], WIDTH)
            return F.linear(context, m.out_proj.weight, m.out_proj.bias), weights

        q = self.query[None, :, :].expand(len(x), -1, -1)
        norm = layer.norm1(q)
        q = q + attend(layer.self_attn, norm, norm)[0]
        update, weights = attend(layer.multihead_attn, layer.norm2(q), memory)
        q = q + update
        q = q + layer.linear2(F.gelu(layer.linear1(layer.norm3(q))))
        return SCALE * torch.einsum("bkd,kd->bk", self.norm(q), self.read) / math.sqrt(WIDTH), weights


class QueryStudy(Paired):
    def __init__(self, data, cfg, seed, cal, smoke, arm):
        if arm not in ("D2-65", "D2-66", "D2-70"):
            raise ValueError("仅支持已登记的查询对照")
        super().__init__(data, cfg, seed, cal, smoke, "D2-50")
        self.image_token = arm != "D2-65"
        self.gated = arm == "D2-70"
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 5000)
            self.reader = LabelQuery(self.image_token)
        self.residual_parameters = sum(p.numel() for p in self.reader.parameters())
        if self.image_token:
            f = data["splits"][0]["v"].detach()
            self.register_buffer("ct_mean", f.mean(0))
            self.register_buffer("ct_scale", f.std(0, unbiased=False).clamp_min(1.e-6))
        self.spec.update(arm=arm, foundation="D2-50", fusion="decoder", width=WIDTH, heads=HEADS,
                         image_token=self.image_token, uncertainty_gate=self.gated, residual_scale=SCALE,
                         fusion_parameters=self.residual_parameters, fusion_width=WIDTH, fusion_hidden=32,
                         fusion_activation="gelu", fusion_seed=seed + 5000)

    def correction(self, x, batch, base, *, skip_image=False):
        entries = x[:, self.input_axis]
        if skip_image or not self.image_token:
            return self.reader(entries, None)
        v = (batch["v"].detach() - self.ct_mean) / self.ct_scale
        joint = self.reader(entries, v)
        if not self.gated:
            return joint
        # 只控制图像带来的增量。门控无梯度，依据为进入 YY 前的原 CY 分数。
        concepts = self.reader(entries, None)
        gate = torch.zeros_like(base)
        raw = base.detach()
        for ids in self.group_js:
            p = raw[:, ids].logsumexp(1).sigmoid()
            gate[:, ids] = (4 * p * (1. - p))[:, None]
        return concepts + gate[:, self.fusion_js] * (joint - concepts)

    def predict(self, out, batch, addon=None, *, skip_image=False):
        if addon is not None:
            raise ValueError("疾病查询分支不能叠加额外读出")
        response = self.response(out)
        raw = response.detach() + self.spec["back"] * (response - response.detach())
        out["x"] = x = ((raw - self.cy_mu) / self.cy_sd) * self.input_axis
        dropped = self.drop(x)
        base = dropped @ self.relations["CY"]() + self.b_Y
        delta = torch.zeros_like(base)
        delta[:, self.fusion_js] = self.correction(dropped, batch, base, skip_image=skip_image)
        q = base + delta
        return q + self.cfg["yy_scale"] * (q.sigmoid() @ self.relations["YY"]())

    @torch.no_grad()
    def verify(self, out, batch, q, *, skip_image=False):
        if self.training:
            raise ValueError("复核前必须关闭训练模式")
        x = ((out["r"] - self.cy_mu) / self.cy_sd) * self.input_axis
        base = x @ self.relations["CY"]() + self.b_Y
        features = x[:, self.input_axis]
        image = self.image_token and not skip_image
        v = (batch["v"] - self.ct_mean) / self.ct_scale if image else None
        delta, weights = self.reader.independent(features, v)
        gate_mean = {}
        if image and self.gated:
            plain = self.reader.independent(features, None)[0]
            amt = torch.zeros_like(base)
            for j, indices in enumerate(self.group_js, 1):
                vals = torch.cat((base[:, indices], base.new_zeros(len(x), 1)), 1)
                p_none = vals.softmax(1)[:, -1]
                factor = 4. * p_none * (1. - p_none)
                amt[:, indices] = factor[:, None]
                gate_mean["G" + str(j)] = float(factor.mean())
            w = amt[:, self.fusion_js]
            delta = plain * (1. - w) + w * delta
        base[:, self.fusion_js] += delta
        result = base + self.cfg["yy_scale"] * (base.sigmoid() @ self.relations["YY"]())
        if not torch.allclose(q, result, rtol=1.e-5, atol=1.e-5):
            raise ValueError("独立计算的疾病分数不符")
        if not torch.allclose(weights.sum(1), torch.ones(20), rtol=1.e-5, atol=1.e-5):
            raise ValueError("注意力没有归一化")
        return dict(max_abs=float((q - result).abs().max()), delta_mean_abs=float(delta.abs().mean()),
                    gate_mean=gate_mean, image_attention=weights[:, -1].tolist() if image else None,
                    weights=weights[:, :159].tolist())
