import math

import torch
from torch import nn
from torch.nn import functional as F


# 2026-12-18，GPT-6，先心代码助手4：仅为获准的关系边保存可训练增量。
class Relation(nn.Module):
    def __init__(self, prior, allowed, square=False):
        super().__init__()
        prior = torch.as_tensor(prior).detach().to(dtype=torch.float32).clone()
        allowed = torch.as_tensor(allowed).detach().to(device=prior.device, dtype=torch.bool).clone()
        if prior.ndim != 2 or allowed.shape != prior.shape or not torch.isfinite(prior).all():
            raise ValueError("关系先验与允许边的形状或数值无效")
        if square:
            if prior.shape[0] != prior.shape[1] or torch.count_nonzero(prior.diagonal()):
                raise ValueError("CC和YY必须为零对角方阵")
            allowed.fill_diagonal_(False)
        rows, columns = allowed.nonzero(as_tuple=True)
        self.register_buffer("prior", prior)
        self.register_buffer("rows", rows)
        self.register_buffer("columns", columns)
        self.register_buffer("prior_edges", prior[rows, columns])
        self.delta = nn.Parameter(torch.zeros(rows.numel(), device=prior.device))

    def forward(self):
        return torch.zeros_like(self.prior).index_put(
            (self.rows, self.columns), self.prior_edges + self.delta)

    def penalty(self):
        selected = self.delta[self.prior_edges != 0]
        return selected.square().mean() if selected.numel() else self.delta.sum() * 0


class ConceptModel(nn.Module):
    def __init__(self, text, temperature, feature_count, priors, masks, *, auxiliary_count=0):
        super().__init__()
        text = torch.as_tensor(text).detach().to(dtype=torch.float32).clone()
        if text.ndim != 3 or text.shape[:2] != (171, 2) or text.shape[2] < 1:
            raise ValueError("文本原型须为171×2×D，顺序为肯定、否定")
        if not torch.isfinite(text).all() or torch.any(text.norm(dim=-1) == 0):
            raise ValueError("文本原型必须有限且非零")
        if not math.isfinite(float(temperature)) or float(temperature) <= 0:
            raise ValueError("固定温度须为有限正数")
        if type(feature_count) is not int or feature_count < 0:
            raise ValueError("数值特征维度须为非负整数")
        self.register_buffer("text", F.normalize(text, dim=-1))
        self.register_buffer("temperature", text.new_tensor(float(temperature)))
        self.feature_count = feature_count
        dimension = text.shape[-1]
        self.P_v = nn.Linear(dimension, dimension, bias=False, device=text.device)
        with torch.no_grad():
            self.P_v.weight.copy_(torch.eye(dimension, device=text.device))
        self.P_f = nn.Linear(feature_count, dimension, bias=False, device=text.device) if feature_count else None
        self.P_m = nn.Linear(feature_count, dimension, bias=False, device=text.device) if feature_count else None
        if feature_count:
            nn.init.zeros_(self.P_f.weight)
            nn.init.zeros_(self.P_m.weight)
        self.relations = nn.ModuleDict({key: Relation(priors[key], masks[key], key != "CY")
                                        for key in ("CC", "CY", "YY")})
        for key, shape in (("CC", (171, 171)), ("CY", (171, 21)), ("YY", (21, 21))):
            if self.relations[key].prior.shape != shape:
                raise ValueError("关系矩阵维度不符合171概念和21疾病")
        self.relations.to(text.device)
        self.b_Y = nn.Parameter(text.new_zeros(21), requires_grad=False)
        self.relations["CY"].requires_grad_(False)
        self.relations["YY"].requires_grad_(False)
        if auxiliary_count and feature_count:
            raise ValueError("辅助目标与分割输入不能同时启用")
        self.regressor = nn.Linear(dimension, auxiliary_count, device=text.device) if auxiliary_count else None

    def concepts(self, v, f=None, f_mask=None, *, regress=False):
        if v.ndim != 2 or v.shape[1] != self.text.shape[-1] or not torch.isfinite(v).all():
            raise ValueError("视觉向量维度或数值无效")
        h = self.P_v(v)
        if self.feature_count:
            shape = (v.shape[0], self.feature_count)
            if f is None or f_mask is None or f.shape != shape or f_mask.shape != shape:
                raise ValueError("E3需要同批标准化数值及有效性标记")
            if not torch.isfinite(f_mask).all() or torch.any((f_mask != 0) & (f_mask != 1)):
                raise ValueError("特征有效性标记须为0或1")
            if not torch.isfinite(f[f_mask.bool()]).all():
                raise ValueError("有效数值特征包含非有限值")
            filled = torch.where(f_mask.bool(), f, torch.zeros_like(f))
            h = h + self.P_f(filled) + self.P_m(f_mask.to(f.dtype))
        elif any(value is not None and value.shape != (v.shape[0], 0) for value in (f, f_mask)):
            raise ValueError("纯影像分支不接受数值特征输入")
        prototypes = self.text[:, 0] - self.text[:, 1]
        s = F.normalize(h, dim=-1) @ prototypes.T / self.temperature
        with torch.no_grad():
            s0 = F.normalize(v, dim=-1) @ prototypes.T / self.temperature
        r = s + 0.25 * (s.sigmoid() @ self.relations["CC"]())
        out = {"s": s, "s0": s0, "r": r, "p": r.sigmoid()}
        if regress:
            if self.regressor is None:
                raise ValueError("未启用 E2 训练回归头")
            out["f_hat"] = self.regressor(h)
        return out

    def freeze_concepts(self):
        self.regressor = None
        for module in (self.P_v, self.P_f, self.P_m, self.relations["CC"]):
            if module is not None:
                module.requires_grad_(False)
                module.eval()
        self.relations["CY"].requires_grad_(True)
        self.relations["YY"].requires_grad_(True)
        self.b_Y.requires_grad_(True)

    def disease(self, p):
        if p.ndim != 2 or p.shape[1] != 171 or not torch.isfinite(p).all():
            raise ValueError("疾病层需要171列有限预测概念")
        u = p.detach() @ self.relations["CY"]() + self.b_Y
        return u + 0.25 * (u.sigmoid() @ self.relations["YY"]())

    def penalty(self, key):
        return self.relations[key].penalty()
