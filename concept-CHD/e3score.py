# 2026-12-23 · 科研助手1-2 · B1 双响应评分、训练患者折外校准与数学概念读出
import math

import numpy as np
import torch
from scipy.linalg import solve
from torch import nn
from torch.nn import functional as F


def _check(flag, message):
    if not flag:
        raise ValueError(message)


def _support(support, reference):
    _check(isinstance(support, torch.Tensor) and support.shape == (171,)
           and support.dtype == torch.bool, "概念支持掩码必须为171维布尔张量")
    return support.to(device=reference.device)


def _macro(value, valid, weight):
    _check(value.shape == valid.shape and weight.shape == (len(value),), "损失维度无效")
    _check(torch.isfinite(value[valid]).all(), "有效损失非有限")
    weights = valid.to(value.dtype) * weight[:, None]
    mass = weights.sum(0)
    clean = torch.where(valid, value, 0.)
    present = mass > 0
    if not present.any():
        return clean.sum() * 0.
    return ((clean * weights).sum(0)[present] / mass[present]).mean()


def _threshold_values(thresholds, support, like):
    _check(thresholds["source"] == "train_patient_oof"
           and tuple(thresholds["order"]) == ("positive", "negative"),
           "门槛来源或方向顺序无效")
    mask = torch.as_tensor(thresholds["support"], device=like.device)
    t = torch.as_tensor(thresholds["values"], device=like.device, dtype=like.dtype).detach()
    _check(mask.dtype == torch.bool and torch.equal(mask, support[:134]) and int(mask.sum()) == 128
           and t.shape == (134, 2) and ((t >= .5) & (t <= 1 / .7 + 1.e-5)).all(),
           "门槛与支持轴不一致")
    return t


class Score(nn.Module):
    """B1 模式 3。两路方向响应产生方向 d、强度 h 和三态读出 x。"""

    def __init__(self, mode=3):
        super().__init__()
        _check(type(mode) is int and mode == 3, "B1 使用模式 3")
        self.mode = mode
        self.bias = nn.Parameter(torch.zeros(()))
        self.w1 = nn.Parameter(torch.zeros(()))
        self.w2 = nn.Parameter(torch.zeros(()))
        self.w3 = nn.Parameter(torch.zeros(()))

    def forward(self, a, b, support, *, thresholds=None):
        _check(isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)
               and a.ndim == 2 and a.shape == b.shape and a.shape[1] == 171,
               "两个响应须为 N×171 张量")
        _check(a.is_floating_point() and b.dtype == a.dtype and b.device == a.device,
               "响应须具有相同浮点类型和设备")
        _check(torch.isfinite(a).all() and torch.isfinite(b).all()
               and ((a >= -1) & (a <= 1)).all() and ((b >= -1) & (b <= 1)).all(),
               "响应须有限且处于 [-1, 1]")
        allowed = _support(support, a)[None, :]
        average = (a + b) / 2
        same = a * b > 0
        q = 1 - (a - b).abs() / 2
        # 保留端点值，端点梯度取零，避免 asin 导数无穷。
        interior = average.abs() < 1
        safe = torch.where(interior, average, 0.)
        d = torch.where(interior, (2 / math.pi) * safe.asin(), average.detach().sign())
        ad, bd = a.detach(), b.detach()
        rho = (self.bias + F.softplus(self.w1) * (ad.abs() + bd.abs()) / 2
               + F.softplus(self.w2) * ad * bd
               - F.softplus(self.w3) * (ad - bd).abs() / 2).sigmoid()
        h = q.detach() * rho
        h = torch.where(allowed, h.clamp(0, 1 - torch.finfo(a.dtype).eps), 0.)
        d = torch.where(allowed, d, 0.)
        q = torch.where(allowed, q, 0.)
        rho = torch.where(allowed, rho, 0.)
        alpha = 1 + h * (1 + d) / (1 - h)
        beta = 1 + h * (1 - d) / (1 - h)
        certain = allowed & same & (d.detach().abs() >= .5) & (h.detach() >= .7)
        with torch.no_grad():
            level = torch.minimum(d.abs() / .5, h / .7)
            v = torch.stack((torch.where(same & (d > 0), level, 0.),
                             torch.where(same & (d < 0), level, 0.)), dim=-1)
        if thresholds is not None:
            t = _threshold_values(thresholds, allowed[0], d)
            medical = allowed[:, :134] & (v[:, :134] >= t).any(-1)
            certain = torch.cat((medical, certain[:, 134:]), 1)
        state = torch.where(certain, d.detach().sign(), 0.)
        # 疾病损失沿方向回传，证据强度的参数由对应损失学习。
        x = torch.where(certain, state + (d - d.detach()), h.detach() * d)
        return dict(x=x, state=state, d=d, h=h, u=1 - h, m=h * d, v=v,
                    alpha=alpha, beta=beta, rho=rho, q=q)

    def loss(self, result, batch, support):
        rho, d, q = result["rho"], result["d"], result["q"]
        _check(isinstance(rho, torch.Tensor) and rho.shape == d.shape == q.shape
               and rho.ndim == 2 and rho.shape[1] == 171, "损失输入须为 N×171")
        allowed = _support(support, rho)
        weight = batch["patient_weight"].detach().to(rho)
        _check(weight.shape == (len(rho),) and torch.isfinite(weight).all()
               and (weight >= 0).all(), "患者权重须为有限非负向量")
        medical = batch["weak"].detach().to(rho)
        y = batch["m"].detach().to(rho)
        mask = batch["m_mask"].detach().to(rho)
        _check(medical.shape == (len(rho), 134) and y.shape == mask.shape == (len(rho), 37),
               "医学和数学监督维度无效")
        _check(torch.isfinite(medical).all() and ((medical == 0) | (medical == 1)).all(),
               "医学监督只接受记录阳性二元掩码")
        _check(torch.isfinite(mask).all() and (mask >= 0).all(), "数学监督掩码无效")
        valid = (mask > 0) & allowed[134:]
        _check(torch.isfinite(y[valid]).all() and ((y[valid] == 0) | (y[valid] == 1)).all(),
               "有效数学监督必须为二元值")
        clean_y = torch.where(valid, y, 0.)
        # 沿用 B1 的有符号目标，方向与参考一致性均停止梯度。
        math_target = d[:, 134:].detach().sign() * (2 * clean_y - 1)
        lm = _macro((rho[:, 134:] - math_target).square(), valid, weight)
        recorded = medical.bool() & allowed[:134]
        lc = _macro((rho[:, :134] - d[:, :134].detach().sign()).square(), recorded, weight)
        unlabeled = (~medical.bool()) & allowed[:134]
        lu = _macro((rho[:, :134] - q[:, :134].detach()).relu().square(), unlabeled, weight)
        total = .1 * lm + .02 * lc + .01 * lu
        _check(torch.isfinite(total), "不确定性总损失非有限")
        return total, dict(LM=lm, LC_positive=lc, LU=lu)


def _active(active, device):
    _check(isinstance(active, torch.Tensor) and active.dtype == torch.bool
           and active.shape == (37,) and int(active.sum()) == 31,
           "B1 数学轴须在 37 项中启用 31 项")
    return active.detach().to(device=device)


def _bins(p):
    return ((torch.maximum(p, 1 - p) - 0.5) * 20).long().clamp(0, 9)


def _table(p, error, valid, weight):
    indices = _bins(p)
    weights = valid.double() * weight[:, None]
    denominator = weights.sum(0)
    supported = denominator > 0
    rate = (weights * error).sum(0) / denominator.clamp_min(1e-12)
    counts = torch.zeros(31, 10, dtype=torch.float64)
    errors = torch.zeros_like(counts)
    counts.scatter_add_(1, indices.T, weights.T)
    errors.scatter_add_(1, indices.T, (weights * error).T)
    # 空箱向同一概念的总体错误率平滑，整列缺乏证据时保留完全未知。
    table = (errors + 2 * rate[:, None]) / (counts + 2)
    table[~supported] = 1
    return table, supported


class MathCalibrator(nn.Module):
    """只保留训练折估计的 31×10 张量，可随模型一起保存与恢复。"""

    def __init__(self, table):
        super().__init__()
        _check(table.shape == (31, 10) and torch.isfinite(table).all()
               and ((table >= 0) & (table <= 1)).all(), "校准表无效")
        self.register_buffer("table", table.detach().clone())

    @torch.no_grad()
    def forward(self, p):
        _check(isinstance(p, torch.Tensor) and p.ndim == 2 and p.shape[1] == 31
               and p.is_floating_point() and ((p >= 0) & (p <= 1)).all(),
               "冻结校准只接受 B×31 的有限数学概念概率")
        return self.table.to(p).gather(1, _bins(p).T).T.clamp(0, 1)


def _ridge(x, xh, ws, ys):
    # 各列分别按有效标注加权。最后一列为截距，免于岭惩罚。
    gram = torch.einsum("nd,nc,ne->cde", x, ws, x)
    regularizer = torch.eye(513, dtype=torch.float64)
    regularizer[-1, -1] = 0
    gram = gram + regularizer
    rhs = torch.einsum("nd,nc,nc->cd", x, ws, ys)
    coefficients = []
    for matrix, target in zip(gram, rhs):
        a = np.ascontiguousarray(matrix.numpy(), dtype=np.float64)
        b = np.ascontiguousarray(target.numpy(), dtype=np.float64)
        solution = solve(a, b, assume_a="pos", check_finite=True)
        _check(np.isfinite(solution).all(), "数学概念岭回归系数包含非有限值")
        denominator = np.linalg.norm(a) * np.linalg.norm(solution) + np.linalg.norm(b)
        residual = np.linalg.norm(a @ solution - b) / max(denominator, np.finfo(np.float64).tiny)
        _check(np.isfinite(residual) and residual <= 1e-10, "数学概念岭回归相对残差超过 1e-10")
        coefficients.append(solution)
    coefficient = torch.from_numpy(np.ascontiguousarray(coefficients, dtype=np.float64))
    return (xh @ coefficient.T).clamp(0, 1)


@torch.no_grad()
def calibrate(train, active, seed):
    """在 B1 训练折内按患者分三折，用 CT 编码拟合岭回归，再交叉估计错误率。"""
    active = _active(active, "cpu")
    v, m, mask, weight = (torch.as_tensor(train[name]).detach().to(device="cpu", dtype=torch.float64)
                          for name in ("v", "m", "m_mask", "patient_weight"))
    group = torch.as_tensor(train["patient_index"]).detach().cpu()
    _check(v.shape == (686, 512) and m.shape == mask.shape == (686, 37),
           "校准输入须为 686 份训练扫描的 512 维 CT 编码和 37 项数学概念")
    _check(group.shape == weight.shape == (686,) and not group.is_floating_point()
           and group.dtype != torch.bool, "训练患者索引或患者权重维度无效")
    _check(torch.isfinite(v).all() and torch.isfinite(mask).all() and (mask >= 0).all(),
           "训练 CT 或概念掩码包含无效数值")
    _check(torch.isfinite(weight).all() and (weight >= 0).all() and weight.sum() > 0,
           "患者权重须有限非负且总和为正")
    m, mask = m[:, active], mask[:, active]
    valid = (mask > 0) & (weight[:, None] > 0)
    _check(((m[valid] == 0) | (m[valid] == 1)).all(), "有监督数学概念必须有二元目标")
    y = torch.where(valid, m, torch.zeros_like(m))
    patients, inverse = torch.unique(group, sorted=True, return_inverse=True)
    _check(patients.numel() >= 3, "患者三折至少需要三个不同训练患者")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    order = torch.randperm(patients.numel(), generator=generator)
    patient_fold = torch.empty_like(order)
    patient_fold[order] = torch.arange(order.numel()) % 3
    fold = patient_fold[inverse]
    oof = torch.full_like(y, 0.5)
    oof_valid = torch.zeros_like(valid)
    for k in range(3):
        fit, held = fold != k, fold == k
        w = weight[fit]
        _check(w.sum() > 0, "留出后的训练患者权重为空")
        mean = (v[fit] * w[:, None]).sum(0) / w.sum()
        variance = ((v[fit] - mean).square() * w[:, None]).sum(0) / w.sum()
        scale = variance.sqrt().clamp_min(1e-6)
        x = torch.cat(((v[fit] - mean) / scale, torch.ones(int(fit.sum()), 1)), 1)
        xh = torch.cat(((v[held] - mean) / scale, torch.ones(int(held.sum()), 1)), 1)
        weights = mask[fit] * weight[fit, None]
        supported = weights.sum(0) > 0
        _check(supported.any(), "该训练折没有可拟合的数学概念")
        prediction = _ridge(x, xh, weights[:, supported], y[fit][:, supported])
        _check(torch.isfinite(prediction).all(), "CT 折外预测包含非有限值")
        held_rows, columns = torch.where(held)[0], torch.where(supported)[0]
        oof[held_rows[:, None], columns[None, :]] = prediction
        oof_valid[held] = valid[held] & supported[None, :]
    error = ((oof >= 0.5) != y.bool()).double()
    tables, supports = [], []
    for k in range(3):
        fit = fold != k
        table, supported = _table(oof[fit], error[fit], oof_valid[fit], weight[fit])
        tables.append(table)
        supports.append(supported)
    frozen_table = torch.stack(tables).mean(0).detach().clone()
    frozen_table[~torch.stack(supports).all(0)] = 1
    return MathCalibrator(frozen_table)


def strict_math(p, calibrator, active):
    """返回数学读出、三态、错误率估计，各为 N×37。仅双样本短测允许省略校准器。"""
    _check(p.ndim == 2 and p.shape[1] == 37 and p.is_floating_point()
           and ((p >= 0) & (p <= 1)).all(), "数学概念输入须为 N×37 的有限概率")
    active = _active(active, p.device)
    z = p.detach()
    uncertainty = torch.ones_like(p)
    if calibrator is None:
        _check(len(p) == 2, "正式 B1 需要冻结的数学校准器")
    else:
        uncertainty[:, active] = calibrator(z[:, active]).detach()
    _check(((uncertainty >= 0) & (uncertainty <= 1)).all(), "数学概念不确定度越界")
    yes, no = (1 - uncertainty) * z, (1 - uncertainty) * (1 - z)
    certain = (torch.maximum(yes, no) > uncertainty) & (yes != no)
    certain &= (uncertainty <= .15) & ((z >= .8) | (z <= .2))
    certain &= active
    state = torch.where(certain, (z >= .5).float() * 2 - 1, 0.)
    direction = 2 * p - 1
    straight = state + (direction - direction.detach()) * certain
    score = straight + torch.where(active & ~certain, (1 - uncertainty) * direction, 0.)
    return score * active, state, uncertainty
