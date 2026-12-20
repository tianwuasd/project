import math

import torch
from torch.nn import functional as F


# 2026-12-18，GPT-6，先心代码助手4：缺失标签只屏蔽直接监督，患者权重参与各自分母。
def _weights(logits, targets, mask, patient_weight):
    if logits.ndim != 2 or targets.shape != logits.shape or mask.shape != logits.shape:
        raise ValueError("标签、权重及logits形状不一致")
    if patient_weight.shape != (logits.shape[0],):
        raise ValueError("患者权重须与批量一致")
    if not torch.isfinite(logits).all() or not torch.isfinite(mask).all() or not torch.isfinite(patient_weight).all():
        raise ValueError("logits和监督权重须为有限值")
    if torch.any(mask < 0) or torch.any(patient_weight < 0):
        raise ValueError("监督权重不能为负数")
    weights = mask * patient_weight[:, None]
    active = weights > 0
    if torch.any((targets[active] != 0) & (targets[active] != 1)):
        raise ValueError("有效二元标签只能为0或1")
    clean = torch.where(active, targets, torch.zeros_like(targets))
    return F.binary_cross_entropy_with_logits(logits, clean, reduction="none"), weights


def _columns(logits, targets, mask, patient_weight):
    values, weights = _weights(logits, targets, mask, patient_weight)
    denominator = weights.sum(dim=0)
    active = denominator > 0
    if not active.any():
        return None
    return ((values * weights).sum(dim=0)[active] / denominator[active]).mean()


def _coefficient(value):
    if not math.isfinite(float(value)) or value < 0:
        raise ValueError("损失系数须为有限非负数")


def weak_bce(logits, weak, patient_weight):
    if torch.any((weak != 0) & (weak != 1)):
        raise ValueError("弱阳性掩码须为0或1")
    values, weights = _weights(logits, torch.ones_like(weak), weak, patient_weight)
    if weights.sum() > 0:
        return (values * weights).sum() / weights.sum()
    return None


def stage1(relations, out, batch, weak_weight=0.1, reg=0.001, keep=0.0, *, parts=None):
    for coefficient in (weak_weight, reg, keep):
        _coefficient(coefficient)
    r, patient_weight = out["r"], batch["patient_weight"]
    if r.ndim != 2 or r.shape[1] != 171 or batch["weak"].shape != (r.shape[0], 134):
        raise ValueError("概念损失需要134医学概念和37数学概念")
    weak = batch["weak"]
    terms = []
    mathematical = _columns(r[:, 134:], batch["m"], batch["m_mask"], patient_weight)
    if mathematical is not None:
        terms.append(mathematical)
    positive = weak_bce(r[:, :134], weak, patient_weight)
    if weak_weight > 0 and positive is not None:
        terms.append(weak_weight * positive)
    if not terms:
        return None
    penalty = reg * relations["CC"].penalty()
    loss = sum(terms) + penalty
    if parts is not None:
        parts.update(mathematical=mathematical, medical=None if positive is None else weak_weight * positive,
                     regularization=penalty)
    if keep > 0:
        values = (out["s"][:, :134] - out["s0"][:, :134].detach()).square()
        weights = (1 - weak) * patient_weight[:, None]
        if weights.sum() > 0:
            retained = keep * (values * weights).sum() / weights.sum()
            loss = loss + retained
            if parts is not None:
                parts["keep"] = retained
    return loss


def stage2(relations, q, batch, reg=0.001, *, parts=None):
    _coefficient(reg)
    if q.ndim != 2 or q.shape[1] != 21:
        raise ValueError("疾病损失需要21列疾病logits")
    # 全训练集的病种双类资格由数据层固定在y_weight，不按当前小批量重选。
    data = _columns(q, batch["y"], batch["y_weight"], batch["patient_weight"])
    if data is None:
        return None
    penalty = reg * (relations["CY"].penalty() + relations["YY"].penalty())
    if parts is not None:
        parts.update(disease=data, regularization=penalty)
    return data + penalty


def auxiliary_loss(prediction, batch):
    target, mask, patient_weight = batch["f"], batch["f_mask"], batch["patient_weight"]
    if prediction.ndim != 2 or target.shape != prediction.shape or mask.shape != prediction.shape:
        raise ValueError("辅助回归预测、目标与掩码形状不一致")
    if patient_weight.shape != (prediction.shape[0],):
        raise ValueError("辅助回归患者权重须与批量一致")
    if any(value.device != prediction.device for value in (target, mask, patient_weight)):
        raise ValueError("辅助回归输入须位于同一设备")
    if not torch.isfinite(mask).all() or torch.any((mask != 0) & (mask != 1)):
        raise ValueError("辅助回归有效性掩码须为有限0或1")
    if not torch.isfinite(patient_weight).all() or torch.any(patient_weight < 0):
        raise ValueError("辅助回归患者权重须为有限非负数")
    weights = mask * patient_weight[:, None]
    if not torch.isfinite(weights).all():
        raise ValueError("辅助回归有效权重包含非有限值")
    active = weights > 0
    if not torch.isfinite(prediction[active]).all() or not torch.isfinite(target[active]).all():
        raise ValueError("辅助回归有效位置的预测和目标须为有限值")
    denominator = weights.sum(dim=0)
    columns = denominator > 0
    if not columns.any():
        return None
    clean_prediction = torch.where(active, prediction, torch.zeros_like(prediction))
    clean_target = torch.where(active, target, torch.zeros_like(target))
    values = F.smooth_l1_loss(clean_prediction, clean_target, reduction="none")
    return ((values * weights).sum(dim=0)[columns] / denominator[columns]).mean()


def population_loss(p, patient_weight, intervals):
    if p.ndim != 2 or patient_weight.shape != (p.shape[0],):
        raise ValueError("群体概率和患者权重形状不一致")
    if not torch.isfinite(p).all() or torch.any((p < 0) | (p > 1)):
        raise ValueError("群体项接收sigmoid后的有限概率")
    if not torch.isfinite(patient_weight).all() or torch.any(patient_weight < 0):
        raise ValueError("群体患者权重须为有限非负数")
    terms = []
    for column, rows, low, high in intervals:
        if type(column) is not int or not 0 <= column < p.shape[1]:
            raise ValueError("群体约束概念列无效")
        if not math.isfinite(float(low)) or not math.isfinite(float(high)) or not 0 <= low <= high <= 1:
            raise ValueError("群体概率区间无效")
        if len(rows) != len(set(rows)) or any(type(row) is not int or not 0 <= row < p.shape[0] for row in rows):
            raise ValueError("群体行索引重复或越界")
        if not rows:
            continue
        indices = torch.tensor(rows, device=p.device, dtype=torch.long)
        weights = patient_weight[indices]
        if weights.sum() > 0:
            mean = (p[indices, column] * weights).sum() / weights.sum()
            terms.append(F.relu(low - mean).square() + F.relu(mean - high).square())
    return torch.stack(terms).mean() if terms else None
