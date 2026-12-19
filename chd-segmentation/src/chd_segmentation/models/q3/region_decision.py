# 2026-12-19｜先心代码助手6｜按类别转换及六邻接共同决定修改
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
import torch
from torch import nn
from torch.nn import functional as F

from ..q_route1.events import CLASSES
from .region_geometry import measure


@dataclass
class Regions:
    points: np.ndarray
    ids: np.ndarray
    sizes: np.ndarray
    source: np.ndarray
    target: np.ndarray
    features: np.ndarray
    before: dict
    after: dict


def _components(points, pairs):
    ids = np.empty(len(points), np.int32)
    count = 0
    for value in np.unique(pairs):
        select = pairs == value
        local = points[select]
        local = local - local.min(0)
        mask = np.zeros(local.max(0)+1, bool)
        index = tuple(local.T)
        mask[index] = True
        groups, number = ndimage.label(mask, ndimage.generate_binary_structure(3, 1))
        ids[select] = groups[index] + count - 1
        count += number
    return ids


def describe(base, proposal, ct, spacing):
    """输入同网格 ImageCHD 原生类别。所有分块去重后统一调用。"""
    if base.shape != proposal.shape or base.ndim != 3 or ct.shape != base.shape:
        raise ValueError('分割与影像尺寸不一致')
    for array in (base, proposal):
        if array.dtype.kind not in 'iu' or array.min() < 0 or array.max() > 7:
            raise ValueError('仅接受原生八类分割')
    points = np.argwhere(base != proposal)
    if not len(points):
        return None
    ix = tuple(points.T)
    ids = _components(points, base[ix]*8 + proposal[ix])
    sizes = np.bincount(ids)
    order = np.argsort(ids, kind='stable')
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    first = order[starts]
    source = base[ix][first].astype(np.int64)
    target = proposal[ix][first].astype(np.int64)
    coords = points[order]
    dims = (np.maximum.reduceat(coords, starts, axis=0) -
            np.minimum.reduceat(coords, starts, axis=0) + 1)*spacing
    before, after = [measure(seg, ct, spacing, points, ids, sizes) for seg in (base, proposal)]
    old, new = (np.column_stack(list(row.values())) for row in (before, after))
    intensity = ct[ix].astype(np.float64)
    mean = np.bincount(ids, weights=intensity)/sizes
    std = np.sqrt(np.maximum(0, np.bincount(ids, weights=intensity**2)/sizes-mean**2))
    unit = np.eye(8)
    values = np.column_stack((unit[source], unit[target], np.log1p(sizes), dims,
                              mean, std, old, new, new-old)).astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError('非有限区域特征')
    return Regions(points, ids, sizes, source, target, values, before, after)


def dice_changes(base, truth, regions, unknown=()):
    """仅供训练。按每块单独写回后的真实 Dice 差监督，忽略缺标。"""
    if truth.shape != base.shape or truth.dtype.kind not in 'iu' or truth.min() < -1 or truth.max() > 7:
        raise ValueError('真值网格或标签无效')
    if any(k not in range(1, 8) for k in unknown):
        raise ValueError('未知类别编号无效')
    valid = truth >= 0
    if unknown:
        valid &= (truth != 0) & ~np.isin(truth, unknown)
    ix = tuple(regions.points.T)
    idx = regions.ids
    weights = valid[ix]
    count = np.bincount(idx, weights=weights, minlength=len(regions.sizes))
    matrix = np.bincount(truth[valid]*8+base[valid], minlength=64).reshape(8, 8)
    den = matrix.sum(0)+matrix.sum(1)
    tp = matrix.diagonal()
    delta = np.zeros((len(count), 8), np.float32)

    def dice(hits, total):
        return np.divide(2*hits, total, out=np.ones_like(hits, dtype=float), where=total > 0)

    old = dice(tp, den)
    for label, sign in [(regions.source, -1), (regions.target, 1)]:
        matches = np.bincount(idx, weights=weights & (truth[ix] == label[idx]))
        delta[np.arange(len(count)), label] = dice(tp[label]+sign*matches, den[label]+sign*count)-old[label]
    for key in unknown:
        delta[:, key] = 0
    return delta[:, 1:]


class RegionJudge(nn.Module):
    """净收益或七结构分项判断。训练集标准化参数随模型保存。"""

    def __init__(self, width, per_class=False):
        super().__init__()
        self.register_buffer('center', torch.zeros(width))
        self.register_buffer('scale', torch.ones(width))
        self.register_buffer('calculated', torch.tensor(False))
        self.layers = nn.Sequential(nn.Linear(width, 48), nn.ReLU(), nn.Dropout(.18),
                                    nn.Linear(48, 14 if per_class else 2))

    @torch.no_grad()
    def fit_statistics(self, training):
        if not self.training or len(training) < 2 or not torch.isfinite(training).all():
            raise ValueError('标准化需要有效训练样本')
        std, mean = torch.std_mean(training, dim=0)
        self.center.copy_(mean)
        self.scale.copy_(std.clamp_min(.025))
        self.calculated.fill_(True)

    def forward(self, x):
        if not self.calculated:
            raise RuntimeError('尚未加载训练集标准化参数')
        return self.layers(((x-self.center)/self.scale).clamp(-4, 4))

    def loss(self, x, changes):
        logits = self(x)
        if changes.shape != (len(x), 7) or not torch.isfinite(changes).all():
            raise ValueError('需要七类有效收益标签')
        if logits.shape[1] == 2:
            changes = changes.sum(1, keepdim=True)
        mass = changes.abs().sum(1)
        positive = mass > 0
        if not positive.any():
            return logits.sum()*0
        targets = torch.cat((changes.relu(), (-changes).relu()), 1)/mass[:, None].clamp_min(1e-15)
        weight = (mass/mass[positive].median()).sqrt().clamp(max=8)
        return (F.cross_entropy(logits, targets, reduction='none')*weight).mean()


@torch.no_grad()
def decide(base, regions, judges, threshold, limit=128):
    """单独返回决策记录，原有诊断 findings 与连接状态保持独立。"""
    if not -1 <= threshold <= 1 or limit < 0 or not judges:
        raise ValueError('需要有效阈值、记录上限和已训练判断模型')
    info = dict(schema='q3-a-region-v1', threshold=float(threshold),
                coordinate_order='array_index', regions=[], count=0, accepted=0, omitted=0)
    result = base.copy()
    if regions is None:
        return result, info
    score = region_scores(regions, judges)
    take = score > threshold
    selected = take[regions.ids]
    result[tuple(regions.points[selected].T)] = regions.target[regions.ids[selected]]
    info.update(count=len(take), accepted=int(take.sum()), omitted=max(0, len(take)-limit))
    first = np.full(len(take), len(regions.ids), np.int64)
    np.minimum.at(first, regions.ids, np.arange(len(regions.ids)))
    for i in np.argsort(-regions.sizes, kind='stable')[:limit]:
        info['regions'].append(dict(
            first_index=regions.points[first[i]].tolist(), voxels=int(regions.sizes[i]),
            source=CLASSES[regions.source[i]], target=CLASSES[regions.target[i]],
            score=float(score[i]), accepted=bool(take[i]),
            before={k:float(v[i]) for k,v in regions.before.items()},
            after={k:float(v[i]) for k,v in regions.after.items()}))
    return result, info


@torch.no_grad()
def region_scores(regions, judges):
    scores = []
    for model in judges:
        if model.training:
            raise ValueError('预测必须使用 eval 模式')
        x = torch.as_tensor(regions.features, device=model.center.device)
        gain, harm = model(x).softmax(1).chunk(2, dim=1)
        scores.append((gain-harm).sum(1).cpu().numpy())
    score = np.mean(scores, axis=0)
    if not np.isfinite(score).all():
        raise ValueError('无效收益分数')
    return np.clip(score, -1., 1.)


def refine_case(model, judges, entry, row, base, candidates, threshold, limit=128):
    """独立的工作网格入口。诊断规则需另行根据最终分割重新计算。"""
    from .refinement import propose
    from .l1.space import local_affine

    if row['geometry_policy'] != 'matching_affine_author_spacing':
        raise ValueError('仅支持 ImageCHD 工作坐标')
    if row['case_id'] != entry['case_id']:
        raise ValueError('病例身份不匹配')
    affine = local_affine(entry, (0, 0, 0), row)
    metric = affine[:3, :3].T @ affine[:3, :3]
    if not np.allclose(metric, np.diag(np.diag(metric)), atol=1e-6):
        raise ValueError('几何核验需要正交的毫米采样轴')
    image = entry['image']
    proposal = propose(model, image, base, candidates)
    # 此入口需要原始灰度的同网格采样，不把归一化训练通道解释为原始 CT。
    regions = describe(base, proposal, entry['raw_ct_zyx'], np.sqrt(np.diag(metric)))
    result, info = decide(base, regions, judges, threshold, limit)
    info.update(case_id=entry['case_id'], coordinate_order='working_zyx',
                space='author_local_mm', patient_ras_verified=False,
                affine=affine.tolist(), diagnostic_status='insufficient_evidence')
    for record in info['regions']:
        record['first_mm'] = (affine @ [*record['first_index'], 1])[:3].tolist()
    return result, info
