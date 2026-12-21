# 2026-12-19｜先心代码助手6｜病例交叉训练与区域净收益
from copy import deepcopy
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform
import torch
from torch import nn

from ...artifacts.store import file_digest
from .refinement import partial_loss
from .region_decision import RegionJudge, describe, dice_changes
from .space import source_index_affine


class IntensityJudge(RegionJudge):
    """保留转换方向、体积、范围和 CT 均值方差，排除双方案几何测量。"""
    def forward(self, x):
        return super().forward(x[:, :22])


class CorrectionHeads(nn.Module):
    def __init__(self, refiner):
        super().__init__()
        self.main = refiner.correction
        self.experts = nn.ModuleList([deepcopy(self.main) for _ in range(2)])
        self.judge = RegionJudge(79, per_class=True)
        # 固定物理尺度，无跨进程统计量漂移或使用验证数据拟合。
        units = [100, 200, 1, 200, 1, 1, 1] + [1, 10, 20, 1, 20, 20]*2
        self.judge.scale.copy_(torch.tensor([1]*16+[6, 20, 20, 20, 300, 150]+units*3))
        self.judge.center[20] = refiner.ct_mean
        self.judge.calculated.fill_(True)
        self.intensity = IntensityJudge(22, per_class=True)
        self.intensity.scale.copy_(self.judge.scale[:22])
        self.intensity.center.copy_(self.judge.center[:22])
        self.intensity.calculated.fill_(True)
        self.register_buffer('intensity_threshold', torch.tensor(1.))
        self.register_buffer('threshold', torch.tensor(1.))
        self.register_buffer('calibrated', torch.tensor(False))

    def fields(self, refiner, sample):
        device = self.judge.center.device
        image = torch.from_numpy(sample['image']).to(device)[None, None]
        labels = torch.as_tensor(sample['labels'], device=device, dtype=torch.long)[None]
        unknown, fold = sample['unknown'], sample['fold']
        features = refiner.decode(image)
        with torch.no_grad():
            # 专家 i 只学第 i 折。生成审核样本使用另一折，主分支不参与。
            alt = refiner.logits(features, self.experts[1-fold])[0].argmax(0).byte().cpu().numpy()
            base = sample['base']
            alt[~sample['edit']] = base[~sample['edit']]
            regions = describe(base, alt, sample['ct'], sample['spacing'])
        if regions is None:
            gain = sum(p.sum()*0 for head in (self.judge, self.intensity) for p in head.parameters())
        else:
            changes = dice_changes(base, sample['labels'], regions, unknown)
            x = torch.as_tensor(regions.features, device=device)
            y = torch.as_tensor(changes, device=device)
            gain = (self.judge.loss(x, y) + self.intensity.loss(x, y))*.5
        main = partial_loss(refiner.logits(features), labels, unknown)
        expert = partial_loss(refiner.logits(features, self.experts[fold]), labels, unknown)
        return dict(refine=(main, 1), crossfit=(expert, 1), benefit=(gain, 1))


def raw_volume(row, entry, key):
    path = Path(row[key])
    if file_digest(path) != row['sha256'][key]:
        raise ValueError('原始影像或标签摘要不符')
    image = nib.load(path)
    if tuple(image.shape) != tuple(entry['source_shape_xyz']):
        raise ValueError('原始影像尺寸不符')
    return np.asanyarray(image.dataobj)


def projection(coarse, box):
    # 不在原压缩缓存或父模型张量上原地修改。
    block = coarse[(slice(None), slice(None), *box)][0]
    values = block[:8].clone()
    values[0] += block[8:].sum(0)
    return values.numpy()


def image_patch(image, start):
    box = tuple(slice(a, a+128) for a in start)
    patch = np.array(image[(0, *box)], dtype=np.float32, copy=True)
    return np.pad(patch, [(0, 128-n) for n in patch.shape])


def training_tile(entry, row, coarse, tile, fold):
    start, _, src, valid = tile
    box = tuple(slice(a, a+128) for a in start)
    edit = np.zeros((128,)*3, bool)
    edit[src] = valid
    label = np.full(edit.shape, -1, np.int16)
    base = np.zeros(edit.shape, np.uint8)
    data = entry['label'][box]
    inside = tuple(slice(n) for n in data.shape)
    label[inside] = data
    label[~edit] = -1
    unknown = tuple(entry['unknown_classes'])
    patient = row['patient']
    if not ((label >= 0) & ~np.isin(label, unknown)).any():
        return dict(patient=patient, empty=True)
    base[inside] = projection(coarse, box).argmax(0)
    mapping = source_index_affine(entry, start)
    spacing = np.linalg.norm(np.asarray(entry['working_affine'])[:3,:3] @ mapping[:3,:3], axis=0)
    ct = affine_transform(raw_volume(row, entry, 'image'), mapping, output_shape=edit.shape,
                          output=np.float32, order=1, mode='nearest', prefilter=False)
    return dict(patient=patient, empty=False, reference={}, fold=fold,
                geometry=dict(counts=dict(refine=1, crossfit=1, benefit=1)),
                image=image_patch(entry['image'], start), labels=label, edit=edit,
                base=base, ct=ct, spacing=spacing, unknown=unknown)
