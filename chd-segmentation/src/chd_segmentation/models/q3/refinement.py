# 2026-12-19｜先心代码助手6｜冻结 r2，训练末级三维修正分支。
from itertools import product

import numpy as np
import torch
from torch import nn

from ..q_route1.events import CLASSES
from .dataset import native_labels


class LocalRefiner(nn.Module):
    """传入专用于推理的 r2 实例，保存时仅保存 correction 的参数。"""

    def __init__(self, base, prepared):
        super().__init__()
        self.native = native_labels(prepared)
        self.ct_mean = float(prepared['plan']['foreground_intensity_properties_per_channel']['0']['mean'])
        if prepared['dataset'] != 'imagechd' or tuple(self.native) != CLASSES[:8]:
            raise ValueError('当前修正分支要求 ImageCHD 原生八类顺序')
        head = base.seg_outputs[-1]
        if (head.in_channels, head.out_channels) != (16, len(CLASSES)):
            raise ValueError('r2 输出层不匹配')
        self.base = base.requires_grad_(False).eval()
        self.correction = nn.Sequential(
            nn.Conv3d(16, 8, 1), nn.LeakyReLU(.1),
            nn.Conv3d(8, 8, 3, padding=1), nn.LeakyReLU(.1),
            nn.Conv3d(8, 16, 1))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)
        self.correction.to(head.weight)

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    @torch.no_grad()
    def decode(self, image):
        skips = []
        h = image
        for block in self.base.conv_blocks_context:
            h = block(h)
            skips.append(h)
        for up, block, skip in zip(self.base.upsample_layers,
                                   self.base.conv_blocks_localization,
                                   reversed(skips[:-1]), strict=True):
            h = block(torch.cat((up(h), skip), dim=1))
        return h

    def logits(self, features, correction=None):
        # 冻结投影层权重，保留输入梯度。未标注的三类静脉并入原生背景。
        branch = self.correction if correction is None else correction
        raw = self.base.seg_outputs[-1](features + branch(features))
        bg = torch.cat((raw[:, :1], raw[:, 8:]), 1).float().logsumexp(1, keepdim=True)
        return torch.cat((bg, raw[:, 1:8].float()), 1)

    def forward(self, image):
        return self.logits(self.decode(image))


def partial_loss(logits, labels, unknown=()):
    """原生标签 -1 不监督，背景允许属于逐例未标注结构。"""
    if (logits.shape[1] != 8 or labels.shape != logits[:, 0].shape or
            labels.dtype != torch.long or labels.min() < -1 or labels.max() > 7 or
            any(k not in range(1, 8) for k in unknown)):
        raise ValueError('原生标签或缺标集合无效')
    valid = labels >= 0
    selected = logits.gather(1, labels.clamp_min(0).unsqueeze(1)).squeeze(1)
    if unknown:
        allowed = logits[:, [0, *sorted(set(unknown))]].logsumexp(1)
        selected = torch.where(labels == 0, allowed, selected)
        for k in unknown:
            valid &= labels != k
    if not valid.any():
        raise ValueError('当前区域没有有效的监督体素')
    return (logits.logsumexp(1) - selected)[valid].mean()


def editable_boxes(candidates, shape):
    """工作网格 ZYX 半开区间，保持原裁剪中心及半体素约定。"""
    shape = np.asarray(shape, dtype=np.int64)
    if shape.shape != (3,) or np.any(shape <= 0):
        raise ValueError('工作网格尺寸无效')
    seen = set()
    for candidate in candidates:
        center = np.asarray(candidate.start, dtype=np.int64) + candidate.crop_size // 2
        lo, hi = np.maximum(center - 96, 0), np.minimum(center + 96, shape)
        key = tuple(lo), tuple(hi)
        if np.all(hi > lo) and key not in seen:
            seen.add(key)
            yield key


def edit_tiles(candidates, shape):
    """同一 96³ 核心只处理一次。外侧 16 个体素提供上下文。"""
    boxes = list(editable_boxes(candidates, shape))
    indices = set()
    for lo, hi in boxes:
        indices.update(product(*(range(a // 96, (b - 1) // 96 + 1)
                                 for a, b in zip(lo, hi))))
    for index in sorted(indices, key=lambda i: tuple(np.clip(
            np.multiply(i, 96)-16, 0, np.maximum(0, np.asarray(shape)-128)))):
        lo = np.multiply(index, 96)
        hi = np.minimum(lo + 96, shape)
        mask = np.zeros(hi - lo, dtype=bool)
        for left, right in boxes:
            a, b = np.maximum(lo, left), np.minimum(hi, right)
            if np.all(a < b):
                mask[tuple(map(slice, a - lo, b - lo))] = True
        start = np.clip(lo - 16, 0, np.maximum(0, np.asarray(shape) - 128))
        yield tuple(start), tuple(map(slice, lo, hi)), tuple(map(slice, lo-start, hi-start)), mask


@torch.no_grad()
def propose(model, image, base, candidates):
    """接收预处理后的单通道 ZYX 工作图像和同网格原生基座标签。"""
    if model.training or image.shape != (1, *base.shape) or base.ndim != 3:
        raise ValueError('需要 eval 模式及对齐的工作网格')
    if base.dtype.kind not in 'iu' or base.min() < 0 or base.max() > 7:
        raise ValueError('基座应为原生八类标签')
    output = base.copy()
    ref = next(model.correction.parameters())
    previous = None
    for start, dst, src, valid in edit_tiles(candidates, base.shape):
        if start != previous:
            box = tuple(slice(i, i+128) for i in start)
            patch = torch.as_tensor(np.array(image[(0, *box)], copy=True), device=ref.device, dtype=ref.dtype)
            padding = [n for dim in reversed(patch.shape) for n in (0, 128-dim)]
            batch = torch.nn.functional.pad(patch, padding)[None, None]
            logits = model(batch)[0]
            if not torch.isfinite(logits).all():
                raise ValueError('局部分割输出非有限')
            labels = logits.argmax(0).byte().cpu().numpy()
            previous = start
            del logits
        output[dst][valid] = labels[src][valid]
    return output
