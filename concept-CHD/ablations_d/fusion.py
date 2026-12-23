# 2026-12-23 先心代码助手1-2。D 系列疾病层并联读出，仅直接图像分支使用冻结 CT。
import math

import torch
from torch import nn
from torch.nn import functional as F


KINDS = ("none", "direct", "compact", "concept", "joint")
IMAGE = ("direct", "compact", "joint")
SD_FLOOR = 1.e-6
HIDDEN = 32


def install(net, train, kind, seed):
    """在创建优化器前调用一次。train 仅提供本次拟合折，CT 已由上游冻结。"""
    if kind not in KINDS or hasattr(net, "reader"):
        raise ValueError("未知融合方式或已有 reader")
    if net.input_axis.shape != (171,) or int(net.input_axis.sum()) != 159:
        raise ValueError("需要 159 个有效概念")
    if net.b_Y.shape != (21,) or not 0 <= net.daa < 21:
        raise ValueError("疾病轴或停用列异常")
    readout = getattr(net, "readout", net.spec.get("readout", "logit" if net.second else "prob"))
    if readout not in ("logit", "prob"):
        raise ValueError("融合对照只接受连续 logit 或概率")
    net.fusion_kind = kind
    net.fusion_readout = readout
    net.register_buffer("fusion_js", torch.arange(21, device=net.b_Y.device) != net.daa)
    reader = net.reader = nn.ParameterDict()
    width = 671 if kind == "joint" else 512 if kind in IMAGE else 159 if kind == "concept" else 0
    if kind in IMAGE:
        v = train["v"].detach()
        if v.ndim != 2 or v.shape[1] != 512 or len(v) < 2 or not torch.isfinite(v).all():
            raise ValueError("拟合折冻结 CT 必须为有限的 N×512 张量")
        net.register_buffer("fusion_mu", v.mean(0).to(net.b_Y))
        net.register_buffer("fusion_sd", v.std(0, unbiased=False).clamp_min(SD_FLOOR).to(net.b_Y))
    hidden = kind in ("compact", "concept", "joint")
    if hidden:
        # 输入先除以根号宽度，第一层权重按单位方差初始化。局部生成器不推进主训练随机流。
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        reader["projection"] = nn.Parameter(torch.randn(width, HIDDEN, generator=generator).to(net.b_Y))
        reader["bias"] = nn.Parameter(net.b_Y.new_zeros(HIDDEN))
    if width:
        reader["output"] = nn.Parameter(net.b_Y.new_zeros(HIDDEN if hidden else width, 20))
    n = sum(p.numel() for p in reader.parameters())
    net.residual_parameters = getattr(net, "residual_parameters", 0) + n
    net.spec.update(fusion=kind, fusion_parameters=n, fusion_width=width,
                    fusion_hidden=HIDDEN if hidden else 0, fusion_readout=readout,
                    fusion_sd_floor=SD_FLOOR if kind in IMAGE else None,
                    fusion_train_n=len(train["v"]) if kind in IMAGE else None,
                    fusion_activation="gelu" if hidden else None,
                    fusion_seed=int(seed) if hidden else None,
                    fusion_input_divisor=({"concept": math.sqrt(318), "image": math.sqrt(1024)}
                                          if kind == "joint" else math.sqrt(width) if width else None),
                    fusion_output_divisor=math.sqrt(HIDDEN) if hidden else None)
    return net


def predict(net, out, batch, *, disable_image=False):
    """保留原 CY 输入与一次 dropout；增量在 YY 之前进入 20 个有效病种。"""
    raw = net.response(out)
    x = raw.detach() + net.spec["back"] * (raw - raw.detach())
    out["x"] = x = ((x - net.cy_mu) / net.cy_sd) * net.input_axis
    dropped = net.drop(x)
    q = dropped @ net.relations["CY"]() + net.b_Y
    kind = net.fusion_kind
    if kind in ("concept", "joint") or (kind in IMAGE and not disable_image):
        if kind == "joint":
            # 两种模态各分一半输入尺度。置零图像时不重新缩放概念，也不消除瓶颈偏置。
            concepts = dropped[:, net.input_axis] / math.sqrt(2 * 159)
            image = (x.new_zeros(len(x), 512) if disable_image else
                     (batch["v"].detach() - net.fusion_mu) / net.fusion_sd)
            signal = torch.cat((concepts, image / math.sqrt(2 * 512)), dim=1)
        else:
            if kind == "concept":
                signal = dropped[:, net.input_axis]
            else:
                signal = (batch["v"].detach() - net.fusion_mu) / net.fusion_sd
            signal = signal / math.sqrt(signal.shape[1])
        if kind != "direct":
            signal = F.gelu(signal @ net.reader["projection"] + net.reader["bias"]) / math.sqrt(HIDDEN)
        delta = torch.zeros_like(q)
        delta[:, net.fusion_js] = signal @ net.reader["output"]
        q = q + delta
    return q + net.cfg["yy_scale"] * (q.sigmoid() @ net.relations["YY"]())


@torch.no_grad()
def recompute(net, out, batch, *, disable_image=False):
    """独立复核评估态公式，不使用 predict、response 或已缓存的 x、疾病输出。"""
    if net.training:
        raise ValueError("疾病分数重建要求 eval 模式")
    raw = out["r"] if net.fusion_readout == "logit" else out["p"]
    z = (raw - net.cy_mu) / net.cy_sd
    z = z.masked_fill(~net.input_axis, 0.)
    base = z @ net.relations["CY"]() + net.b_Y
    kind = net.fusion_kind
    if kind != "none" and not (disable_image and kind in ("direct", "compact")):
        if kind == "joint":
            feature = z.new_zeros(len(z), 671)
            feature[:, :159] = z[:, net.input_axis] / math.sqrt(318)
            if not disable_image:
                feature[:, 159:] = ((batch["v"] - net.fusion_mu) / net.fusion_sd) / 32.
        elif kind == "concept":
            feature = z[:, net.input_axis] / math.sqrt(159)
        else:
            feature = ((batch["v"] - net.fusion_mu) / net.fusion_sd) / math.sqrt(512)
        if kind in ("compact", "concept", "joint"):
            h = torch.mm(feature, net.reader["projection"]) + net.reader["bias"]
            feature = F.gelu(h) / math.sqrt(32)
        js = [j for j in range(21) if j != net.daa]
        base[:, js] += torch.mm(feature, net.reader["output"])
    return base + net.cfg["yy_scale"] * torch.mm(torch.sigmoid(base), net.relations["YY"]())
