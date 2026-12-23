# 2026-12-23 先心代码助手1-2。D 系列共用概念主干，所有新增通路止于概念层。
from dataclasses import replace

import torch
from torch import nn

from e3model import A4, B2, E3


# 特征字典中的 LV、RV、LA、RA、MYO 体积，单位 mL。按编号定位，勿用原表列号。
VOLUMES = ("F002", "F014", "F026", "F038", "F050")
ARMS = frozenset(
    [f"D{family}-{i:02d}" for family in (1, 2) for i in range(7)]
    + ["D2-14", "D2-15", "D2-16"]
)


class DNetwork(E3):
    def __init__(self, data, arm, seed, calibrator, smoke):
        if arm not in ARMS:
            raise ValueError(f"未知 D 配置 {arm}")
        second = arm.startswith("D2-")
        profile = replace(B2 if second else A4, name=arm)
        super().__init__(data, profile, seed, calibrator, smoke)
        code = int(arm[-2:])
        self.arm = arm
        self.readout = "logit" if second != (code == 1) else "prob"
        self.spec.update(readout=self.readout, arm=arm)
        self.ct_residual = self.volume_residual = self.gate = self.self_residual = None
        width = int(self.input_axis.sum())
        if width != 159:
            raise ValueError("D 系列需要 159 个有效概念")
        if code in (3, 4, 5):
            keys = list(data["features"])
            if len(keys) != 323 or len(set(keys)) != 323 or not set(VOLUMES) <= set(keys):
                raise ValueError("五项体积字段缺失或重复")
            self.register_buffer("volume_index", torch.tensor([keys.index(k) for k in VOLUMES]))

        # 不消耗基线的遮蔽和 dropout 随机流。线性残差均从零起步。
        with torch.random.fork_rng(devices=[]):
            def zero(layer):
                nn.init.zeros_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
                return layer

            if code in (2, 4, 5):
                self.ct_residual = zero(nn.Linear(512, width, bias=False))
            if code in (3, 4, 5):
                self.volume_residual = zero(nn.Linear(5, width, bias=False))
            if code == 5:
                # 每例每概念各有两个倍率。只看该概念修正前的分数，零初始化时倍率为 1。
                self.gate = nn.ParameterList([nn.Parameter(torch.zeros(2, width)) for _ in range(2)])
            if code == 6:
                # 159×258 + 258×159 + 159 = 159×(512+5)，与 04 等参数。
                # 仅末层置零，避免两层同时为零导致无法学习。
                self.self_residual = nn.Sequential(
                    nn.Linear(width, 258, bias=False), nn.GELU(), zero(nn.Linear(258, width))
                )
        self.residual_parameters = sum(
            p.numel() for mod in (self.ct_residual, self.volume_residual, self.gate, self.self_residual)
            if mod is not None for p in mod.parameters()
        )
        if code in (4, 6) and self.residual_parameters != width * 517:
            raise ValueError("参数量对照不匹配")

    def concepts(self, v, f=None, f_mask=None, *, regress=False):
        out = super().concepts(v, f, f_mask, regress=regress)
        if self.volume_residual is not None:
            # E3.forward 已对数值及其有效位同步遮蔽，直接复用同一次抽样。
            values = f.index_select(1, self.volume_index)
            valid = f_mask.index_select(1, self.volume_index).bool()
            out["_volumes"] = torch.where(valid, values, torch.zeros_like(values))
        return out

    def forward(self, batch):
        out = super().forward(batch)
        if not self.residual_parameters:
            return out
        r = out["r"]
        if self.self_residual is not None:
            delta = self.self_residual(r[:, self.input_axis])
        else:
            ct = self.ct_residual(batch["v"]) if self.ct_residual is not None else None
            vol = self.volume_residual(out.pop("_volumes")) if self.volume_residual is not None else None
            if self.gate is not None:
                gain = 2 * (self.gate[0] * r[:, None, self.input_axis] + self.gate[1]).sigmoid()
                delta = gain[:, 0] * ct + gain[:, 1] * vol
            elif ct is None:
                delta = vol
            elif vol is None:
                delta = ct
            else:
                delta = ct + vol
        correction = torch.zeros_like(r)
        correction[:, self.input_axis] = delta
        out["r"] = r + correction
        out["p"] = out["r"].sigmoid()
        return out

    def response(self, out):
        # 保留 D2 原三态诊断和证据损失所需的全部字段。父类 refresh、predict
        # 都从这里取实际 CY 输入，因此两者共享同一训练均值、SD 下限与轴。
        response = super().response(out)
        if self.readout == "logit":
            return out["r"]
        if self.second:
            return out["p"] * self.input_axis
        return response


def build(data, arm, seed, calibrator, smoke):
    """D1 沿用 A4，D2 沿用 B2。D2-14 至 16 的损失开关由训练入口处理。"""
    return DNetwork(data, arm, seed, calibrator, smoke)
