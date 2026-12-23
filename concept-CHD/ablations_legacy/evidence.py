# 2026-12-23 先心代码助手1-2。E1/E3 双响应证据不确定性消融。
import math

import torch
from torch import nn

from e3score import _macro, _support


class Evidence(nn.Module):
    """只替换共享证据估计与监督。训练和复核时 epoch 均从 1 计数。"""

    def __init__(self):
        super().__init__()
        self.mode = 3
        self.epoch = 1
        self.a = nn.Linear(2, 1, device="cpu")
        self.b = nn.Linear(2, 1, device="cpu")
        for layer in (self.a, self.b):
            nn.init.normal_(layer.weight, 0., 1.)

    def forward(self, a, b, support, *, thresholds=None):
        if thresholds is not None or a.ndim != 2 or a.shape != b.shape or a.size(1) != 171:
            raise ValueError("证据消融使用两组 171 维响应和固定门槛")
        support = _support(support, a)
        avg = (a + b) / 2
        same = a * b > 0
        interior = avg.abs() < 1
        safe = torch.where(interior, avg, 0.)
        d = torch.where(interior, (2 / math.pi) * safe.asin(), avg.detach().sign())
        d = torch.where(support, d, 0.)

        # 双头共享所有概念的参数。证据目标不沿响应输入回传。
        pair = torch.stack((a.detach(), b.detach()), -1)
        alpha = 1 + torch.where(support, self.a(pair).squeeze(-1).relu(), 0.)
        beta = 1 + torch.where(support, self.b(pair).squeeze(-1).relu(), 0.)
        u = 2 / (alpha + beta)
        h = 1 - u
        q = torch.where(support, 1 - (a - b).abs() / 2, 0.)
        certain = support & same & (d.detach().abs() >= .5) & (h.detach() >= .7)
        state = torch.where(certain, d.detach().sign(), 0.)
        x = torch.where(certain, state + (d - d.detach()), h.detach() * d)
        level = torch.minimum(d.abs() / .5, h / .7)
        v = torch.stack((torch.where(same & (d > 0), level, 0.),
                         torch.where(same & (d < 0), level, 0.)), dim=-1)
        return dict(x=x, state=state, d=d, h=h, u=u, m=h*d, v=v,
                    alpha=alpha, beta=beta, rho=h, q=q)

    def loss(self, result, batch, support):
        if self.epoch < 1:
            raise ValueError("轮次必须从 1 开始")
        a, b = result["alpha"], result["beta"]
        support = _support(support, a)
        weight = batch["patient_weight"]
        pos = batch["weak"].bool() & support[:134]
        valid = (batch["m_mask"] > 0) & support[134:]
        t = torch.cat((pos.float(), torch.where(valid, batch["m"], 0.)), 1)
        fit = (a + b).digamma() - t * a.digamma() - (1 - t) * b.digamma()
        err = torch.where(t.bool(), b, a)
        kl = (err + 1.e-7).log() + (1 - err) / (err + 1.e-7)
        term = fit + min(1., (self.epoch - 1) / 10) * kl
        lm = _macro(term[:, 134:], valid, weight)
        lc = _macro(term[:, :134], pos, weight)
        # 未记录的医学概念仅约束冲突时过高的证据强度。
        excess = result["h"][:, :134] - result["q"][:, :134].detach()
        lu = _macro(excess.relu().square(), (~pos) & support[:134], weight)
        return .1 * lm + .02 * lc + .01 * lu, dict(LM=lm, LC_positive=lc, LU=lu)


def install(net):
    """在第二轮模型构造后、创建优化器前调用，保留原模型的随机流。"""
    if not net.second or not hasattr(net, "direction_score"):
        raise ValueError("证据消融需要第二轮双响应模型")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        for trial in range(1, 65):
            head = Evidence()
            if min(float(layer.bias.detach()) for layer in (head.a, head.b)) > 0:
                head.init_draw = trial
                break
        else:
            raise ValueError("证据双头初始化失败")
    net.direction_score = head.to(net.direction_support.device)
    return net
