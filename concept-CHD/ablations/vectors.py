# 2026-12-22 科研助手1-2，第二轮 E3 的患者特异概念向量与证据监督。
from types import MethodType

import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.nn import functional as F


def _with_features(net, v, f=None, f_mask=None, *, regress=False):
    # 保存本次 E3 已增强的输入。各批次各自保留，不在后续前向重新采样。
    out = type(net).concepts(net, v, f, f_mask, regress=regress)
    filled = torch.where(f_mask.bool(), f, torch.zeros_like(f))
    out["vector_input"] = torch.cat((v, filled, f_mask.to(v.dtype)), 1).detach()
    return out


def _back(x, factor):
    return x.detach() + factor * (x - x.detach())


class ConceptVectors(nn.Module):
    def __init__(self, arm, selected, disease):
        super().__init__()
        self.arm = arm
        self.register_buffer("selected", selected)
        self.register_buffer("disease", disease)
        # 共享 96 维特征。每个概念分别生成 16 维正、负向量，
        # 对应概念经 CC 修正的分数单独进入该概念的上下文。
        self.features = nn.Linear(512 + 323 * 2, 96)
        self.context = nn.Linear(96, 159 * 32)
        self.score_weight = nn.Parameter(torch.empty(159, 32).uniform_(-.1, .1))
        self.classifier = nn.Linear(159 * 16, 20, bias=arm == "B4")
        if arm == "B3":
            self.probability = nn.Linear(32, 1)
        else:
            self.alpha = nn.Linear(32, 1)
            self.beta = nn.Linear(32, 1)
            # 两个证据头均从正截距开始，降低 ReLU 初始整列失活的风险。
            nn.init.constant_(self.alpha.bias, .1)
            nn.init.constant_(self.beta.bias, .1)

    def forward(self, o, back):
        z = F.leaky_relu(self.features(o["vector_input"]))
        score = (o["r"].index_select(1, self.selected) / 2).tanh()
        context = self.context(z).reshape(-1, 159, 32)
        context = F.leaky_relu(context + score.unsqueeze(-1) * self.score_weight)
        if self.arm == "B3":
            logit = self.probability(context).squeeze(-1)
            p = logit.sigmoid()
            o["vector_prediction"] = dict(p=p, logit=logit)
        else:
            a = 1 + self.alpha(context).squeeze(-1).relu()
            b = 1 + self.beta(context).squeeze(-1).relu()
            p = a / (a + b)
            o["vector_prediction"] = dict(p=p, alpha=a, beta=b, u=2 / (a + b))
        positive, negative = context.chunk(2, dim=-1)
        mixed = p.unsqueeze(-1) * positive + (1 - p.unsqueeze(-1)) * negative
        if self.arm == "C3":
            # 公共分量 (正+负)/2 减半，方向分量 (p-.5)*(正-负) 保持不变。
            mixed = mixed - .25 * (positive + negative)
        q = self.classifier(_back(mixed, back).flatten(1))
        return q.new_zeros((len(q), 21)).index_copy(1, self.disease, q)


def attach(net, arm, tr=None):
    if arm not in ("B3", "B4", "B5", "C3"):
        raise ValueError("概念向量实验编号无效")
    if hasattr(net, "reader") or "concepts" in vars(net):
        raise ValueError("请在 E3 原概念模型上安装一次向量读出")
    if not net.second or net.feature_count != 323 or net.P_v.in_features != 512:
        raise ValueError("需要第二轮 512 维 CT 和 323 项分割特征")
    if not torch.equal(net.input_axis, net.direction_support):
        raise ValueError("需启用全部受支持概念")
    selected = torch.where(net.input_axis)[0]
    if len(selected) != 159 or int((selected < 134).sum()) != 128:
        raise ValueError("需要 128 个医学概念和 31 个数学概念")
    disease = net.relations["CY"].columns.unique(sorted=True)
    if disease.tolist() != sorted(j for js in net.group_js for j in js):
        raise ValueError("疾病轴需停用 DAA")
    with torch.random.fork_rng(devices=[]):
        net.reader = ConceptVectors(arm, selected, disease).to(net.b_Y)
    net.concepts = MethodType(_with_features, net)
    return net.reader


def predict(net, o, raw, b):
    # 仅取同批前向结果。b 留作上层的统一接口，疾病预测不读取任何标签。
    back = net.spec["back"]
    if back != .1:
        raise ValueError("向量实验需要疾病梯度系数 0.1")
    q = net.reader(o, back)
    if net.reader.arm == "B4":
        return q
    x = ((_back(raw, back) - net.cy_mu) / net.cy_sd) * net.input_axis
    o["x"] = x
    q = q + net.drop(x * net.spec["gain"]) @ net.relations["CY"]() + net.b_Y
    q = q + net.cfg["yy_scale"] * (q.sigmoid() @ net.relations["YY"]())
    return q.index_fill(1, q.new_tensor([net.daa], dtype=torch.long), 0.)


def _targets(net, b):
    selected = net.reader.selected
    recorded = b["weak"] > 0
    valid = b["m_mask"] > 0
    mask = torch.cat((recorded, valid), 1).index_select(1, selected)
    m = torch.where(valid, b["m"], 0.)
    labels = torch.cat((recorded.to(m.dtype), m), 1).index_select(1, selected)
    weights = mask * b["patient_weight"][:, None]
    return labels, weights


def _macro(values, weights):
    mass = weights.sum(0)
    means = (values * weights).sum(0) / mass.clamp_min(1.e-12)
    return means.sum() / (mass > 0).sum().clamp_min(1)


def loss(net, o, b, epoch):
    ev = o["vector_prediction"]
    y, w = _targets(net, b)
    y = y.to(ev["p"].dtype)
    if net.reader.arm == "B3":
        terms = F.binary_cross_entropy_with_logits(ev["logit"], y, reduction="none")
        parts = {"vector_bce": _macro(terms, w)}
    else:
        a, beta = ev["alpha"], ev["beta"]
        fit = (a + beta).digamma() - torch.where(y.bool(), a, beta).digamma()
        # 去掉真类证据后，KL(Beta(错误浓度,1) || Beta(1,1)) 为下式。
        wrong = torch.where(y.bool(), beta, a)
        kl = wrong.log() + wrong.reciprocal() - 1
        anneal = min(1., max(0., (epoch - 1) / 10.))
        terms = fit + anneal * kl
        parts = dict(vector_digamma=_macro(fit, w), vector_kl=_macro(kl, w),
                     vector_anneal=terms.new_tensor(anneal))
    parts["vector_C_positive"] = _macro(terms[:, :128], w[:, :128])
    parts["vector_M"] = _macro(terms[:, 128:], w[:, 128:])
    return _macro(terms, w), parts


@torch.no_grad()
def summary(net, o, b):
    ev = o["vector_prediction"]
    labels, w = _targets(net, b)
    p = ev["p"]
    if not all(torch.isfinite(t).all() for t in ev.values()):
        raise ValueError("概念向量预测含非有限值")

    def describe(sl, mask):
        prob = p[:, sl][mask]
        row = dict(n=int(prob.numel()))
        if prob.numel():
            row.update(p_mean=float(prob.mean()), p_sd=float(prob.std(unbiased=False)),
                       p_ge_half=float((prob >= .5).float().mean()))
            if "u" in ev:
                row.update(u_mean=float(ev["u"][:, sl][mask].mean()),
                           alpha_active=float((ev["alpha"][:, sl][mask] > 1).float().mean()),
                           beta_active=float((ev["beta"][:, sl][mask] > 1).float().mean()))
        return row

    recorded = w[:, :128] > 0
    valid = w[:, 128:] > 0
    result = dict(arm=net.reader.arm, C_recorded=describe(slice(0, 128), recorded),
                  C_unrecorded=describe(slice(0, 128), ~recorded),
                  M_valid=describe(slice(128, None), valid))
    # 每个数学概念独立按患者权重评价。仅双类有效的列进入宏均值。
    scores = {"auc": [], "ap": []}
    if "u" in ev:
        scores["error_auc_by_u"] = []
    for j in range(128, 159):
        keep = w[:, j] > 0
        y = labels[keep, j].bool()
        prob, weight = p[keep, j], w[keep, j]
        if y.any() and (~y).any():
            scores["auc"].append(roc_auc_score(y.numpy(), prob.numpy(), sample_weight=weight.numpy()))
            scores["ap"].append(average_precision_score(y.numpy(), prob.numpy(), sample_weight=weight.numpy()))
        if "u" in ev:
            error = (prob >= .5) != y
            if error.any() and (~error).any():
                scores["error_auc_by_u"].append(roc_auc_score(
                    error.numpy(), ev["u"][keep, j].numpy(), sample_weight=weight.numpy()))
    result["M_macro"] = {k: dict(columns=len(v), mean=float(sum(v) / len(v)) if v else None)
                         for k, v in scores.items()}
    return result
