# 2026-12-23 科研助手1-2 · 两轮 E3 主模型。保留原 ConceptModel 的旧冻结接口。
from dataclasses import dataclass

import torch
from torch import nn

from e3metrics import GROUPS
from e3score import Score, strict_math
from model import ConceptModel


@dataclass(frozen=True)
class Profile:
    name: str
    second: bool
    warm: bool
    full: bool = True
    sets: bool = True
    addon: object = None
    vector: bool = False
    use_cy: bool = True


A4 = Profile("A4", second=False, warm=True)
B1 = Profile("B1", second=True, warm=False)
B2 = Profile("B2", second=True, warm=False)


def profile(name):
    if name in ("A4", "B1", "B2"):
        return {"A4": A4, "B1": B1, "B2": B2}[name]
    if not name or name not in ("A1", "A2", "A3", "B3", "B4", "B5",
                                "C1", "C2", "C3", "C4", "C5"):
        raise ValueError("未知的 E3 配置")
    from ablations import recipe
    return recipe(name, A4, B1)


def _flags(keys, names):
    return torch.tensor([key in names for key in keys], dtype=torch.bool)


def _weights(net, tr, smoke):
    # 两轮同用有记录、同组单阳性或全阴性的训练子集估计历史基础统计。
    factors = []
    rare = torch.ones(21)
    for js in net.group_js:
        y = tr["y"][:, js]
        w = tr["patient_weight"]
        selected = (tr["y_weight"][:, js] > 0).all(1) & (y.sum(1) <= 1)
        mass = (w.double()[:, None] * selected[:, None] * y).sum(0)
        pos = mass.sum()
        neg = (w.double() * selected).sum() - pos
        if smoke:
            factors.append(1.)
        else:
            if not (pos > 0 and neg > 0):
                raise ValueError("训练组缺少正例或负例")
            factors.append(float((neg / pos) ** .25))
            if not net.second and len(js) > 1:
                r = torch.where(mass > 0, (pos / mass.clamp_min(1.e-12)) ** .25, 0.)
                rare[js] = (r * pos / (mass * r).sum()).float()
    net.register_buffer("rare", rare)
    net.register_buffer("pos_factor", torch.tensor(factors))
    if net.second:
        # B1 全训练集分别计算存在比例与亚型偏置，同组多阳性均分质量。
        with torch.no_grad():
            for j, js in enumerate(net.group_js):
                y = tr["y"][:, js]
                cnt = y.sum(1)
                pos = cnt > 0
                if not smoke:
                    net.pos_factor[j] = (w[~pos].sum() / w[pos].sum()) ** .5
                mass = (y * w[:, None] / cnt.clamp_min(1)[:, None]).sum(0)
                net.b_Y[js] = ((mass + .5) / (w[~pos].sum() + .5)).log()


class E3(ConceptModel):
    """疾病层仅在本类中接收梯度缩放后的概念，原始冻结训练不受影响。"""

    def __init__(self, data, profile, seed, calibrator=None, smoke=False, *,
                 with_features=True, require_calibration=True):
        tr, plan = data["splits"][0], data["plan"]
        names, labels = list(data["concepts"]), list(data["diseases"])
        if list(plan["concepts"]) != names or list(plan["diseases"]) != labels:
            raise ValueError("三表与标签轴不一致")
        if len(set(names)) != 171 or set(labels) != {k for group in GROUPS for k in group} | {"DAA"}:
            raise ValueError("概念或疾病编号不匹配")
        torch.manual_seed(seed)
        width = 323 if with_features else 0
        super().__init__(data["text"], data["temperature"], width, plan["prior"], plan["allowed"])
        self.requires_grad_(True)
        self.profile, self.second, self.seed = profile, profile.second, seed
        self.group_js = [[labels.index(k) for k in g] for g in GROUPS]
        self.daa = labels.index("DAA")
        self.spec = dict(back=.1, gain=1., mode=3 if profile.second else 0)
        self.cfg = dict(cc_scale=.25, yy_scale=.25, neg=.4)
        self.drop = nn.Dropout(.2)
        self.f_drop = .5
        self.register_buffer("keep", ~_flags(names[:134], {"C239", "C242", "C246", "C248"}))
        self.register_buffer("seen", _flags(names[:134], plan["seen"]))
        self.register_buffer("active", _flags(names[134:], plan["active"]))
        medical = _flags(names[:134], plan["support"])
        if (medical.sum() != 128 or self.active.sum() != 31 or self.seen.sum() != 48
                or (medical & ~self.keep).any() or (self.seen & ~medical).any()):
            raise ValueError("新三表要求 128 个有支持医学概念、31 个数学概念和 48 个有训练阳性的医学概念")
        self.register_buffer("direction_support", torch.cat([medical, self.active]))
        self.register_buffer("input_axis", self.direction_support.clone())
        valid_y = torch.arange(21) != self.daa
        allowed = dict(CC=self.input_axis[:, None] & self.input_axis[None, :],
                       CY=self.input_axis[:, None] & valid_y[None, :],
                       YY=valid_y[:, None] & valid_y[None, :])
        for key, layer in self.relations.items():
            mask = allowed[key]
            if key != "CY":
                mask.fill_diagonal_(False)
            strength = torch.as_tensor(plan["strength"][key], dtype=layer.delta.dtype)
            if (not torch.equal(torch.as_tensor(plan["allowed"][key], dtype=torch.bool), mask)
                    or layer.prior[~mask].count_nonzero() or strength.shape != mask.shape
                    or not ((strength >= 0) & (strength <= 1)).all()
                    or layer.prior_edges.count_nonzero() != {"CC": 274, "CY": 84, "YY": 88}[key]):
                raise ValueError("三表开放位置、初值或支持度异常 " + key)
            layer.register_buffer("strength", strength[layer.rows, layer.columns])
        if self.P_v.in_features != 512 or (width and tr["f"].shape[1] != width):
            raise ValueError("图像或测量输入维度不符")
        if not width and ("f" in tr or "f_mask" in tr):
            raise ValueError("纯 CT 分支不允许分割测量或有效性标记")
        w = tr["m_mask"] * tr["patient_weight"][:, None]
        rate = (tr["m"] * w).sum(0) / w.sum(0).clamp_min(1.e-12)
        rate = torch.where((rate > 0) & (rate < 1), rate, torch.full_like(rate, .5))
        self.offset = nn.Parameter(rate.logit())
        for key, n in (("mu", 171), ("cy_mu", 171), ("cy_sd", 171), ("reference", 134)):
            self.register_buffer(key, torch.zeros(n))
        _weights(self, tr, smoke)
        if self.second:
            if not smoke and require_calibration and calibrator is None:
                raise ValueError("B1 正式运行需要训练折校准器")
            self.calibrator = calibrator
            self.direction_score = Score(3)
            for key in ("mu0", "mur", "sd0", "sdr"):
                self.register_buffer("direction_" + key, torch.zeros(134))
            # 直接父子边用于弱派生与次序监督，传播始终使用新 CC。
            parents = torch.as_tensor(data["cc_parent"])[:134, :134] > 0
            src, dst = torch.where(parents & self.seen[:, None] & self.keep[None, :])
            self.register_buffer("src", src)
            self.register_buffer("dst", dst)

    def forward(self, batch):
        if self.feature_count:
            values, mask = batch["f"], batch["f_mask"]
            if self.training and self.f_drop:
                retain = torch.rand_like(values) >= self.f_drop
                values, mask = values * retain, mask * retain
            out = self.concepts(batch["v"], values, mask)
        else:
            out = self.concepts(batch["v"])
        s = out["s"]
        p0, cc = s.sigmoid(), self.relations["CC"]()
        if self.second:
            # B1 按来源列中心化数学概念。
            x = torch.cat((p0[:, :134], p0[:, 134:] - self.mu[134:]), 1)
            r = s + self.cfg["cc_scale"] * (x @ cc)
        else:
            # A4 只对指向数学概念的修正项进行中心化。
            change = torch.cat((p0 @ cc[:, :134], (p0 - self.mu) @ cc[:, 134:]), 1)
            r = s + self.cfg["cc_scale"] * change
        r = torch.cat((r[:, :134], r[:, 134:] + self.offset * self.active), 1)
        out.update(r=r, p=r.sigmoid())
        return out

    def response(self, out):
        p = out["p"]
        if not self.second:
            return p * self.input_axis
        a = ((out["s0"][:, :134] - self.direction_mu0) / (2 * self.direction_sd0)).tanh()
        b = ((out["r"][:, :134] - self.direction_mur) / (2 * self.direction_sdr)).tanh()
        ev = self.direction_score(torch.cat((a, 2 * out["s"][:, 134:].sigmoid() - 1), 1),
                                  torch.cat((b, 2 * p[:, 134:] - 1), 1), self.direction_support)
        scores, state, uncertainty = strict_math(p[:, 134:], self.calibrator, self.active)
        unknown = (ev["state"][:, :134] == 0) & self.keep
        out.update(direction_evidence=ev, state=torch.cat((ev["state"][:, :134], state), 1),
                   direction=torch.cat((ev["d"][:, :134] * unknown, (2 * p[:, 134:] - 1) * self.active), 1),
                   uncertainty=torch.cat((ev["u"][:, :134].detach(), uncertainty), 1))
        # B2 同样记录三态及证据损失。训练统计和疾病预测都读取 CC 后的连续分数。
        if self.profile.name == "B2":
            return out["r"]
        return torch.cat((ev["x"][:, :134], scores), 1)

    @torch.no_grad()
    def refresh(self, train, addon=None):
        self.eval()
        self.mu.copy_(self(train)["s"].sigmoid().mean(0))
        out = self(train)
        self.reference.copy_((out["r"][:, :134] / .5).mean(0))
        if self.second:
            for suffix, z in (("0", out["s0"]), ("r", out["r"])):
                z = z[:, :134]
                getattr(self, "direction_mu" + suffix).copy_(z.mean(0))
                getattr(self, "direction_sd" + suffix).copy_(z.std(0, unbiased=False).clamp_min(.05))
        values = self.response(out)
        if not self.second:
            values = values[train["y_weight"].any(1)]
        if not len(values):
            raise ValueError("没有可计算概念统计量的训练样本")
        self.cy_mu.copy_(values.mean(0))
        self.cy_sd.copy_(values.std(0, unbiased=False).clamp_min(.05))
        if addon and not self.profile.vector:
            addon.refresh(self, out, values, train)

    def predict(self, out, batch, addon=None):
        raw = self.response(out)
        if addon:
            return addon.predict(self, out, raw, batch)
        x = raw.detach() + self.spec["back"] * (raw - raw.detach())
        out["x"] = x = ((x - self.cy_mu) / self.cy_sd) * self.input_axis
        q = self.drop(x) @ self.relations["CY"]() + self.b_Y
        return q + self.cfg["yy_scale"] * (q.sigmoid() @ self.relations["YY"]())
