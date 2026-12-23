# 2026-12-23 科研助手1-2。D 系列中心化、阳性重权、亚型重权与双输入疾病预测。
import torch
from torch.nn import functional as F

from e3model import E3
from ablations_d import fusion
from ablations_d.interventions import DiseaseStudy

READERS = {55: "direct", 56: "compact", 57: "concept",
           58: "direct", 59: "compact", 60: "concept", 62: "joint", 63: "joint"}
RARE = ("AAOCA", "DSVC", "RAA", "AAH", "PAS")
ARMS = {f"D1-{n:02d}" for n in (0, 26, 55, 56, 57, 58, 59, 60, 62, 63)}
ARMS |= {f"D2-{n:02d}" for n in (0, 8, 28, *range(50, 64))}


class Paired(E3):
    def __init__(self, data, cfg, seed, cal, smoke, arm):
        if arm not in ARMS or cfg.second != arm.startswith("D2-"):
            raise ValueError("编号与基线不一致")
        super().__init__(data, cfg, seed, cal, smoke=smoke)
        n = int(arm[-2:])
        train = data["splits"][0]
        enhanced = n in (58, 59, 60, 61, 63)
        self.center = self.second and (enhanced or n in (8, 50, 53, 54))
        power = self.second and (enhanced or n in (28, 50, 51, 53))
        subtype = self.second and (enhanced or n in (28, 50, 52, 54))
        self.reweight = power or subtype
        self.flip_validation = False
        self.code = 26 if not self.second and (enhanced or n == 26) else 28 if self.reweight else 0
        if self.reweight:
            baseline = self.pos_factor.clone()
            DiseaseStudy._swap_weights(self, train, smoke)
            if not power:
                self.pos_factor.copy_(baseline)
            if not subtype:
                self.rare.fill_(1.)
        self.spec.update(arm=arm, centering="all" if self.center else "source" if self.second else "target",
                         positive_power=.25 if power or not self.second else .5,
                         subtype_power=.25 if subtype or not self.second else 0.,
                         binary_aux=.1 if self.code == 26 else 0.,
                         rare_aux=.1 if n == 61 else 0., positive_factors=self.pos_factor.tolist(),
                         subtype_weights=self.rare.tolist())
        if n == 61:
            self.rare_js = [data["diseases"].index(k) for k in RARE]
            w = train["patient_weight"][:, None]
            t = train["y"][:, self.rare_js]
            pos, neg = (t * w).sum(0), ((1 - t) * w).sum(0)
            if not smoke and (pos.min() <= 0 or neg.min() <= 0):
                raise ValueError("目标疾病支持不足")
            mult = torch.ones_like(pos) if smoke else (neg / pos).sqrt().clamp(max=8)
            self.register_buffer("rare_multiplier", mult)
            self.spec.update(rare_names=RARE, rare_multiplier=mult.tolist(), rare_mass=pos.tolist())
        fusion.install(self, train, READERS.get(n, "none"), seed)

    def forward(self, batch):
        out = super().forward(batch)
        if self.center:
            s = out["s"]
            shift = (s.sigmoid() - self.mu) @ self.relations["CC"]()
            r = s + self.cfg["cc_scale"] * shift
            r = torch.cat((r[:, :134], r[:, 134:] + self.offset * self.active), 1)
            out.update(r=r, p=r.sigmoid())
        return out

    def predict(self, out, batch, addon=None):
        if addon is not None:
            raise ValueError("并联读出不能叠加外部接口")
        return fusion.predict(self, out, batch)

    def study_disease(self, batch, q, original):
        if self.reweight:
            loss = DiseaseStudy._weighted(self, batch, q)
        elif self.code == 26:
            return DiseaseStudy.study_disease(self, batch, q, original)
        else:
            return original(self, batch, q)
        if self.training and self.spec["rare_aux"]:
            # 使用逐病的原始分数做辅助监督。主任务仍按同组任一真实亚型命中。
            t = batch["y"][:, self.rare_js]
            w = batch["patient_weight"][:, None] * torch.where(t.bool(), self.rare_multiplier, self.cfg["neg"])
            errors = F.binary_cross_entropy_with_logits(q[:, self.rare_js], t, reduction="none")
            loss = loss + self.spec["rare_aux"] * ((errors * w).sum(0) / w.sum(0)).mean()
        return loss
