# 2026-12-23 科研助手1-2。疾病损失、组内选择、训练组织及未记录监督。
import torch
from torch import nn
import torch.nn.functional as F

from e3model import E3


class DiseaseStudy(E3):
    def __init__(self, data, cfg, seed, calibrator, smoke):
        super().__init__(data, cfg, seed, calibrator, smoke=smoke)
        self.code = int(cfg.name[-2:])
        if self.code not in range(26, 33):
            raise ValueError("疾病训练对照编号有误")
        self.diseases = list(data["diseases"])
        self.flip_schedule = self.code == 30
        self.flip_validation = self.code == 29
        self.spec.update(arm=cfg.name, readout="logit" if self.second else "prob",
                         swap_schedule=self.flip_schedule, swap_validation=self.flip_validation)
        train = data["splits"][0]
        if self.code == 26:
            self.spec["binary_aux"] = .1
        if self.code == 27:
            self.multi = [js for js in self.group_js if len(js) > 1]
            # 新分支只接收同一份标准化概念。初始存在偏置按各组原始偏置求和。
            self.reader = nn.ParameterDict({
                "gate": nn.Parameter(torch.zeros(int(self.input_axis.sum()), len(self.multi))),
                "bias": nn.Parameter(torch.stack([self.b_Y[js].detach().logsumexp(0) for js in self.multi]))
            })
            self.residual_parameters = sum(p.numel() for p in self.reader.parameters())
            self.spec["gate"] = "separate_presence_conditional_subtype"
        if self.code == 28:
            self._swap_weights(train, smoke)
            self.spec.update(positive_exponent=.25 if self.second else .5,
                             subtype_exponent=.25 if self.second else 0.,
                             pos_factor=self.pos_factor.tolist(), subtype_factor=self.rare.tolist())
        if self.code == 31:
            self.spec.update(training_negative=.2, validation_negative=.4)
        if self.code == 32:
            edges = [(r["source"], r["target"]) for r in data["plan"]["ledger"]
                     if r["matrix"] == "YY" and r["strong"] and r["allowed"] and r["initial"] > 0]
            if sorted(edges) != [("ToF", "PS"), ("ToF", "VSD")]:
                raise ValueError("疾病定义来源异常")
            self.components = [(self.diseases.index(src), self.diseases.index(dst)) for src, dst in edges]
            self.spec.update(component_weight=.05, component_pairs=edges, training_only=True,
                             eligible_rows=[int(((train["y"][:, i] == 1) & (train["y"][:, j] == 0)).sum())
                                            for i, j in self.components])

    @torch.no_grad()
    def _swap_weights(self, train, smoke):
        # 每条路线保留原统计人群、初始化偏置、采样与标签。只交换两项加权指数。
        self.rare.fill_(1)
        if smoke:
            return
        w = train["patient_weight"].double()
        for i, js in enumerate(self.group_js):
            t = train["y"][:, js].double()
            n = t.sum(1)
            eligible = (torch.ones_like(n, dtype=torch.bool) if self.second else
                        (train["y_weight"][:, js] > 0).all(1) & (n <= 1))
            pm = w[eligible & (n > 0)].sum()
            nm = w[eligible & (n == 0)].sum()
            self.pos_factor[i] = (nm / pm) ** (.25 if self.second else .5)
            if self.second and len(js) > 1:
                mass = (w[:, None] * t / n.clamp_min(1)[:, None]).sum(0)
                raw = torch.where(mass > 0, (pm / mass.clamp_min(1.e-12)) ** .25, 0.)
                self.rare[js] = (raw * pm / (mass * raw).sum()).float()

    def response(self, out):
        standard = super().response(out)
        return out["r"] if self.second else standard

    def _hierarchy(self, x):
        sub = x @ self.relations["CY"]() + self.b_Y
        gate = x[:, self.input_axis] @ self.reader["gate"] + self.reader["bias"]
        l = sub.clone()
        for j, js in enumerate(self.multi):
            l[:, js] = F.log_softmax(sub[:, js], dim=1) + gate[:, j:j+1]
        return l + self.cfg["yy_scale"] * (l.sigmoid() @ self.relations["YY"]())

    def predict(self, out, batch, addon=None):
        if self.code != 27:
            return super().predict(out, batch, addon)
        x = self.response(out)
        x = x.detach() + self.spec["back"] * (x - x.detach())
        out["x"] = ((x - self.cy_mu) / self.cy_sd) * self.input_axis
        return self._hierarchy(self.drop(out["x"]))

    @torch.no_grad()
    def reconstructed(self, out):
        x = ((out["r" if self.second else "p"] - self.cy_mu) / self.cy_sd) * self.input_axis
        raw = x @ self.relations["CY"]() + self.b_Y
        z = raw.clone()
        for j, js in enumerate(self.multi):
            presence = x[:, self.input_axis] @ self.reader["gate"][:, j] + self.reader["bias"][j]
            z[:, js] = raw[:, js] + (presence - raw[:, js].logsumexp(1))[:, None]
        return z + self.cfg["yy_scale"] * (z.sigmoid() @ self.relations["YY"]())

    def study_disease(self, batch, q, original):
        if self.code == 28 or (self.code == 29 and not self.training) or (self.code == 31 and self.training):
            return self._weighted(batch, q)
        loss = original(self, batch, q)
        if not self.training:
            return loss
        t, w = batch["y"], batch["patient_weight"][:, None]
        if self.code == 26:
            active = torch.arange(21) != self.daa
            e = F.binary_cross_entropy_with_logits(q[:, active], t[:, active], reduction="none")
            weight = w * torch.where(t[:, active] > 0, 1., self.cfg["neg"])
            loss = loss + .1 * ((weight * e).sum(0) / weight.sum(0)).mean()
        if self.code == 32:
            # 训练标签原样保留。只对来源已记、组成项未记的位置叠加小权重正向约束。
            src, dst = zip(*self.components)
            eligible = (t[:, list(src)] > 0) & (t[:, list(dst)] == 0)
            strength = w * eligible
            loss = loss + .05 * (F.softplus(-q[:, list(dst)]) * strength).sum() / strength.sum().clamp_min(1.)
        return loss

    def _weighted(self, batch, q):
        terms = []
        old_validation = not self.training and (self.second if self.flip_validation else not self.second)
        for i, js in enumerate(self.group_js):
            t, z = batch["y"][:, js], q[:, js]
            n = t.sum(1)
            y = n > 0
            w = batch["patient_weight"]
            if old_validation:
                valid = (batch["y_weight"][:, js] > 0).all(1) & (n <= 1)
                if not valid.any():
                    continue
                w = w * valid
            neg = .2 if self.code == 31 and self.training else self.cfg["neg"]
            w = w * torch.where(y, self.pos_factor[i], neg)
            rate = (t * self.rare[js]).sum(1) / n.clamp_min(1)
            w = w * torch.where(y, rate, 1.)
            logits = torch.cat((z, torch.zeros_like(z[:, :1])), 1)
            valid = torch.cat((t.bool(), ~y[:, None]), 1)
            loss = logits.logsumexp(1) - logits.masked_fill(~valid, -torch.inf).logsumexp(1)
            if not self.second:
                label = torch.where(y, t.argmax(1), len(js))
                loss = torch.where(n > 1, loss, F.cross_entropy(logits, label, reduction="none"))
            terms.append((loss * w).sum() / w.sum().clamp_min(1.e-12))
        return torch.stack(terms).mean() + .001 * (self.relations["CY"].penalty() + self.relations["YY"].penalty())


def build(data, cfg, seed, calibrator, smoke):
    return DiseaseStudy(data, cfg, seed, calibrator, smoke)
