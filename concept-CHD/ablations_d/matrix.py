# 2026-12-23 科研助手1-2。D1、D2 的 CC 中心化与关系正则。
import torch

from e3model import E3


def _reliability(row):
    # 来源、适用范围和区间宽度仅构成质量代理。没有使用频率的高低。
    if not row["initial"] or row["conflict"]:
        return 0.
    if row["strong"]:
        return 1.
    ev = next(e for e in row["evidence"] if e["row"] == row["selected_row"]
              and (not row.get("selected_sheet") or row["selected_sheet"] == e["sheet"]))
    a = ev["source_factor"] * ev["applicability"]
    if ev.get("n"):
        return a * ev["n"] / (ev["n"] + 20)
    if ev.get("lower") is not None and ev.get("upper") is not None and ev["lower"] < ev["upper"]:
        return a * (1 - ev["upper"] + ev["lower"])
    return a * (.5 if ev.get("effective_frequency") is not None else .25)


class MatrixStudy(E3):
    def __init__(self, data, cfg, seed, calibrator, smoke):
        super().__init__(data, cfg, seed, calibrator, smoke=smoke)
        self.code = int(cfg.name[-2:])
        if self.code not in range(7, 14):
            raise ValueError("矩阵实验编号有误")
        self.spec.update(arm=cfg.name, readout="logit" if self.second else "prob", protections={})
        for key, layer in self.relations.items():
            prior = layer.prior_edges
            keep = prior != 0
            quality = torch.zeros_like(layer.prior)
            fixed = torch.zeros_like(quality, dtype=torch.bool)
            for row in data["plan"]["ledger"]:
                if row["matrix"] == key and row["allowed"] and row["initial"]:
                    i, j = row["i"], row["j"]
                    if abs(float(layer.prior[i, j]) - row["initial"]) > 1.e-6:
                        raise ValueError("初值与边明细不一致")
                    quality[i, j] = _reliability(row)
                    fixed[i, j] = row["strong"] and not row["conflict"]
            r = quality[layer.rows, layer.columns]
            sign = fixed[layer.rows, layer.columns]
            if (int(sign.sum()) != {"CC": 184, "CY": 0, "YY": 2}[key]
                    or (r < 0).any() or (r > 1).any() or r[~keep].count_nonzero()):
                raise ValueError("先验可信度或定义关系数量不符")
            target = 1 + 9 * r
            original = (1 + 9 * layer.strength).reciprocal()
            layer.register_buffer("study_scale", target * (original.mean() / target.mean()))
            layer.register_buffer("study_weight", target[keep] / target[keep].mean())
            layer.register_buffer("study_keep", keep)
            layer.register_buffer("study_sign", sign)
            self.spec["protections"][key] = dict(definitions=int(sign.sum()), quality_mean=float(r[keep].mean()),
                original_scale=float(original.mean()), matched_scale=float(layer.study_scale.mean()))
        self.spec["centering"] = {7: "target" if self.second else "source", 8: "all", 9: "none"}.get(
            self.code, "source" if self.second else "target")

    def response(self, out):
        original = super().response(out)
        return out["r"] if self.second else original

    def forward(self, batch):
        out = super().forward(batch)
        if self.code >= 10:
            return out
        s = out["s"]
        p, cc = s.sigmoid(), self.relations["CC"]()
        center = self.spec["centering"]
        if center == "target":
            shift = torch.cat((p @ cc[:, :134], (p - self.mu) @ cc[:, 134:]), 1)
        elif center == "source":
            shift = torch.cat((p[:, :134], p[:, 134:] - self.mu[134:]), 1) @ cc
        else:
            shift = (p - self.mu if center == "all" else p) @ cc
        r = s + self.cfg["cc_scale"] * shift
        r = torch.cat((r[:, :134], r[:, 134:] + self.offset * self.active), 1)
        out.update(r=r, p=r.sigmoid())
        return out

    def relation_shrink(self, keys):
        # 原损失已计入 .001 * penalty()。11 和 13 用归一化加权版本替换该项。
        loss = 0.
        for k in keys:
            t = self.relations[k]
            d, keep = t.delta, t.study_keep
            if self.code == 10:
                loss = loss + .01 * (d.square() * t.study_scale).mean()
            elif self.code in (11, 13):
                loss = loss + .001 * (d[keep].square() * (t.study_weight - 1)).mean()
                new = d[~keep]
                loss = loss + (.01 * new.square().mean() if self.code == 11 else .0005 * new.abs().mean())
            else:
                loss = loss + .01 * (d.square() / (1 + 9 * t.strength)).mean()
                if self.code == 12 and k != "CY":
                    w = t.prior_edges[t.study_sign]
                    loss = loss + .01 * (-(w + d[t.study_sign]) * w.sign()).relu().square().mean()
        return loss


def build(data, cfg, seed, calibrator, smoke):
    return MatrixStudy(data, cfg, seed, calibrator, smoke)
