# 2026-12-23 科研助手1-2。按原始分区登记 86 组新三表实验。
from collections import Counter
from dataclasses import dataclass, replace
from types import MappingProxyType


@dataclass(frozen=True)
class Experiment:
    name: str
    archive: str
    experiment: str
    r1: bool = False
    seed: int = 42
    epochs: int = 200
    steps: int = 8
    warm: bool = False
    lr: float = .01
    lr_c: float = .01
    back: float = .1
    power: float = .5
    bias: str = "rate"
    neg: float = 1.
    group: float = .1
    compat: float = .02
    unc: float = 1.
    prior: str = "all"
    weak: bool = True
    cc_scale: float = .25
    subset: str = "all"
    mask: bool = True
    mode: int = 3
    medical_only: bool = False
    readout: str = "scalar"
    head: str = "linear"
    use_yy: bool = True

    @property
    def original_id(self):
        return self.name.removeprefix("evi_")

    @property
    def e3(self):
        return self.experiment == "E3"

    @property
    def f_drop(self):
        return .5 if self.e3 else 0.

    @property
    def needs_calibration(self):
        return self.mode != 0 or self.medical_only

    @property
    def first_e3(self):
        return self.r1 and self.e3


def _catalog():
    rows = {}

    def add(template, name, **changes):
        if name in rows:
            raise ValueError("实验编号冲突 " + name)
        if changes.get("head") == "noYY":
            changes.update(head="linear", use_yy=False)
        rows[name] = replace(template, name=name, **changes)

    # 第一轮纯 CT 使用全训练集参照；第一轮 E3 沿用 648 份及局部批次损失。
    ct = Experiment("R1_E1_42", "first1", "E1", r1=True, steps=22, warm=True,
                    lr=.003, lr_c=.00001, mode=0, compat=0., unc=0.)
    add(ct, ct.name)
    first = replace(ct, archive="first3", experiment="E3", steps=21, power=.25, bias="zero")
    add(first, "new42", neg=.35)
    add(first, "neg1")
    add(first, "neg_vec", head="vector")
    add(first, "neg_mlp", head="mlp")
    add(first, "neg_seen", subset="seenM")
    add(first, "neg_noYY", use_yy=False)
    add(first, "neg_struct", weak=False)
    add(first, "neg_group0", group=0.)
    add(first, "neg050", neg=.5)
    add(first, "w035_vec", neg=.35, head="vector")
    w40 = replace(first, neg=.4)
    add(w40, "w40vec", head="vector")
    add(w40, "w40noYY", use_yy=False)
    add(w40, "w40mlp", head="mlp")
    add(w40, "w40seen", subset="seenM")
    add(w40, "w40struct", weak=False)
    add(w40, "w40structVec", weak=False, head="vector")

    # 仅展开两种输入均有完整记录的交叉对照。
    for model in ("E1", "E3"):
        b = Experiment("", "r2", model)
        prefix = model + "_"
        add(b, prefix + "full42")
        add(b, prefix + "noprior42", prior="none")
        add(b, prefix + "agree42", mode=2, unc=0.)
        add(b, prefix + "neg050", neg=.5)
        for key in ("CC", "CY", "YY"):
            add(b, prefix + "no" + key, prior="no" + key)
        suffix = "42" if b.e3 else ""
        add(b, prefix + "nounc" + suffix, unc=0.)
        add(b, prefix + "nocomp" + suffix, compat=0.)
        add(b, prefix + "nogroup" + suffix, group=0., compat=0.)
        continuous = replace(b, mode=0, compat=0., unc=0.)
        add(continuous, prefix + "prob42")
        add(continuous, prefix + "cprob42", medical_only=True)
        add(continuous, prefix + "cprob040", neg=.4, medical_only=True)

        w35 = replace(b, neg=.35)
        add(w35, prefix + "neg035")
        add(w35, prefix + "vec_035", readout="vector")
        add(w35, prefix + "vecP_035", readout="vector_prob")
        add(w35, prefix + "vecS_035", readout="vector_score")
        add(w35, prefix + "flat_035", readout="vector", head="flat")
        # 保留原编号，混合向量与独立证据头是不同对照。
        add(w35, prefix + "gao_035", readout="mix", head="flat")
        add(b, prefix + "gao_040", readout="mix", head="flat", neg=.4)
        add(b, "evi_" + prefix + "neg040", archive="ev", neg=.4)

        arch = replace(b, archive="arch")
        suffix = "" if b.e3 else "1"
        add(arch, "seen" + suffix, subset="seenM")
        add(arch, "math" + suffix, subset="M")
        add(arch, "med" + suffix, subset="C")
        add(arch, "mlp" + suffix, head="mlp")
        add(arch, "offyy" + suffix, use_yy=False)
        add(arch, "offcc" + suffix, cc_scale=0.)
        if b.e3:
            add(b, "E3_dropMask040", mask=False, neg=.4)
            add(b, "E3_YYoff040", use_yy=False, neg=.4)
            add(continuous, "E3_prob040", neg=.4)
            add(arch, "nomask", mask=False)
            add(arch, "mlp_slow", head="mlp", lr=.003)
            add(arch, "linear_slow", lr=.003)
        else:
            add(b, "E1_p70_42", power=.7)
            add(b, "E1_s1", steps=1)
            add(b, "E1_s4", steps=4)
            add(b, "E1_back25", back=.25)
            add(b, "E1_warm", warm=True)
            add(b, "E1_neg040", neg=.4)
            add(b, "E1_zeroYY040", neg=.4, prior="noYY")
            add(b, "E1_power25_040", neg=.4, power=.25)
            add(b, "E1_s4_040", neg=.4, steps=4)

    if Counter(r.archive for r in rows.values()) != dict(first1=1, first3=16, r2=52, arch=15, ev=2):
        raise ValueError("实验清单与归档数量不符")
    return MappingProxyType(rows)


EXPERIMENTS = _catalog()
