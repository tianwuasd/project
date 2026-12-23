# 2026-12-23 科研助手1-2。可移除的 E3 对照，模块仅在显式选择对照时导入。
from dataclasses import replace

import torch


def recipe(arm, a4, b1):
    if arm in ("A1", "A2", "A3"):
        return replace(a4, name=arm, full=arm == "A3", sets=arm == "A2")
    if arm == "C5":
        return replace(b1, name=arm, warm=True)
    if arm in ("B2", "C1", "C2", "C4"):
        from . import variants
        return replace(b1, name=arm, addon=variants)
    if arm in ("B3", "B4", "B5", "C3"):
        from . import vectors
        return replace(b1, name=arm, addon=vectors, vector=True, use_cy=arm != "B4")
    raise ValueError("可用基线 A4、B1，对照 A1–A3、B2–B5、C1–C5")


def attach(net, train):
    profile = net.profile
    with torch.random.fork_rng(devices=[]):
        profile.addon.attach(net, profile.name, train)
    if not profile.use_cy:
        for p in (net.b_Y, net.relations["CY"].delta, net.relations["YY"].delta):
            p.requires_grad_(False)
