# 2026-12-23 先心代码助手1-2。D2-21 仅训练患者的外三折响应及内三折数学校准。
import math
import time
from pathlib import Path

import torch

import e3train
from e3data import _json, _selected
from e3metrics import GROUPS
from e3score import MathCalibrator, _ridge, _table
from ablations_d.network import build
from ablations_d.uncertainty import oof_thresholds


def _check(ok, msg):
    if not ok:
        raise ValueError(msg)


def _raw(labels, data, train, validation):
    # 重建 e3data.load 的同一行序。只选人工训练与验证两折，完全不索引预测折。
    manifest = _json(labels / "split.json")["prepared"]["manifest"]["cases"]
    parts = [sorted(r["case_id"] for r in manifest if r["roles"] == [role])
             for role in ("train", "validation")]
    _check(list(map(len, parts)) == [686, 128], "训练或验证行序不一致")
    ids = parts[0] + parts[1]
    cases = _selected(labels / "cases.csv", set(ids))
    groups = [[cases[k]["subject_group"] for k in part] for part in parts]
    _check(set(groups[0]).isdisjoint(groups[1]), "训练与验证存在相同患者")
    for names, batch in zip(groups, (train, validation)):
        lookup = {g: j for j, g in enumerate(dict.fromkeys(names))}
        _check(torch.equal(torch.tensor([lookup[g] for g in names]), batch["patient_index"]),
               "患者索引与原始顺序不一致")
    rows = _selected(labels / "auxiliary_features.csv", set(ids))
    keys = data["features"]
    _check(len(set(keys)) == len(keys) == 323, "需要 323 项人工测量")
    raw = torch.tensor([[float(rows[k][j]) if rows[k][j].strip() else math.nan
                         for j in keys] for k in ids], dtype=torch.float64)
    return raw[:686], raw[686:]


def _patient_folds(ids, generator):
    names, inverse = torch.unique(ids, sorted=True, return_inverse=True)
    _check(len(names) >= 3, "三折至少需要三名患者")
    order = torch.randperm(len(names), generator=generator)
    assignment = torch.empty_like(order)
    assignment[order] = torch.arange(len(order)) % 3
    return assignment[inverse]


def _partition(train, diseases, seed):
    # 按患者随机均分，仅检查 B2 权重所需的病组正负支持，不依照任何预测表现选折。
    gen = torch.Generator().manual_seed(int(seed))
    axes = [[diseases.index(k) for k in group] for group in GROUPS]
    counts = torch.stack([train["y"][:, js].sum(1) for js in axes], 1)
    known = torch.stack([(train["y_weight"][:, js] > 0).all(1) for js in axes], 1)
    for attempt in range(1, 513):
        fold = _patient_folds(train["patient_index"], gen)
        if all(((known[fold != j] & (counts[fold != j] == 1)).any(0)
                & (known[fold != j] & (counts[fold != j] == 0)).any(0)).all()
               for j in range(3)):
            return fold, attempt
    raise ValueError("拟合折无法同时支持十二组正负质量，不得放宽患者隔离")


def _standardizer(x, weight):
    valid = x.isfinite()
    w = valid.double() * weight.double()[:, None]
    mass = w.sum(0)
    clean = torch.where(valid, x, 0.)
    mean = (clean * w).sum(0) / mass.clamp_min(1.e-12)
    var = ((clean - mean).square() * w).sum(0) / mass.clamp_min(1.e-12)
    constant = x.masked_fill(~valid, -torch.inf).amax(0) == x.masked_fill(~valid, torch.inf).amin(0)
    usable = (mass > 0) & (var > 0) & ~constant
    scale = torch.where(usable, var.sqrt(), 1.)

    def apply(batch, values):
        present = values.isfinite()
        batch["f"] = torch.where(present & usable, (values - mean) / scale, 0.).float()
        batch["f_mask"] = (present & (mass > 0)).float()
        _check(batch["f"].isfinite().all(), "折内标准化溢出")

    return apply, int(usable.sum())


def _intervals(original, ids, ix):
    # 成员资格来自原精确术语匹配。只复用成员位和固定来源类别，重算人数及可靠度。
    result = []
    for col, weights, low, high, rel in original:
        selected = weights > 0
        total = int(ids[selected].unique().numel())
        width_factor = 1. - (high - low)
        factors = [c for c in (1., .25) if math.isclose(
            total / (total + 10.) * width_factor * c, rel, abs_tol=1.e-10)]
        _check(len(factors) == 1, "无法辨识群体证据来源系数")
        valid = selected[ix]
        if not valid.any():
            continue
        groups, inverse, freq = torch.unique(ids[ix][valid], return_inverse=True, return_counts=True)
        n = groups.numel()
        w = weights.new_zeros(len(ix))
        w[valid] = (1. / (n * freq[inverse].double())).to(w)
        result.append((col, w, low, high, n / (n + 10.) * width_factor * factors[0]))
    _check(result, "拟合折没有可用群体")
    return result


@torch.no_grad()
def _calibrate(train, active, seed):
    # e3score.calibrate 限定 686 行。此处沿用其分折、岭回归及分箱算法，行数改为外折拟合数。
    v = train["v"].double()
    w = train["patient_weight"].double()
    mask = train["m_mask"][:, active].double()
    m = train["m"][:, active].double()
    _check(v.shape == (len(w), 512) and m.shape == mask.shape == (len(w), 31)
           and v.isfinite().all() and (w > 0).all() and mask.isfinite().all() and (mask >= 0).all(),
           "折内校准输入无效")
    valid = mask > 0
    y = torch.where(valid, m, 0.)
    _check(((y == 0) | (y == 1)).all(), "数学监督须为二值")
    fold = _patient_folds(train["patient_index"], torch.Generator().manual_seed(int(seed)))
    oof = torch.full_like(y, .5)
    available = torch.zeros_like(valid)
    for j in range(3):
        fit, held = fold != j, fold == j
        mass = w[fit]
        mean = (v[fit] * mass[:, None]).sum(0) / mass.sum()
        sd = (((v[fit] - mean).square() * mass[:, None]).sum(0) / mass.sum()).sqrt().clamp_min(1.e-6)
        x = torch.cat(((v[fit] - mean) / sd, v.new_ones(int(fit.sum()), 1)), 1)
        xh = torch.cat(((v[held] - mean) / sd, v.new_ones(int(held.sum()), 1)), 1)
        weights = mask[fit] * mass[:, None]
        supported = weights.sum(0) > 0
        _check(supported.any(), "内折缺少数学监督")
        pred = _ridge(x, xh, weights[:, supported], y[fit][:, supported])
        _check(pred.isfinite().all(), "内折数学预测非有限")
        oof[torch.where(held)[0][:, None], torch.where(supported)[0]] = pred
        available[held] = valid[held] & supported
    error = ((oof >= .5) != y.bool()).double()
    tables, supports = [], []
    for j in range(3):
        fit = fold != j
        table, supported = _table(oof[fit], error[fit], available[fit], w[fit])
        tables.append(table)
        supports.append(supported)
    frozen = torch.stack(tables).mean(0).detach().clone()
    frozen[~torch.stack(supports).all(0)] = 1.
    return MathCalibrator(frozen)


def prepare(data, labels, seed, *, same_direction=False):
    """返回门槛与汇总，不向调用方返回患者行、模型、逐例响应或病例标识。"""
    start = time.monotonic()
    train, validation = data["splits"][:2]
    ids = train["patient_index"]
    _check(ids.shape == (686,) and len(validation["v"]) == 128, "D2-21 需要完整训练与验证折")
    raw, raw_val = _raw(Path(labels), data, train, validation)
    assignment, attempts = _partition(train, list(data["diseases"]), seed)
    active = torch.tensor([k in data["plan"]["active"] for k in data["concepts"][134:]])
    support = torch.tensor([k in data["plan"]["support"] for k in data["concepts"][:134]])
    folds, details = [], []
    for j in range(3):
        begin = time.monotonic()
        ix, held = torch.where(assignment != j)[0], torch.where(assignment == j)[0]
        _check(not torch.isin(ids[ix], ids[held]).any(), "外折患者重叠")
        tr = {k: v[ix] for k, v in train.items() if k not in ("f", "f_mask")}
        val = {k: v for k, v in validation.items() if k not in ("f", "f_mask")}
        _, inverse, counts = torch.unique(ids[ix], return_inverse=True, return_counts=True)
        tr["patient_weight"] = (1. / counts[inverse].double()).to(train["patient_weight"])
        transform, usable = _standardizer(raw[ix], tr["patient_weight"])
        transform(tr, raw[ix])
        transform(val, raw_val)
        intervals = _intervals(data["intervals"], ids, ix)
        local = dict(data, splits=(tr, val), intervals=intervals, oof_train_n=len(ix))
        cal_start = time.monotonic()
        calibrator = _calibrate(tr, active, seed)
        cal_time = time.monotonic() - cal_start
        net = build(local, "D2-00", seed, calibrator, False)
        # 三表与预先指定的概念轴固定，弱监督父项来源仅取本折实际已记录列。
        net.seen.copy_(tr["weak"].bool().any(0))
        keep = net.seen[net.src]
        net.src, net.dst = net.src[keep], net.dst[keep]
        history = e3train.fit(net, local, pre=False, smoke=False, epochs=200)
        _check(history["train_n"] == len(ix) and history["updates"] == 8 * history["epochs"],
               "外折更新数与训练样本数不符")
        net.eval()
        with torch.no_grad():
            # 留出侧前向只需 CT、分割量和有效位，禁止使用留出标签或患者信息。
            inputs = dict(v=train["v"][held])
            transform(inputs, raw[held])
            out = net(inputs)
            net.response(out)
            v = out["direction_evidence"]["v"][:, :134].detach().cpu().clone()
        folds.append((ix, held, v))
        details.append(dict(fold=j + 1, train_n=len(ix), held_n=len(held), patients=len(counts),
                            held_patients=int(ids[held].unique().numel()), usable_features=usable,
                            intervals=len(intervals), seen=int(net.seen.sum()), calibrations=6,
                            calibration_seconds=cal_time, epochs=history["epochs"],
                            best_epoch=history["best_epoch"], validation_loss=history["validation_loss"],
                            updates=history["updates"], seconds=time.monotonic() - begin))
        del net, out, history, calibrator
    thresholds = oof_thresholds(train, folds, support, same_direction=same_direction)
    aggregate = dict(seed=int(seed), source="train_patient_oof", model="D2-00",
                     selection="原128份独立验证折，最低B2验证总损失，耐心50",
                     partition_attempts=attempts, folds=details, fits=len(details),
                     calibrations=sum(d["calibrations"] for d in details),
                     epochs=sum(d["epochs"] for d in details), updates=sum(d["updates"] for d in details),
                     seconds=time.monotonic() - start)
    if same_direction:
        original = oof_thresholds(train, folds, support)
        aggregate["original_pool"] = original["pool"]
        aggregate["original_at_floor"] = int((torch.tensor(original["values"])[support] == .5).sum())
    return thresholds, aggregate
