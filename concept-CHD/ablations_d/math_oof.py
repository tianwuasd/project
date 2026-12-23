# 2026-12-23 科研助手1-2。D2-64 只校准概念的显示分数，不把阈值反写疾病层。
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import psutil
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import precision_recall_curve
from threadpoolctl import threadpool_limits
import torch

import e3
import e3train
from e3data import load
from e3model import B2
from ablations_d import oof, further
from ablations_d.batch import digest
from ablations_d.local_checks import _binary
from ablations_d.paired import Paired


def standard(net, out):
    return ((out["r"][:, 134:] - net.cy_mu[134:]) / net.cy_sd[134:]).detach().double().numpy()


def split_scores(data, labels, seed):
    train, val = data["splits"][:2]
    ids = train["patient_index"]
    raw, valid_raw = oof._raw(labels, data, train, val)
    allocation, attempts = oof._partition(train, list(data["diseases"]), seed)
    active = torch.tensor([k in data["plan"]["active"] for k in data["concepts"][134:]])
    scores = np.full((len(ids), 37), np.nan)
    folds = []
    for j in range(3):
        begin = time.monotonic()
        ix, held = torch.where(allocation != j)[0], torch.where(allocation == j)[0]
        if torch.isin(ids[ix], ids[held]).any() or np.isfinite(scores[held.numpy()]).any():
            raise ValueError("外折患者重叠或重复写入")
        fit = {k: t[ix] for k, t in train.items() if k not in ("f", "f_mask")}
        validation = {k: t for k, t in val.items() if k not in ("f", "f_mask")}
        _, inverse, counts = torch.unique(ids[ix], return_inverse=True, return_counts=True)
        fit["patient_weight"] = (1. / counts[inverse].double()).to(train["patient_weight"])
        transform, usable = oof._standardizer(raw[ix], fit["patient_weight"])
        transform(fit, raw[ix])
        transform(validation, valid_raw)
        local = dict(data, splits=(fit, validation), intervals=oof._intervals(data["intervals"], ids, ix),
                     oof_train_n=len(ix))
        cal = oof._calibrate(fit, active, seed)
        net = Paired(local, B2, seed, cal, False, "D2-50")
        net.seen.copy_(fit["weak"].bool().any(0))
        use = net.seen[net.src]
        net.src, net.dst = net.src[use], net.dst[use]
        history = e3train.fit(net, local, pre=False, smoke=False, epochs=200)
        if history["train_n"] != len(ix) or history["updates"] != 8 * history["epochs"]:
            raise ValueError("外折训练数异常")
        net.eval()
        with torch.no_grad():
            images = dict(v=train["v"][held])
            transform(images, raw[held])
            scores[held.numpy()] = standard(net, net(images))
        folds.append(dict(fold=j + 1, train=len(ix), held=len(held), patients=len(counts),
                          held_patients=int(ids[held].unique().numel()), usable_features=usable,
                          calibrations=6, intervals=len(local["intervals"]), best_epoch=history["best_epoch"],
                          epochs=history["epochs"], updates=history["updates"], loss=history["validation_loss"],
                          seconds=time.monotonic() - begin))
        print("FOLD", json.dumps(folds[-1]), flush=True)
    if not np.isfinite(scores).all():
        raise ValueError("训练折外分数不完整")
    return scores, dict(attempts=attempts, folds=folds)


def platt(z, y, w, smoke):
    # 患者权重为每位患者可用检查数的倒数。非负斜率保护方向，截距不惩罚。
    def objective(theta):
        a, b = theta
        logits = z * a + b
        res = w * (expit(logits) - y)
        loss = w @ (np.logaddexp(0., logits) - y * logits) + .5 * a * a
        return loss, np.array([res @ z + a, res.sum()])
    pos = float(w @ y)
    result = minimize(objective, [1., math.log(pos / (w.sum() - pos))], jac=True, method="L-BFGS-B",
                      bounds=[(0., None), (None, None)], options={"maxiter": 1 if smoke else 100, "ftol": 1.e-12})
    if not (result.success or (smoke and result.status == 1 and result.nit == 1)) or not np.isfinite(result.x).all():
        raise ValueError("概率标定没有收敛")
    a, b = map(float, result.x)
    pp, recall, candidates = precision_recall_curve(y, expit(a * z + b), sample_weight=w)
    score = 2 * pp[:-1] * recall[:-1] / np.maximum(1.e-12, pp[:-1] + recall[:-1])
    return a, b, float(candidates[np.flatnonzero(score == score.max())[-1]])


def _valid(batch, j):
    use = batch["m_mask"][:, j].bool()
    _, ix, count = torch.unique(batch["patient_index"][use], return_inverse=True, return_counts=True)
    return use.numpy(), batch["m"][use, j].bool().numpy(), (1. / count[ix].double()).numpy()


def paired_iaa(net, test, q, choice, truth, valid, dataset):
    names = list(dataset["diseases"])
    ids = net.group_js[3]
    j = names.index("IAA")
    if j not in ids:
        raise ValueError("IAA 必须属于第四组")
    z = q[:, ids].double().numpy()
    gate = np.logaddexp.reduce(z, axis=1) >= 0.
    ranks = np.argsort(-z, axis=1, kind="stable")[:, :2]
    report = gate & (ranks == ids.index(j)).any(1)
    target = test["y"][:, j].bool().numpy()
    rows = {}
    for k, use in (("predicted_yes", choice), ("predicted_no", ~choice)):
        rows[k] = dict(n=int(use.sum()), m19_true=int((use & truth).sum()),
                       iaa_true=int((use & target[valid]).sum()), iaa_called=int((use & report[valid]).sum()),
                       iaa_hit=int((use & report[valid] & target[valid]).sum()))
    return dict(rows=rows, both_true=int((truth & target[valid]).sum()),
                total_iaa_hit=int((target & report).sum()), total_iaa_fp=int((~target & report).sum()),
                no_m19_reference=int((~valid).sum()))


def assess(data, train_scores, net, out, q, smoke):
    train = data["splits"][0]
    val, test = (train, train) if smoke else data["splits"][1:]
    val_z, test_z = standard(net, net(val)), standard(net, out)
    z = test_z if smoke else train_scores
    if not all(np.isfinite(v).all() for v in (val_z, test_z, z)):
        raise ValueError("读出的数学分数有非有限值")
    items = {}
    for j in torch.where(net.active)[0].tolist():
        name = data["concepts"][134 + j]
        fit, y, w = _valid(train, j)
        if not y.any() or y.all():
            items[name] = dict(fitted=False, n=int(y.size), positives=int(y.sum()))
            continue
        a, b, cutoff = platt(z[fit, j], y, w, smoke)
        av, yv, _ = _valid(val, j)
        pv = expit(a * val_z[av, j] + b)
        # 只用验证阴性约束误报；不足 20 个阴性时保留训练折外选定的门槛。
        neg = np.sort(pv[~yv])
        point = cutoff
        if len(neg) >= 20:
            point = max(point, float(np.nextafter(neg[-1 - int(.05 * len(neg))], np.inf)))
        use, yt, wt = _valid(test, j)
        raw = out["p"][test["m_mask"][:, j].bool(), j + 134].numpy()
        prob = expit(a * test_z[use, j] + b)
        item = dict(fitted=True, slope=a, intercept=b, train_n=len(y), train_positive=int(y.sum()),
                    point_oof=cutoff, point_guarded=point, validation_neg=len(neg), validation_pos=int(yv.sum()),
                    validation_guarded=_binary(yv, pv, point), raw=_binary(yt, raw, .5),
                    half=_binary(yt, prob, .5), oof=_binary(yt, prob, cutoff), guarded=_binary(yt, prob, point),
                    brier_raw=float(np.average((raw - yt)**2, weights=wt)) if len(yt) else None,
                    brier_calibrated=float(np.average((prob - yt)**2, weights=wt)) if len(yt) else None)
        if name == "M19":
            item["iaa"] = paired_iaa(net, test, q, prob >= point, yt, use, data)
        items[name] = item
    if len(items) != 31 or not any(v["fitted"] for v in items.values()):
        raise ValueError("校准列缺失")
    return items


def settings():
    p = argparse.ArgumentParser()
    for key in ("labels", "cache", "plan", "evidence", "automatic", "output"):
        p.add_argument("--" + key, type=Path, required=key not in ("automatic", "output"))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--seed", type=int, default=42, choices=(42,))
    p.add_argument("--threads", type=int, default=4, choices=range(1, 5))
    p.add_argument("--lane", type=int, choices=range(4))
    p.add_argument("--arms", choices=("D2-64",), required=True)
    a = p.parse_args()
    a.epochs = 200
    if a.smoke:
        if a.automatic or a.output:
            p.error("短测只使用两行训练数据，禁止指定预测表及输出")
    else:
        if not a.automatic or not a.output or not a.output.is_dir():
            p.error("正式计算需要提供自动表和已有汇总目录")
        a.target = a.output / "D2-64_s42.json"
        a.reference = a.output / "D2-50_s42.json"
        if a.target.exists():
            raise FileExistsError(a.target)
    return a


def experiment(a, proc):
    begin = time.monotonic()
    paths = dict(plan=a.plan, evidence=a.evidence, cache=a.cache / "index.json",
                 split=a.labels / "split.json", dictionary=a.labels / "feature_dictionary.xlsx")
    if not a.smoke:
        paths["automatic"] = a.automatic
    hashes = {k: digest(v) for k, v in paths.items()}
    reference = None
    if not a.smoke:
        reference = json.loads(a.reference.read_bytes())
        if reference["seed"] != a.seed or reference["group"]["id"] != "D2-50" or reference["input_sha256"] != hashes:
            raise ValueError("D2-50 的版本或输入不同")
        for name, sha in reference["source_sha256"].items():
            path = (ROOT / name).resolve(strict=True)
            if not path.is_relative_to(ROOT) or path.suffix != ".py" or digest(path) != sha:
                raise ValueError("D2-50 依赖源码不一致")
    data = load(a.labels, a.cache, a.automatic, a.plan, a.evidence, smoke=a.smoke)
    sizes = [len(s["v"]) for s in data["splits"]]
    if sizes != ([2] if a.smoke else [686, 128, 456]):
        raise ValueError("样本数量错误")
    load_time = time.monotonic() - begin
    print("INPUT", sizes, "seconds", round(load_time, 3), flush=True)
    scores, meta = (None, None) if a.smoke else split_scores(data, a.labels, a.seed)
    cache = {}

    def capture(net, row, out, q, batch):
        if net.training or not torch.isfinite(q).all():
            raise ValueError("疾病层状态异常")
        cache.update(net=net, out=out, q=q)

    row = e3._run(data, B2, a, construct=lambda *v, smoke: Paired(*v, smoke=smoke, arm="D2-50"), audit=capture)
    if a.smoke:
        if row["joint"]["updates"] != 1 or row["evaluated_positions"] != 24 or row["calibration"]:
            raise ValueError("两例短测的范围错误")
    else:
        further._verify(reference["group"], row)
    start = time.monotonic()
    with torch.no_grad():
        items = assess(data, scores, smoke=a.smoke, **cache)
    elapsed = time.monotonic() - start
    stats = dict(seconds=time.monotonic() - begin, load_seconds=load_time, model_seconds=row["seconds"],
                 assessment_seconds=elapsed, updates=row["joint"]["updates"],
                 fitted=sum(item["fitted"] for item in items.values()),
                 peak_wset=getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss))
    if a.smoke:
        print("SMOKE", json.dumps(stats), flush=True)
        return
    c = items["M19"]["iaa"]
    original = row["test"]["full_any"]["per_label"]["IAA"]
    if (c["total_iaa_hit"], c["total_iaa_fp"]) != (original["hit"], original["fp"]):
        raise ValueError("IAA 判定复算失配")
    for name, item in items.items():
        if not item["fitted"]:
            continue
        if item["raw"] != reference["group"]["calibrated_math"][name]["fixed"]:
            raise ValueError("原数学概念计数失配")
    doc = dict(date=time.strftime("%Y-%m-%d"), owner="科研助手1-2", id="D2-64", seed=a.seed, lane=a.lane,
               sizes=sizes, threads=a.threads, independent_test=False, verified_against="D2-50_s42",
               reference_sha256=digest(a.reference), input_sha256=hashes, source_sha256=digest(Path(__file__)),
               model_sources=reference["source_sha256"], outer=meta, full_calibrations=6, pid=os.getpid(),
               joint_best=row["joint"]["best_epoch"], joint_loss=row["joint"]["validation_loss"],
               disease_changed=False, statistics=stats, concept_items=items,
               rule="Patient-OOF, slope>=0, L2/2, maximal weighted F1 then at most 5% FPR on eligible validation negatives")
    payload = json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    with a.target.open("xb") as fp:
        fp.write(payload)
    if a.target.read_bytes() != payload:
        raise ValueError("汇总回读失败")
    print("DONE", json.dumps(stats), "bytes", len(payload), flush=True)


def main():
    a = settings()
    proc = psutil.Process()
    if a.lane is not None:
        low = a.lane * a.threads
        cores = proc.cpu_affinity()[low:low + a.threads]
        if len(cores) != a.threads:
            raise ValueError("CPU 数量不足")
        proc.cpu_affinity(cores)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1, user_api="blas"):
        torch.set_num_threads(a.threads)
        experiment(a, proc)


if __name__ == "__main__":
    main()
