# 2026-12-23 科研助手1-2。D 系列首批，只向正式目录独占写入汇总。
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import psutil
import torch
from threadpoolctl import threadpool_limits
from scipy.stats import rankdata
import numpy as np

import e3
from e3data import load
from e3model import profile, E3
from e3score import calibrate
from ablations_d.network import ARMS, VOLUMES, build
from ablations_d import matrix
from ablations_d import further

MATRIX_ARMS = {f"D{family}-{i:02d}" for family in (1, 2) for i in range(7, 14)}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def construct(data, cfg, seed, cal, smoke):
    if cfg.name in ("A4", "B2"):
        return E3(data, cfg, seed, cal, smoke=smoke)
    if cfg.name in MATRIX_ARMS:
        return matrix.build(data, cfg, seed, cal, smoke)
    if cfg.name in further.EXTRA:
        return further.build(data, cfg, seed, cal, smoke)
    net = build(data, cfg.name, seed, cal, smoke)
    net.cfg.update(unc=cfg.name not in ("D2-14", "D2-16"), compat=cfg.name not in ("D2-15", "D2-16"))
    return net


def configuration(arm):
    from dataclasses import replace
    ref = profile("A4" if arm.startswith("D1") else "B2")
    if arm.endswith("30"):
        return replace(ref, name=arm, warm=ref.second)
    return ref if arm.endswith("-00") else replace(ref, name=arm)


def inspect_model(net, result, out, q, batch, data, smoke):
    result["config"] = dict(net.cfg, **net.spec)
    result["extra_parameters"] = getattr(net, "residual_parameters", 0)
    result["relations"] = {}
    for k, layer in net.relations.items():
        p, d = layer.prior_edges, layer.delta
        selected = p != 0
        result["relations"][k] = dict(
            allowed=p.numel(), initial=int(selected.sum()), flips=int((p * (p + d) < 0).sum()),
            known_change=float(d[selected].abs().mean()), open_change=float(d[~selected].abs().mean()),
            open_over_01=int((d[~selected].abs() >= .01).sum()))
        if hasattr(layer, "study_sign"):
            fixed = layer.study_sign
            result["relations"][k].update(defined=int(fixed.sum()),
                defined_flips=int((p[fixed] * (p + d)[fixed] < 0).sum()),
                open_under_001=int((d[~selected].abs() < .001).sum()))
    reconstructed = further.reconstruct(net, out)
    result["forward_max_diff"] = float((q - reconstructed).abs().max())
    if not torch.allclose(q, reconstructed, atol=2.e-6, rtol=1.e-6):
        raise ValueError("疾病分数与纯概念路径不符")
    if smoke:
        return
    # 概念分数区分诊断记录的能力与模型实际使用该概念的系数分开保留。
    axis = net.input_axis
    js = [j for j in range(21) if j != net.daa]
    y = batch["y"][:, js].double().numpy()
    n = y.sum(0)
    ranks = rankdata(out["r"][:, axis].numpy(), axis=0)
    den = n * (len(y) - n)
    auc = (ranks.T @ y - n * (n + 1) / 2) / np.maximum(1, den)
    result["pairs"] = dict(
        concepts=[name for name, keep in zip(data["concepts"], axis) if keep],
        diseases=[data["diseases"][j] for j in js], positive=n.astype(int).tolist(),
        auc_r_y=[[float(v) if den[j] else None for j, v in enumerate(row)] for row in auc],
        cy=net.relations["CY"]()[axis][:, js].tolist(),
        yy=net.relations["YY"]()[js][:, js].tolist())


def main():
    parser = argparse.ArgumentParser()
    for k in ("labels", "cache", "plan", "evidence", "automatic", "output"):
        parser.add_argument("--" + k, type=Path, required=k not in ("automatic", "output"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--lane", type=int, choices=range(4))
    parser.add_argument("--arms", nargs="+", choices=sorted(ARMS | MATRIX_ARMS | further.EXTRA), required=True)
    args = parser.parse_args()
    args.epochs = 200
    if len(set(args.arms)) != len(args.arms) or not 1 <= args.threads <= 4:
        parser.error("编号重复或线程数不合规")
    if args.smoke:
        if args.automatic or args.output:
            parser.error("两例检查禁用自动表及输出目录")
    elif not args.automatic or not args.output or not args.output.is_dir():
        parser.error("请指定自动表与已有结果目录")
    process = psutil.Process()
    if args.lane is not None:
        start = args.lane * args.threads
        process.cpu_affinity(process.cpu_affinity()[start:start + args.threads])
        if len(process.cpu_affinity()) != args.threads:
            raise ValueError("可用处理器数量不足")
    start = time.monotonic()
    torch.set_num_interop_threads(1)
    with threadpool_limits(1, user_api="blas"):
        torch.set_num_threads(args.threads)
        paths = dict(plan=args.plan, evidence=args.evidence, cache=args.cache / "index.json",
                     split=args.labels / "split.json", dictionary=args.labels / "feature_dictionary.xlsx")
        if not args.smoke:
            paths["automatic"] = args.automatic
        hashes = {k: digest(p) for k, p in paths.items()}
        files = [ROOT / f for f in ("model.py", "e3.py", "e3data.py", "e3model.py", "e3loss.py",
                 "e3metrics.py", "e3score.py", "e3train.py", "data.py", "losses.py", "encoding_ct.py",
                 "cohort.py", "ablations_d/network.py", "ablations_d/batch.py", "ablations_d/matrix.py")]
        files.extend(ROOT / "ablations_d" / (k + ".py") for k in
                     ("further", "decisions", "interventions", "measurements", "uncertainty", "oof"))
        source = {p.relative_to(ROOT).as_posix(): digest(p) for p in files}
        data = load(args.labels, args.cache, args.automatic, args.plan, args.evidence, smoke=args.smoke)
        sizes = [len(b["v"]) for b in data["splits"]]
        load_s = time.monotonic() - start
        print("INPUT", sizes, "seconds", round(load_s, 3), "intervals", len(data["intervals"]), flush=True)
        cal = None
        for arm in args.arms:
            cfg = configuration(arm)
            if not args.smoke:
                for suffix in further.SHARED if arm.endswith("22") else (arm[-2:],):
                    path = args.output / (arm[:3] + suffix + ".json")
                    if path.exists():
                        raise FileExistsError(path)
            print("BEGIN", arm, time.strftime("%H:%M:%S"), flush=True)
            cal_s = 0.
            if cfg.second and not args.smoke and cal is None:
                before = time.monotonic()
                active = torch.tensor([k in data["plan"]["active"] for k in data["concepts"][134:]])
                cal = calibrate(data["splits"][0], active, args.seed)
                cal_s = time.monotonic() - before
            prep = further.prepare(data, arm, args, hashes)
            row = e3._run(data, cfg, args, construct=construct, calibrator=cal if cfg.second else None,
                          audit=lambda *a: further.evaluate(inspect_model, data, arm, args.smoke, prep, *a))
            row.update(id=arm, family="B2" if cfg.second else "A4", calibration_seconds=cal_s,
                       calibration_reused=cfg.second and cal_s == 0 and not args.smoke)
            stages = {k: [row[k].get("best_epoch"), row[k]["updates"], round(row[k]["seconds"], 3)]
                      for k in ("warm", "joint", "disease") if k in row}
            info = dict(id=arm, seconds=round(row["seconds"], 3), stages=stages,
                        peak=getattr(process.memory_info(), "peak_wset", process.memory_info().rss))
            if args.smoke:
                if sizes != [2] or any(v[1] != 1 for v in stages.values()):
                    raise ValueError("短测更新步数异常")
                print("SMOKE", json.dumps(info), flush=True)
                continue
            score = row["test"]["full_any"]
            doc = dict(date=time.strftime("%Y-%m-%d"), owner="科研助手1-2", independent_test=False,
                       sizes=sizes, seed=args.seed, lane=args.lane, threads=args.threads, pid=os.getpid(),
                       max_epochs=args.epochs, patience=50, selection="validation_loss", intervals=len(data["intervals"]),
                       source_sha256=source, input_sha256=hashes, load_seconds=load_s, peak_wset=info["peak"],
                       volumes=VOLUMES, curve_fields=["epoch", "train", "validation", "concept", "disease"], group=row)
            outputs = further.split_scores(row, arm)
            encoded = {k: json.dumps(dict(doc, group=v), ensure_ascii=False, allow_nan=False,
                                      separators=(",", ":")).encode("utf-8") for k, v in outputs.items()}
            for k, payload in encoded.items():
                path = args.output / (k + ".json")
                with path.open("xb") as f:
                    f.write(payload)
                if digest(path) != hashlib.sha256(payload).hexdigest():
                    raise ValueError("汇总回读失败")
            info["saved"] = list(encoded)
            info.update(overall=[round(score["overall"][m], 5) for m in ("sensitivity", "specificity", "f1")],
                        macro_f1=score["macro"]["f1"], bytes=sum(map(len, encoded.values())))
            print("DONE", json.dumps(info), flush=True)
        print("END", round(time.monotonic() - start, 3), flush=True)


if __name__ == "__main__":
    main()
