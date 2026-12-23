# 2026-12-23 科研助手1-2。D2-50 原划分、原选模和三表，三种子共用一次三维掩膜提取。
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import psutil
import torch
from threadpoolctl import threadpool_limits

import e3
from e3data import load
from e3metrics import _diseases
from e3model import B2
from e3score import calibrate
from ablations_d import further, shape_input
from ablations_d.batch import digest, inspect_model
from ablations_d.shape_head import ARMS, ShapeStudy


SEEDS = (42, 43, 44)


def arguments():
    p = argparse.ArgumentParser()
    for key in ("labels", "cache", "plan", "evidence", "manual", "automatic", "prediction-masks", "output"):
        p.add_argument("--" + key, type=Path, required=key not in ("automatic", "prediction-masks", "output"))
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.smoke:
        if a.output or a.automatic or a.prediction_masks:
            p.error("短测限训练两例，不提供预测输入或输出参数")
    elif not a.output or not a.output.is_dir() or not a.automatic or not a.prediction_masks:
        p.error("正式实验需指定已有 D2 目录、自动表及自动掩膜")
    a.epochs = 200
    return a


def identities(a):
    paths = dict(plan=a.plan, evidence=a.evidence, cache=a.cache / "index.json",
                 split=a.labels / "split.json", dictionary=a.labels / "feature_dictionary.xlsx")
    if not a.smoke:
        paths["automatic"] = a.automatic
    hashes = {k: digest(p) for k, p in paths.items()}
    files = [ROOT / (k + ".py") for k in ("model", "e3", "e3data", "e3model", "e3loss", "e3metrics",
             "e3score", "e3train", "data", "losses", "encoding_ct", "cohort")]
    files.extend(sorted((ROOT / "ablations_d").glob("*.py")))
    source = {p.relative_to(ROOT).as_posix(): digest(p) for p in files}
    if not a.smoke:
        for seed in SEEDS:
            frozen = json.loads((a.output / f"D2-50_s{seed}.json").read_bytes())
            if frozen["seed"] != seed or frozen["input_sha256"] != hashes or frozen["group"]["id"] != "D2-50":
                raise ValueError("D2-50 输入或种子已改变")
            if any(source[k] != v for k, v in frozen["source_sha256"].items()):
                raise ValueError("基线源码发生变化")
            if any((a.output / f"{arm}_s{seed}.json").exists() for arm in ARMS):
                raise FileExistsError("已有该编号的汇总，禁止重复训练")
    return dict(input_sha256=hashes, source_sha256=source)


def fit_once(a, data, arm, cal):
    def build(*v, smoke):
        return ShapeStudy(*v, smoke=smoke, arm=arm)

    def audit(net, row, out, q, batch):
        basis = further.reconstruct(net, out)
        inspect_model(net, row, out, basis, batch, data, a.smoke)
        check = net.verify(out, batch, q)
        if not (0 < check["norms"]["shape"] < float("inf")):
            raise ValueError("形状权重未更新")
        row.update(shape_info=check, forward_max_diff=check["max_abs"])
        if not a.smoke:
            idx = {k: j for j, k in enumerate(data["diseases"])}
            row["without_shape"] = _diseases(basis.double().numpy(), batch["y"].numpy(), idx)

    result = e3._run(data, B2, a, construct=build, calibrator=cal, audit=audit)
    result.update(id=arm, family="B2", parent="D2-50")
    j = result["joint"]
    if a.smoke:
        if j["updates"] != 1 or result["evaluated_positions"] != 24:
            raise ValueError("短测超过限制")
    elif j["updates"] != j["epochs"] * 8 or j["epochs"] > 200:
        raise ValueError("正式更新次数异常")
    return result


def peak(proc):
    m = proc.memory_info()
    return getattr(m, "peak_wset", m.rss)


def study(a, data, meta, proc):
    cal, cost = None, 0.
    if not a.smoke:
        start = time.monotonic()
        active = torch.tensor([name in data["plan"]["active"] for name in data["concepts"][134:]])
        cal = calibrate(data["splits"][0], active, a.seed)
        cost = time.monotonic() - start
        print("CALIBRATION", a.seed, round(cost, 3), flush=True)
    for arm in ARMS:
        print("BEGIN", arm, a.seed, time.strftime("%H:%M:%S"), flush=True)
        row = fit_once(a, data, arm, cal)
        info = dict(id=arm, seed=a.seed, seconds=row["seconds"], updates=row["joint"]["updates"],
                    diff=row["forward_max_diff"], peak=peak(proc), norms=row["shape_info"]["norms"])
        if a.smoke:
            print("SMOKE", json.dumps(info), flush=True)
            continue
        doc = dict(date=time.strftime("%Y-%m-%d"), owner="科研助手1-2", independent_test=False,
                   seed=a.seed, lane=SEEDS.index(a.seed), threads=4, pid=os.getpid(),
                   calibration_seconds=cost, calibration_shared_within_seed=True,
                   peak_wset=peak(proc), max_epochs=200, patience=50,
                   intervals=len(data["intervals"]), group=row, **meta)
        content = json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        if len(content) > 1850 * 1024:
            raise ValueError("汇总超出容量")
        path = a.output / f"{arm}_s{a.seed}.json"
        with path.open("xb") as fp:
            fp.write(content)
        if digest(path) != hashlib.sha256(content).hexdigest():
            raise ValueError("汇总回读失败")
        metric = row["test"]["full_any"]
        info.update(f1=metric["overall"]["f1"], macro=metric["macro"]["f1"], bytes=len(content),
                    best=row["joint"]["best_epoch"])
        print("DONE", json.dumps(info), flush=True)
        cost = 0.
    return peak(proc)


def worker(a, raw, meta, seed, cores):
    proc = psutil.Process()
    proc.cpu_affinity(cores)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1, user_api="blas"):
        torch.set_num_threads(4)
        a.seed = seed
        # 仅在本机父子进程之间传递当前进程生成的内存对象。
        return study(a, pickle.loads(raw), meta, proc)


def main():
    a = arguments()
    proc = psutil.Process()
    cores = proc.cpu_affinity()[:16]
    if len(cores) < (4 if a.smoke else 12):
        raise ValueError("可用 CPU 线程不足")
    proc.cpu_affinity(cores[:4] if a.smoke else cores)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    with threadpool_limits(1, user_api="blas"):
        torch.set_num_threads(4)
        meta = identities(a)
        data = load(a.labels, a.cache, a.automatic, a.plan, a.evidence, smoke=a.smoke)
        sizes = [len(batch["v"]) for batch in data["splits"]]
        if sizes != ([2] if a.smoke else [686, 128, 456]):
            raise ValueError("分折数量不符")
        meta.update(sizes=sizes, load_seconds=time.monotonic()-start)
        print("INPUT", sizes, meta["load_seconds"], flush=True)
        report = shape_input.attach(data, a.labels, a.manual, a.prediction_masks,
                                    smoke=a.smoke, workers=2 if a.smoke else 4)
        meta.update(shape_report=report, extraction_peak=peak(proc))
        print("MASK", report["seconds"], peak(proc), flush=True)
        if a.smoke:
            a.seed = 42
            study(a, data, meta, proc)
        else:
            raw = pickle.dumps(data, protocol=5)
            del data
            with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("spawn")) as pool:
                jobs = [pool.submit(worker, a, raw, meta, seed, cores[4*i:4*i+4])
                        for i, seed in enumerate(SEEDS)]
                totals = [job.result() for job in jobs]
            print("PEAKS", [peak(proc)] + totals, flush=True)
    print("END", time.monotonic()-start, flush=True)


if __name__ == "__main__":
    main()
