# 2026-12-23 科研助手1-2。D 系列疾病层查询和只改判定的配对比较。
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

import e3
from e3data import load
from e3metrics import _diseases
from e3model import B2
from e3score import calibrate
from ablations_d import further, label_adjust
from ablations_d.batch import digest, inspect_model
from ablations_d.disease_queries import QueryStudy
from ablations_d.paired import Paired


def arguments():
    p = argparse.ArgumentParser()
    for k in ("labels", "cache", "plan", "evidence", "automatic", "output"):
        p.add_argument("--" + k, type=Path, required=k not in ("automatic", "output"))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--threads", type=int, default=4, choices=range(1, 5))
    p.add_argument("--seed", type=int, default=42, choices=(42, 43, 44))
    p.add_argument("--lane", type=int, choices=range(4))
    p.add_argument("--arms", nargs="+", choices=("D2-65", "D2-66", "D2-67", "D2-70"), required=True)
    a = p.parse_args()
    a.epochs = 200
    if len(a.arms) != len(set(a.arms)):
        p.error("重复编号")
    if a.smoke:
        if a.output or a.automatic:
            p.error("短测不得给出自动表或汇总目录")
    elif not a.output or not a.output.is_dir() or not a.automatic:
        p.error("正式实验需要已有汇总目录和自动表")
    else:
        ids = [j for arm in a.arms for j in (("D2-67", "D2-68", "D2-69") if arm == "D2-67" else (arm,))]
        for key in ids:
            file = a.output / f"{key}_s{a.seed}.json"
            if file.exists():
                raise FileExistsError(file)
    return a


@torch.no_grad()
def check(data, smoke, net, row, out, q, test):
    basis = further.reconstruct(net, out)
    inspect_model(net, row, out, basis, test, data, smoke)
    if not isinstance(net, QueryStudy):
        if not torch.equal(q, basis):
            raise ValueError("D2-50 的基础疾病分数出现偏移")
        return
    shape = net.reader.read.norm().item()
    if not (0 < shape < float("inf")):
        raise ValueError("疾病查询读出参数未更新")
    idx = {k: j for j, k in enumerate(data["diseases"])}
    compare = net.verify(out, test, q)
    error = compare["max_abs"]
    row.update(read_norm=shape, query=compare, forward_max_diff=error)
    if not smoke:
        row["without_decoder"] = _diseases(basis.double().numpy(), test["y"].numpy(), idx)
    if net.image_token:
        removed = net.predict(out.copy(), test, skip_image=True)
        row["without_image_check"] = net.verify(out, test, removed, skip_image=True)["max_abs"]
        row["image_delta"] = float((q[:, net.fusion_js] - removed[:, net.fusion_js]).abs().mean())
        if not smoke:
            row["without_image"] = _diseases(removed.double().numpy(), test["y"].numpy(), idx)


def study(a, data, arm, calibration, reference):
    decision = arm == "D2-67"
    captures = {}

    def build(*v, smoke):
        if decision:
            return Paired(*v, smoke=smoke, arm="D2-50")
        return QueryStudy(*v, smoke=smoke, arm=arm)

    def audit(net, row, out, q, test):
        check(data, a.smoke, net, row, out, q, test)
        if decision:
            val = test if a.smoke else data["splits"][1]
            captures.update(net=net, val_q=net.predict(net(val), val), test_q=q)

    row = e3._run(data, B2, a, construct=build, calibrator=calibration, audit=audit)
    row.update(id=arm, family="B2", parent="D2-50")
    if a.smoke and (row["joint"]["updates"] != 1 or row["evaluated_positions"] != 24):
        raise ValueError("短测步数或样本数量异常")
    if not decision:
        return {arm: row}
    if not a.smoke:
        further._verify(reference, row)
    variants = label_adjust.adjust(data, **captures, smoke=a.smoke)
    records = {}
    for i, v in variants.items():
        key = "D2-" + i
        result = {k: value for k, value in row.items() if k not in ("validation", "test")}
        result.update(id=key, decision={k: t for k, t in v.items() if k not in ("validation", "test")},
                      shared_fit="D2-67", new_fits=int(i == "67"), verified_against=None if a.smoke else "D2-50")
        for role in ("validation", "test"):
            side = v[role]
            if not a.smoke:
                if i == "67":
                    further._check_metrics(row[role]["full_any"]["overall"], side["baseline"]["full_any"]["overall"])
                result[role] = {k: row[role][k] for k in ("concepts", "medical", "direction", "math_detail")}
                result[role].update(side, xu_per_label=side["full_any"]["per_label"])
            if len(side["full_any"]["per_label"]) != 20:
                raise ValueError("逐病轴不完整")
        records[key] = result
    return records


def run(a, proc):
    start = time.monotonic()
    paths = dict(plan=a.plan, evidence=a.evidence, cache=a.cache / "index.json",
                 split=a.labels / "split.json", dictionary=a.labels / "feature_dictionary.xlsx")
    ref = None
    if not a.smoke:
        paths["automatic"] = a.automatic
    hashes = {k: digest(p) for k, p in paths.items()}
    files = [ROOT / (k + ".py") for k in ("model", "e3", "e3data", "e3model", "e3loss", "e3metrics",
             "e3score", "e3train", "data", "losses", "encoding_ct", "cohort")]
    files.extend(sorted((ROOT / "ablations_d").glob("*.py")))
    source = {p.relative_to(ROOT).as_posix(): digest(p) for p in files}
    if not a.smoke:
        frozen = json.loads((a.output / f"D2-50_s{a.seed}.json").read_bytes())
        if frozen["seed"] != a.seed or frozen["input_sha256"] != hashes or frozen["group"]["id"] != "D2-50":
            raise ValueError("原输入或种子不同")
        if any(source[k] != v for k, v in frozen["source_sha256"].items()):
            raise ValueError("D2-50 源码发生变化")
        ref = frozen["group"]
    data = load(a.labels, a.cache, a.automatic, a.plan, a.evidence, smoke=a.smoke)
    sizes = [len(b["v"]) for b in data["splits"]]
    if sizes != ([2] if a.smoke else [686, 128, 456]):
        raise ValueError("样本数量不符")
    loaded = time.monotonic() - start
    print("INPUT", sizes, round(loaded, 3), flush=True)
    cal = None
    if not a.smoke:
        active = torch.tensor([name in data["plan"]["active"] for name in data["concepts"][134:]])
        cal = calibrate(data["splits"][0], active, a.seed)
    seconds = time.monotonic() - start - loaded
    for arm in a.arms:
        print("BEGIN", arm, time.strftime("%H:%M:%S"), flush=True)
        results = study(a, data, arm, cal, ref)
        for name, row in results.items():
            mem = getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss)
            info = dict(name=name, seconds=row["seconds"], peak=mem, steps=row["joint"]["updates"],
                        diff=row["forward_max_diff"], output_norm=row.get("read_norm"))
            if a.smoke:
                print("SMOKE", json.dumps(info), flush=True)
                continue
            doc = dict(date=time.strftime("%Y-%m-%d"), owner="科研助手1-2", independent_test=False,
                       sizes=sizes, seed=a.seed, lane=a.lane, threads=a.threads, pid=os.getpid(),
                       load_seconds=loaded, calibration_seconds=seconds, peak_wset=mem, max_epochs=200,
                       patience=50, intervals=len(data["intervals"]), source_sha256=source,
                       input_sha256=hashes, group=row)
            content = json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
            path = a.output / f"{name}_s{a.seed}.json"
            with path.open("xb") as fp:
                fp.write(content)
            if digest(path) != hashlib.sha256(content).hexdigest():
                raise ValueError("结果回读失败")
            report = row["test"]["full_any"]
            info.update(best=row["joint"]["best_epoch"], bytes=len(content), f1=report["overall"]["f1"],
                        macro=report["macro"]["f1"])
            print("DONE", json.dumps(info), flush=True)
            seconds = 0.
    print("END", round(time.monotonic() - start, 3), flush=True)


def main():
    a = arguments()
    proc = psutil.Process()
    if a.lane is not None:
        low = a.threads * a.lane
        cores = proc.cpu_affinity()[low:low + a.threads]
        if len(cores) != a.threads:
            raise ValueError("可用 CPU 线程不足")
        proc.cpu_affinity(cores)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1, user_api="blas"):
        torch.set_num_threads(a.threads)
        run(a, proc)


if __name__ == "__main__":
    main()
