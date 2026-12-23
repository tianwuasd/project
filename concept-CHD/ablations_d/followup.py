# 2026-12-23 科研助手1-2。D 系列双输入和权重分解，单个进程只写指定实验的汇总。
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
from ablations_d import further, local_checks
from ablations_d.batch import digest
from ablations_d.paired import Paired, ARMS
from e3data import load
from e3model import profile
from e3score import calibrate


def settings():
    p = argparse.ArgumentParser()
    for key in ("labels", "cache", "plan", "evidence", "automatic", "output"):
        p.add_argument("--" + key, type=Path, required=key not in ("automatic", "output"))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--seed", type=int, default=42, choices=(42, 43, 44))
    p.add_argument("--threads", type=int, default=4, choices=range(1, 5))
    p.add_argument("--lane", type=int, choices=range(4))
    p.add_argument("--arms", nargs="+", required=True)
    a = p.parse_args()
    a.epochs = 200
    jobs = []
    for name in a.arms:
        arm, sep, suffix = name.partition("_s")
        if arm not in ARMS or (sep and suffix not in ("42", "43", "44")):
            p.error("实验编号或种子无效")
        jobs.append((arm, int(suffix) if sep else a.seed))
    if len(set(jobs)) != len(jobs):
        p.error("同配置重复")
    if a.smoke:
        if a.automatic or a.output:
            p.error("短测禁止使用自动测量表或输出目录")
    else:
        if not a.automatic or not a.output or not a.output.is_dir() or len({k[:2] for k, _ in jobs}) > 1:
            p.error("正式运行每个进程只接受同一家族和已有目录")
        for k, seed in jobs:
            target = a.output / f"{k}_s{seed}.json"
            if target.exists():
                raise FileExistsError(target)
    return a, jobs


def main():
    a, jobs = settings()
    proc = psutil.Process()
    if a.lane is not None:
        begin = a.lane * a.threads
        group = proc.cpu_affinity()[begin:begin + a.threads]
        if len(group) != a.threads:
            raise ValueError("可用 CPU 核心不足")
        proc.cpu_affinity(group)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1, user_api="blas"):
        torch.set_num_threads(a.threads)
        start = time.monotonic()
        paths = dict(plan=a.plan, evidence=a.evidence, cache=a.cache / "index.json",
                     split=a.labels / "split.json", dictionary=a.labels / "feature_dictionary.xlsx")
        if not a.smoke:
            paths["automatic"] = a.automatic
        hashes = {k: digest(p) for k, p in paths.items()}
        files = [ROOT / (k + ".py") for k in ("model", "e3", "e3data", "e3model", "e3loss", "e3metrics",
                 "e3score", "e3train", "data", "losses", "encoding_ct", "cohort")]
        files.extend(sorted((ROOT / "ablations_d").glob("*.py")))
        source = {p.relative_to(ROOT).as_posix(): digest(p) for p in files}
        data = load(a.labels, a.cache, a.automatic, a.plan, a.evidence, smoke=a.smoke)
        sizes = [len(b["v"]) for b in data["splits"]]
        if sizes != ([2] if a.smoke else [686, 128, 456]):
            raise ValueError("训练或留出数量错误")
        seconds = time.monotonic() - start
        print("INPUT", sizes, "seconds", round(seconds, 3), "intervals", len(data["intervals"]), flush=True)
        calibration = {}
        active = torch.tensor([k in data["plan"]["active"] for k in data["concepts"][134:]])
        for arm, seed in jobs:
            a.seed = seed
            cfg = profile("A4" if arm.startswith("D1") else "B2")
            tag = f"{arm}_s{seed}"
            ref = None
            if not a.smoke:
                key = arm if arm[3:] in ("00", "08", "26", "28") else arm[:3] + "00"
                existing = json.loads((a.output / (key + ".json")).read_bytes())
                if existing["input_sha256"] != hashes or existing["seed"] != 42:
                    raise ValueError("上一批输入不匹配")
                if arm == key and seed == 42:
                    ref = existing["group"]
            print("BEGIN", tag, time.strftime("%H:%M:%S"), flush=True)
            elapsed = 0.
            if cfg.second and not a.smoke and seed not in calibration:
                clock = time.monotonic()
                calibration[seed] = calibrate(data["splits"][0], active, seed)
                elapsed = time.monotonic() - clock
            row = e3._run(data, cfg, a, calibrator=calibration.get(seed) if cfg.second else None,
                          construct=lambda *v, smoke: Paired(*v, smoke=smoke, arm=arm),
                          audit=lambda *v: local_checks.audit(data, a.smoke, *v))
            row.update(id=arm, family=cfg.name, calibration_seconds=elapsed,
                       calibration_reused=cfg.second and elapsed == 0 and not a.smoke)
            if ref is not None:
                further._verify(ref, row)
                row["verified_against"] = arm
            stages = {k: [row[k].get("best_epoch"), row[k]["updates"], round(row[k]["seconds"], 3)]
                      for k in ("warm", "joint", "disease") if k in row}
            info = dict(id=tag, seconds=round(row["seconds"], 3), stages=stages, diff=row["forward_max_diff"],
                        peak=getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss))
            if a.smoke:
                if any(v[1] != 1 for v in stages.values()) or row["evaluated_positions"] != 24:
                    raise ValueError("短测更新或评价位置数量异常")
                print("SMOKE", json.dumps(info), flush=True)
                continue
            score = row["test"]["full_any"]
            doc = dict(date=time.strftime("%Y-%m-%d"), owner="科研助手1-2", independent_test=False,
                       sizes=sizes, seed=seed, lane=a.lane, threads=a.threads, pid=os.getpid(),
                       max_epochs=a.epochs, patience=50, selection="validation_loss", intervals=len(data["intervals"]),
                       source_sha256=source, input_sha256=hashes, load_seconds=seconds, peak_wset=info["peak"],
                       curve_fields=["epoch", "train", "validation", "concept", "disease"], group=row)
            payload = json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
            path = a.output / (tag + ".json")
            with path.open("xb") as f:
                f.write(payload)
            if digest(path) != hashlib.sha256(payload).hexdigest():
                raise ValueError("汇总回读不符")
            info.update(overall=[round(score["overall"][m], 5) for m in ("sensitivity", "specificity", "f1")],
                        macro_f1=score["macro"]["f1"], bytes=len(payload))
            print("DONE", json.dumps(info), flush=True)
        print("END", round(time.monotonic() - start, 3), flush=True)


if __name__ == "__main__":
    main()
