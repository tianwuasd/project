# 2026-12-23 科研助手1-2。复现已选的训练方案，仅改变病组判定的强度。
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import psutil
import torch
from scipy.special import expit, logsumexp
from threadpoolctl import threadpool_limits

import e3
from ablations_d import batch as runner
from ablations_d import decisions as rules
from ablations_d.further import _check_metrics, _verify
from e3data import load


PARENTS = {"D1-37": "D1-26", "D2-37": "D2-08"}


def select(groups, scores, gamma):
    rows = []
    for g, logits in zip(groups, scores, strict=True):
        adjusted = expit(logits - gamma * np.log(len(g["names"])))
        rows.append(rules._selection(dict(g, score=adjusted), "default"))
    return rows


def choose(groups, scores, smoke):
    # 只在固定验证折选强度，避免以预测集逐例调整阈值。
    use = np.ones(len(groups[0]["truth"]), dtype=bool)
    curve = []
    for step in range(1 if smoke else 9):
        gamma = step / 8
        metrics = rules._score(groups, select(groups, scores, gamma), use)
        overall, macro = metrics["overall"], metrics["macro"]
        if smoke:
            return 0., []
        curve.append(dict(gamma=gamma, sensitivity=overall["sensitivity"], f1=overall["f1"],
                          macro_f1=macro["f1"], joint=(overall["f1"] + macro["f1"]) / 2))
    qualified = [x for x in curve if x["sensitivity"] >= curve[0]["sensitivity"] - .02]
    return max(qualified, key=lambda x: (x["joint"], -x["gamma"]))["gamma"], curve


def compare(data, val_q, test_q, smoke):
    columns, arrays = rules._inputs(data, val_q, test_q, smoke)
    results = {}
    for role, (z, y, old) in zip(("validation", "test"), arrays, strict=True):
        groups = rules._groups(z, y, columns)
        scores = [logsumexp(z[:, [columns[k] for k in g["names"]]], axis=1) for g in groups]
        if role == "validation":
            gamma, curve = choose(groups, scores, smoke)
            results = {k: dict(gamma=v, validation_curve=curve if k == "39" else None)
                       for k, v in (("37", .5), ("38", 1.), ("39", gamma))}
        use = np.ones(len(y), dtype=bool)
        original = select(groups, scores, 0.)
        for result in results.values():
            chosen = select(groups, scores, result["gamma"])
            full = rules._score(groups, chosen, use)
            result[role] = dict(full_any=full, old_any=rules._score(groups, chosen, old),
                                xu_per_label=full["per_label"], relative_default=rules._changes(groups, chosen, original),
                                same_group_multiple_positive=rules._multiple(groups, chosen),
                                second_rank=rules._seconds(groups, chosen))
    return results


def main():
    parser = argparse.ArgumentParser()
    for k in ("labels", "cache", "plan", "evidence", "automatic", "output"):
        parser.add_argument("--" + k, type=Path, required=k not in ("automatic", "output"))
    parser.add_argument("--seed", type=int, choices=[42], default=42)
    parser.add_argument("--threads", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--lane", type=int, choices=range(4), required=True)
    parser.add_argument("--arms", nargs="+", choices=list(PARENTS), required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.epochs = 200
    if args.smoke:
        if args.automatic or args.output:
            raise ValueError("短测只用两份原训练样本")
    elif not args.automatic or not args.output or len(args.arms) != 1:
        raise ValueError("每进程只复现一份候选")
    process = psutil.Process()
    first = args.threads * args.lane
    process.cpu_affinity(process.cpu_affinity()[first:first + args.threads])
    if len(process.cpu_affinity()) != args.threads:
        raise ValueError("CPU 分配不足")
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    with threadpool_limits(1, user_api="blas"):
        torch.set_num_threads(args.threads)
        paths = dict(plan=args.plan, evidence=args.evidence, cache=args.cache / "index.json",
                     split=args.labels / "split.json", dictionary=args.labels / "feature_dictionary.xlsx")
        if not args.smoke:
            paths["automatic"] = args.automatic
        hashes = {k: runner.digest(p) for k, p in paths.items()}
        data = load(args.labels, args.cache, args.automatic, args.plan, args.evidence, smoke=args.smoke)
        loaded = time.monotonic() - start
        for arm in args.arms:
            parent = PARENTS[arm]
            cfg = runner.configuration(parent)
            if not args.smoke:
                ref = json.loads((args.output / (parent + ".json")).read_bytes())
                if ref["seed"] != args.seed or ref["input_sha256"] != hashes or ref["group"]["id"] != parent:
                    raise ValueError("候选标识或输入不同")
                if any((args.output / (arm[:3] + k + ".json")).exists() for k in ("37", "38", "39")):
                    raise FileExistsError(arm)
                source = {k: runner.digest(ROOT / k) for k in ref["source_sha256"]}
                source.update({"ablations_d/" + p.name: runner.digest(p) for p in Path(__file__).parent.glob("*.py")})

            def audit(net, row, out, q, batch):
                runner.inspect_model(net, row, out, q, batch, data, args.smoke)
                val_q = q
                if not args.smoke:
                    _verify(ref["group"], row)
                    val = data["splits"][1]
                    val_q = net.predict(net(val), val)
                row["combined"] = compare(data, val_q, q, args.smoke)
                if not args.smoke:
                    for p in row["combined"].values():
                        for role in ("validation", "test"):
                            baseline = row[role]["full_any"]["per_group"]
                            for g, new in p[role]["full_any"]["per_group"].items():
                                if new["auc"] is not None and abs(new["auc"] - baseline[g]["auc"]) > 1.e-6:
                                    raise ValueError("单组单调变换不应改变组 AUC")

            print("BEGIN", arm, flush=True)
            row = e3._run(data, cfg, args, construct=runner.construct, audit=audit)
            stages = {k: [row[k].get("best_epoch"), row[k]["updates"], row[k]["seconds"]]
                      for k in ("warm", "joint", "disease") if k in row}
            peak = getattr(process.memory_info(), "peak_wset", process.memory_info().rss)
            print("STAGES", json.dumps(stages), "peak", peak, "load", loaded, flush=True)
            if args.smoke:
                if any(v[1] != 1 for v in stages.values()) or row["evaluated_positions"] != 24:
                    raise ValueError("短测范围异常")
                json.dumps(row, allow_nan=False)
                continue
            checks = row.pop("combined")
            for k, output in checks.items():
                key = arm[:3] + k
                item = dict(row, id=key, arm=key, parent=parent, replay_matched=True, shared_fit=arm,
                            additional_fits=int(k == "37"), gamma=output["gamma"],
                            validation_curve=output["validation_curve"], family=ref["group"]["family"])
                for role in ("validation", "test"):
                    item[role] = dict(row[role])
                    item[role].pop("thresholds")
                    item[role].update(output[role])
                doc = dict(ref, date=time.strftime("%Y-%m-%d"), lane=args.lane, threads=args.threads,
                           peak_wset=peak, load_seconds=loaded, group=item, pid=process.pid,
                           source_sha256=source, input_sha256=hashes)
                raw = json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
                path = args.output / (key + ".json")
                with path.open("xb") as stream:
                    stream.write(raw)
                if path.read_bytes() != raw:
                    raise ValueError("汇总核查失败")
                print("SAVED", key, output["gamma"], len(raw), flush=True)
    print("END", time.monotonic() - start, flush=True)


if __name__ == "__main__":
    main()
