# 2026-12-23 科研助手1-2。独立入口，默认不启动任何拟合。
import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

from .catalog import EXPERIMENTS


def describe(cfg):
    return dict(asdict(cfg), original_id=cfg.original_id, f_drop=cfg.f_drop,
                calibration=cfg.needs_calibration, patience=50, dropout=.2,
                yy_scale=.25 if cfg.use_yy else 0., shrink=.01, warm_lr=.001 if cfg.warm else None,
                train_n=648 if cfg.first_e3 else 686, validation_n=123 if cfg.first_e3 else 128)


def parser():
    cli = argparse.ArgumentParser(description="新三表历史对照。每次只执行明确指定的一组。")
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true", help="输出完整配置清单，无需数据")
    mode.add_argument("--arm", choices=tuple(EXPERIMENTS), metavar="ID", help="历史编号，见 --list")
    for key in ("labels", "cache", "plan", "evidence", "automatic", "output"):
        cli.add_argument("--" + key, type=Path)
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--smoke", action="store_true", help="两份训练样本，每个阶段仅一步，不保存文件")
    return cli


def inputs(args, cfg):
    if not 1 <= args.threads <= (os.cpu_count() or 1):
        raise ValueError("CPU 线程数不合法")
    if not all((args.labels, args.cache, args.plan, args.evidence)):
        raise ValueError("须提供 --labels --cache --plan --evidence")
    if args.smoke:
        if args.output is not None or args.automatic is not None:
            raise ValueError("短测不接受留出测量和输出路径")
    else:
        if cfg.e3 and (not args.automatic or not args.automatic.is_file()):
            raise ValueError("E3 需要自动测量工作簿")
        if not cfg.e3 and args.automatic:
            raise ValueError("E1 不接收自动测量")
        if (not args.output or args.output.suffix.lower() != ".json" or args.output.exists()
                or not args.output.parent.is_dir()):
            raise ValueError("正式运行需要已有目录下可新建的 JSON 路径")


def assembly(net):
    return dict(parameters=sum(p.numel() for p in net.parameters()),
                features=net.feature_count, input_concepts=int(net.input_axis.sum()),
                matrices={k: dict(edges=layer.delta.numel(), nonzero=int(layer.prior_edges.count_nonzero()))
                          for k, layer in net.relations.items()})


def evaluate(net, data, smoke):
    import torch
    from e3metrics import common_math, math_risk, report

    net.eval()
    batches = data["splits"]
    rows = {"training_check": batches[0]} if smoke else dict(validation=batches[1], test=batches[2])
    if not smoke:
        keys = common_math(rows["validation"], data["concepts"][134:])
    result, risks = {}, {}
    with torch.no_grad():
        for role, batch in rows.items():
            out = net(batch)
            q = net.predict(out, batch)
            scoring = batch if smoke else dict(batch, common19=keys)
            stats = report(q, scoring, out, data["concepts"], data["diseases"], net.active, net.seen)
            overall = stats["full_any"]["overall"]
            if overall["n"] != 12 * len(q) or (role == "test" and overall["positive"] != 1116):
                raise ValueError("疾病组分母异常")
            if net.variant.needs_calibration and not smoke:
                mask = batch["m_mask"].bool() & net.active
                err = (out["p"][:, 134:] >= .5) != batch["m"].bool()
                if net.variant.medical_only:
                    state, u = out["math_only"]
                    for j, key in enumerate(data["concepts"][134:]):
                        if net.active[j]:
                            stats["math_detail"][key].update(yes=int((state[:, j] > 0).sum()),
                                no=int((state[:, j] < 0).sum()), unknown=int((state[:, j] == 0).sum()))
                else:
                    u = out["uncertainty"][:, 134:]
                risks[role] = (u[mask].numpy(), err[mask].numpy())
            if smoke:
                json.dumps(stats, allow_nan=False)
                result["evaluated_positions"] = overall["n"]
            else:
                result[role] = stats
    if risks:
        result["test"]["math_risk"] = math_risk(risks)
    return result


def run(data, cfg, smoke):
    import torch
    from e3score import calibrate
    from .model import LegacyModel
    from .training import fit

    start = time.monotonic()
    calibrator = None
    if cfg.needs_calibration and not smoke:
        active = torch.tensor([k in data["plan"]["active"] for k in data["concepts"][134:]])
        calibrator = calibrate(data["splits"][0], active, cfg.seed)
    row = dict(settings=describe(cfg), calibration_fitted=calibrator is not None,
               calibration_seconds=time.monotonic() - start)
    net = LegacyModel(data, cfg, calibrator, smoke)
    row["assembly"] = assembly(net)
    if cfg.archive == "ev":
        row["init_draw"] = net.direction_score.init_draw
    if cfg.warm:
        # 联合或疾病阶段从约定的随机流起始，预训练模型不跨实验共享。
        with torch.random.fork_rng(devices=[]):
            row["warm"] = fit(net, data, pre=True, smoke=smoke)
    row["disease" if cfg.r1 else "joint"] = fit(net, data, pre=False, smoke=smoke)
    row.update(evaluate(net, data, smoke))
    row["mean_abs_delta"] = {k: float(v.delta.detach().abs().mean()) for k, v in net.relations.items()}
    row["seconds"] = time.monotonic() - start
    return row


def main():
    args = parser().parse_args()
    if args.list:
        print(json.dumps([describe(cfg) for cfg in EXPERIMENTS.values()], ensure_ascii=False, indent=2))
        return
    cfg = EXPERIMENTS[args.arm]
    inputs(args, cfg)
    import psutil
    import torch
    from threadpoolctl import threadpool_limits
    from e3data import load

    start = time.monotonic()
    torch.set_num_interop_threads(1)
    with threadpool_limits(1, user_api="blas"):
        torch.set_num_threads(args.threads)
        data = load(args.labels, args.cache, args.automatic, args.plan, args.evidence,
                    smoke=args.smoke, with_features=cfg.e3)
        result = dict(smoke=args.smoke, threads=args.threads, load_seconds=time.monotonic()-start,
                      split_sizes=[len(b["v"]) for b in data["splits"]])
        result["groups"] = {cfg.name: run(data, cfg, args.smoke)}
        if args.smoke:
            result["training_offsets"] = [2, 1]
        else:
            result.update(independent_test=False, selection="validation_loss", intervals=len(data["intervals"]),
                          curve_fields=["epoch", "train_loss", "validation_loss", "concept_loss", "disease_loss"])
        result["seconds"] = time.monotonic() - start
        result["peak_wset_bytes"] = getattr(psutil.Process().memory_info(), "peak_wset", None)
        payload = json.dumps(result, ensure_ascii=False, allow_nan=False)
        if args.smoke:
            print(payload)
        else:
            with args.output.open("x", encoding="utf-8") as fp:
                fp.write(payload)
            print("已保存", cfg.name, args.output)


if __name__ == "__main__":
    main()
