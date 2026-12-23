# 2026-12-23 科研助手1-2。E3 研究入口，模型仅保留在当前进程内。
import json
import time
from pathlib import Path


def arguments(parser):
    parser.add_argument("--arm", required=True, help="主线 A4、B2，历史 B1 或独立对照编号。ALL 仅用于短测")
    for key in ("labels", "cache", "plan", "evidence"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--automatic", type=Path, help="预测集的自动分割测量工作簿")
    parser.add_argument("--output", type=Path, help="新建的汇总 JSON，禁止覆盖")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=200, help="每阶段最多轮数，余弦周期固定为 200")
    parser.add_argument("--smoke", action="store_true", help="限两份训练样本，每阶段一步，不写文件")


def _run(data, cfg, args, *, construct=None, calibrator=None, audit=None):
    import torch
    from e3metrics import common_math, math_risk, report
    from e3model import E3
    from e3score import calibrate
    from e3train import fit

    train = data["splits"][0]
    start = time.monotonic()
    if cfg.second and not args.smoke and calibrator is None:
        active = torch.tensor([k in data["plan"]["active"] for k in data["concepts"][134:]])
        calibrator = calibrate(train, active, args.seed)
    result = dict(arm=cfg.name, seed=args.seed, second=cfg.second, full_training=cfg.full,
                  allow_multiple=cfg.sets, neg=.4, back=.1, calibration=calibrator is not None,
                  calibration_seconds=time.monotonic() - start, effective_links=["CC", "CY", "YY"] if cfg.use_cy else ["CC"])
    net = (E3 if construct is None else construct)(data, cfg, args.seed, calibrator, smoke=args.smoke)
    if cfg.warm:
        with torch.random.fork_rng(devices=[]):
            result["warm"] = fit(net, data, pre=True, smoke=args.smoke, epochs=args.epochs)
    if cfg.addon:
        from ablations import attach
        attach(net, train)
    key = "joint" if cfg.second else "disease"
    result[key] = fit(net, data, pre=False, smoke=args.smoke, epochs=args.epochs)
    net.eval()
    with torch.no_grad():
        roles = {"smoke": train} if args.smoke else dict(zip(("validation", "test"), data["splits"][1:], strict=True))
        risk = {}
        if not args.smoke:
            common = common_math(roles["validation"], data["concepts"][134:])
        for role, batch in roles.items():
            out = net(batch)
            q = net.predict(out, batch, cfg.addon)
            scoring = batch if args.smoke else dict(batch, common19=common)
            metrics = report(q, scoring, out, data["concepts"], data["diseases"], net.active, net.seen)
            if metrics["full_any"]["overall"]["n"] != 12 * len(q):
                raise ValueError("组内评价未覆盖全部位置")
            if role == "test" and metrics["full_any"]["overall"]["positive"] != 1116:
                raise ValueError("预测集阳性组分母发生变化")
            if cfg.addon:
                metrics["extension"] = cfg.addon.summary(net, out, batch)
            if args.smoke:
                json.dumps(metrics, allow_nan=False)
                result["evaluated_positions"] = metrics["full_any"]["overall"]["n"]
            else:
                if cfg.second:
                    valid = batch["m_mask"].bool() & net.active
                    err = (out["p"][:, 134:] >= .5) != batch["m"].bool()
                    risk[role] = (out["uncertainty"][:, 134:][valid].numpy(), err[valid].numpy())
                result[role] = metrics
        if risk:
            result["test"]["math_risk"] = math_risk(risk)
        result["mean_abs_delta"] = {k: float(layer.delta.abs().mean()) for k, layer in net.relations.items()}
        if audit is not None:
            audit(net, result, out, q, batch)
    result["seconds"] = time.monotonic() - start
    return result


def execute(args):
    import os
    import torch
    import psutil
    from threadpoolctl import threadpool_limits
    from e3data import load
    from e3model import profile

    start = time.monotonic()
    if not 1 <= args.epochs <= 200 or not 1 <= args.threads <= (os.cpu_count() or 1):
        raise ValueError("训练轮数或 CPU 线程数异常")
    if args.smoke:
        if args.output is not None or args.automatic is not None:
            raise ValueError("短测不接收输出文件或自动测量工作簿")
    elif args.arm == "ALL" or args.output is None or args.automatic is None:
        raise ValueError("正式运行须指定单个配置、--automatic 和 --output")
    elif (not args.output.parent.is_dir() or args.output.suffix.lower() != ".json"
          or args.output.exists() or not args.automatic.is_file()):
        raise ValueError("须提供已有测量文件和可新建的 JSON 路径")
    names = ("A4", "B1", "A1", "A2", "A3", "B2", "B3", "B4", "B5",
             "C1", "C2", "C3", "C4", "C5") if args.arm == "ALL" else (args.arm,)
    profiles = [profile(k) for k in names]
    torch.set_num_interop_threads(1)
    with threadpool_limits(1, user_api="blas"):
        torch.set_num_threads(args.threads)
        data = load(args.labels, args.cache, args.automatic, args.plan, args.evidence, smoke=args.smoke)
        run = dict(smoke=args.smoke, threads=args.threads, load_seconds=time.monotonic() - start,
                   split_sizes=[len(b["v"]) for b in data["splits"]], groups={})
        if args.smoke:
            run["training_offsets"] = [2, 1]
        else:
            run.update(independent_test=False, intervals=len(data["intervals"]), patience=50,
                       max_epochs=args.epochs, selection="validation_loss",
                       curve_fields=["epoch", "train_loss", "validation_loss", "concept_loss", "disease_loss"])
        for cfg in profiles:
            result = _run(data, cfg, args)
            run["groups"][cfg.name] = result
            steps = {k: result[k]["updates"] for k in ("warm", "disease", "joint") if k in result}
            print(cfg.name, steps, round(result["seconds"], 3), "s", flush=True)
        run["seconds"] = time.monotonic() - start
        run["peak_wset_bytes"] = getattr(psutil.Process().memory_info(), "peak_wset", None)
        payload = json.dumps(run, ensure_ascii=False, allow_nan=False)
        if args.smoke:
            print(payload, flush=True)
        else:
            with args.output.open("x", encoding="utf-8") as fp:
                fp.write(payload)
            print("已保存汇总", args.output)
