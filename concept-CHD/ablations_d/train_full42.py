import io
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from ablations_d.visual42 import build, load_row
from e3metrics import common_math, math_risk, report
from e3model import E3, B2
from e3score import MathCalibrator, calibrate
from e3train import _joint, optimizers, Updates, validate
from encoding_ct import digest


def require(condition, message):
    if not condition:
        raise ValueError(message)


def progress(**fields):
    print(json.dumps(fields, allow_nan=False), flush=True)


def head(data, calibration=None, *, smoke=False):
    net = E3(data, B2, 42, calibrator=calibration, smoke=smoke)
    return net, optimizers(net, False)


def visual_parameters(model):
    return {k: p for k, p in model.named_parameters() if p.requires_grad}


def visual_optimizers(model):
    groups = [[p for p in model.net.get_submodule(path).parameters() if p.requires_grad]
              for path in model.paths.values()]
    ids = [id(p) for group in groups for p in group]
    require(len(ids) == len(set(ids)) and set(ids) == set(map(id, visual_parameters(model).values())),
            "视觉优化器参数范围异常")
    return [Updates(params, 1.e-5 if name == "projection" else 1.e-6)
            for name, params in zip(model.paths, groups, strict=True)]


@torch.no_grad()
def reference(net, train):
    net.eval()
    anchor = net(train)
    return anchor, net.predict(anchor, train)


def head_backward(net, train, data, ref, ix, codes, epoch, smoke=False):
    net.train()
    net.zero_grad(set_to_none=True)
    x = codes.detach().requires_grad_()
    batch = {k: v[ix] for k, v in train.items()}
    batch["v"] = x
    out = net(batch)
    loss, value, disease = _joint(net, train, batch, out, *ref, ix, data["intervals"], epoch, False, smoke)
    require(torch.isfinite(loss), "联合损失非有限")
    stats = {"loss": float(value.detach())}
    if epoch == 1:
        dy, cc = torch.autograd.grad(disease, (x, net.relations["CC"].delta), retain_graph=True)
        stats.update(y_to_v=float(dy.norm()), y_to_cc=float(cc.norm()))
    loss.backward()
    stats["to_v"] = float(x.grad.norm())
    require(math.isfinite(stats["to_v"]) and stats["to_v"] > 0., "图像向量梯度异常")
    return x.grad.detach(), stats


def state(net, visual, opts, sampler, history, identity):
    engine, keys, pos, gauss, cache = np.random.get_state()
    return dict(schema=1, identity=identity, epoch=len(history), history=history,
                best_epoch=min(history, key=lambda r: r["validation"])["epoch"],
                head=net.state_dict(), visual={k: v.detach() for k, v in visual.items()},
                opts=[dict(lr=o.lr, m=o.m, v=o.v, steps=o.steps) for o in opts],
                sampler=sampler.get_state(), cpu=torch.get_rng_state(), python=random.getstate(),
                numpy=(engine, keys.tolist(), pos, gauss, cache),
                cuda=torch.cuda.get_rng_state() if visual else None)


@torch.no_grad()
def restore(saved, net, visual, opts, sampler, identity):
    require(saved["schema"] == 1 and saved["identity"] == identity, "检查点输入、版本或设置变化")
    require(saved["epoch"] == len(saved["history"]) and saved["history"][-1]["epoch"] == saved["epoch"],
            "轮次不完整")
    net.load_state_dict(saved["head"], strict=True)
    require(visual.keys() == saved["visual"].keys(), "解冻范围变化")
    for name, param in visual.items():
        param.copy_(saved["visual"][name])
    for opt, old in zip(opts, saved["opts"], strict=True):
        require(opt.lr == old["lr"], "优化器学习率不一致")
        for field in ("m", "v", "steps"):
            for x, y in zip(getattr(opt, field), old[field], strict=True):
                require(x.shape == y.shape and x.dtype == y.dtype, "优化器状态结构不一致")
                x.copy_(y)
    check_steps(opts, saved["history"][-1]["updates"])
    sampler.set_state(saved["sampler"])
    random.setstate(saved["python"])
    engine, keys, pos, gauss, cache = saved["numpy"]
    np.random.set_state((engine, np.array(keys, dtype=np.uint32), pos, gauss, cache))
    torch.set_rng_state(saved["cpu"])
    if visual:
        torch.cuda.set_rng_state(saved["cuda"])
    return saved["history"]


def check_steps(opts, count):
    require(all(int(s.item()) == count for o in opts for s in o.steps), "优化器更新数不一致")


def check_pair(data):
    # 已有两例真实冻结编码，检查联合更新与从完整一轮末尾恢复，不调用视觉主干。
    train, = data["splits"]
    require(train["v"].shape == (2, 512) and train["patient_index"].unique().numel() == 2,
            "短测仅允许两份训练扫描")
    net, opts = head(data, smoke=True)
    net.refresh(train)
    generator = torch.Generator().manual_seed(43)
    order = torch.randperm(2, generator=generator)
    _, stats = head_backward(net, train, data, reference(net, train), order, train["v"][order], 1, True)
    before = net.relations["CY"].delta.detach().clone()
    for opt in opts:
        opt.step(1.)
    require(not torch.equal(before, net.relations["CY"].delta), "疾病矩阵未更新")
    net.refresh(train)
    val = validate(net, train, 1, False)
    history = [dict(epoch=1, validation=val[0], updates=1)]
    original = state(net, {}, opts, generator, history, "pair-memory")
    with io.BytesIO() as stream:
        torch.save(original, stream)
        size = stream.tell()
        stream.seek(0)
        saved = torch.load(stream, map_location="cpu", weights_only=True)
    next_order = torch.randperm(2, generator=generator)
    net2, opts2 = head(data, smoke=True)
    gen2 = torch.Generator()
    restore(saved, net2, {}, opts2, gen2, "pair-memory")
    require(all(torch.equal(v, net2.state_dict()[k]) for k, v in net.state_dict().items())
            and all(torch.equal(x, y) for a, b in zip(opts, opts2, strict=True) for k in ("steps", "m", "v")
                    for x, y in zip(getattr(a, k), getattr(b, k), strict=True))
            and torch.equal(torch.get_rng_state(), original["cpu"])
            and torch.equal(next_order, torch.randperm(2, generator=gen2))
            and validate(net2, train, 1, False) == val, "恢复核验失败")
    return dict(samples=2, updates=1, ct_arrays=0, memory_bytes=size, restored=True, **stats)


def save(path, snapshot):
    # 临时文件只在本次服务目录内生成。完成写入后再替换，故障时上一轮仍可用。
    temporary = path.with_suffix(".partial")
    with temporary.open("wb") as f:
        torch.save(snapshot, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    os.fsync(directory)
    os.close(directory)


def read(path):
    return torch.load(path, weights_only=True, map_location="cpu", mmap=True)


def latest_checkpoint(root):
    # 选优当轮先写 best。若在两次原子替换之间中断，读取完整且较新的一份。
    paths = [root / name for name in ("latest.pt", "best.pt") if (root / name).is_file()]
    require((root / "best.pt").is_file(), "没有可恢复的完整轮次")
    return read(max(paths, key=lambda p: read(p)["epoch"]))


def input_tensor(rows, i, device):
    position, x = load_row(rows[i])
    require(position == i, "影像与监督行序不一致")
    return x.to(device)


@torch.no_grad()
def encode(model, rows, device, guard, stage, expected=None):
    model.eval()
    result = []
    start = time.monotonic()
    for i in range(len(rows)):
        guard()
        x = input_tensor(rows, i, device)
        if expected is not None and i in (2, 1):
            check = model.verify_frozen(x, expected[i], atol=2.e-4, rtol=1.e-4)
            progress(stage="frozen", offset=i, **check)
        result.append(model(x).cpu())
        del x
        if (i + 1) % 64 == 0 or i + 1 == len(rows):
            progress(stage=stage, done=i+1, total=len(rows), seconds=time.monotonic()-start)
    return torch.cat(result)


def train_codes(model, rows, indices, device, guard):
    # 仅留每例 512 维向量和前向前的随机状态。每次只在设备上保留一例的计算图。
    model.train()
    codes, seeds = [], []
    for i in indices:
        guard()
        x = input_tensor(rows, i, device)
        seeds.append((torch.get_rng_state(), torch.cuda.get_rng_state(device)))
        codes.append(model(x).detach().cpu())
        del x
    return torch.cat(codes), seeds


def visual_backward(model, rows, indices, device, guard, codes, seeds, gradient):
    # 重新生成相同的前向结果，用整批 B2 对向量的导数逐例求链式导数。这里不再除以批量。
    with torch.random.fork_rng(devices=[device.index]):
        for j in reversed(range(len(indices))):
            guard()
            x = input_tensor(rows, indices[j], device)
            cpu, gpu = seeds[j]
            torch.set_rng_state(cpu)
            torch.cuda.set_rng_state(gpu, device)
            v = model(x)
            require(torch.allclose(v.detach().cpu()[0], codes[j], atol=1.e-6, rtol=1.e-5),
                    "重算编码不一致，禁止应用本步梯度")
            v.backward(gradient[j:j+1].to(device))
            del v, x


def epoch_step(net, model, opts, train, data, sampler, epoch, device, guard):
    rows = data["images"][0]
    order = torch.randperm(686, generator=sampler)
    batches = order.tensor_split(8)
    require([len(b) for b in batches] == [86]*6 + [85]*2, "训练抽样异常")
    ref = reference(net, train)
    rate = .5 * (1. + math.cos(math.pi * (epoch - 1) / 200))
    losses = []
    started = time.monotonic()
    for step, ix in enumerate(batches, start=1):
        model.zero_grad(set_to_none=True)
        ids = ix.tolist()
        codes, rng = train_codes(model, rows, ids, device, guard)
        gradient, stats = head_backward(net, train, data, ref, ix, codes, epoch)
        visual_backward(model, rows, ids, device, guard, codes, rng, gradient)
        if step == 1:
            stats["gradients"] = {k: block["nonzero_tensors"] for k, block in model.gradient_report().items()}
        guard()
        for opt in opts:
            opt.step(rate)
        model.zero_grad(set_to_none=True)
        losses.append(stats["loss"])
        progress(stage="update", epoch=epoch, step=step, batch=len(ids), elapsed=time.monotonic()-started, **stats)
    check_steps(opts, 8 * epoch)
    return sum(losses) / 8


@torch.no_grad()
def evaluate(net, batch, data, common):
    net.eval()
    out = net(batch)
    q = net.predict(out, batch)
    result = report(q, dict(batch, common19=common), out, data["concepts"], data["diseases"], net.active, net.seen)
    require(result["full_any"]["overall"]["n"] == 12 * len(q), "病组统计分母异常")
    valid = batch["m_mask"].bool() & net.active
    error = (out["p"][:, 134:] >= .5) != batch["m"].bool()
    return result, (out["uncertainty"][:, 134:][valid].numpy(), error[valid].numpy())


def run(args, guard):
    started = time.monotonic()
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    identity = dict(input_sha=digest(args.inputs), weights=digest(args.weights),
                    revision=args.revision, base=args.base_revision, seed=42, steps=8, period=200,
                    patience=50, torch=str(torch.__version__), precision="float32")
    require(identity["input_sha"] == args.inputs_sha, "输入包变化")
    data = torch.load(args.inputs, weights_only=True, map_location="cpu")
    train, val, test = data["splits"]
    require(data["schema"] == "D2-42.full.1" and len(data["intervals"]) == 84
            and list(map(len, data["images"])) == [686, 128, 456], "要求原始完整实验数据")
    for group, n in zip(data["splits"], [686, 128, 456], strict=True):
        require(group["v"].shape == (n, 512) and group["f"].shape == group["f_mask"].shape == (n, 323),
                "图像与测量维度不符")
    require(not (args.output / "summary.json").exists(), "已有完成记录")
    checkpoint = latest_checkpoint(args.output) if args.resume else None
    if not args.resume:
        require(not any(args.output.glob("*.pt")), "不能覆盖已有检查点")
    model = build(args.weights, args.bert, device, checkpoint_visual=False)
    # 外部逐例重算已经控制了显存，不在视觉层内部重复第三次前向。
    visual = visual_parameters(model)
    frozen = {k: p._version for k, p in model.named_parameters() if not p.requires_grad}
    tr_rows, va_rows, te_rows = data["images"]
    if checkpoint is None:
        active = torch.tensor([k in data["plan"]["active"] for k in data["concepts"][134:]])
        calibration = calibrate(train, active, 42)
        initial = encode(model, tr_rows, device, guard, "initial_train", train["v"])
    else:
        require(checkpoint["identity"] == identity, "恢复数据与版本不一致")
        calibration = MathCalibrator(checkpoint["head"]["calibrator.table"])
        for i in (2, 1):
            model.verify_frozen(input_tensor(tr_rows, i, device), train["v"][i], atol=2.e-4, rtol=1.e-4)
    net, opts = head(data, calibration)
    opts.extend(visual_optimizers(model))
    sampler = torch.Generator().manual_seed(43)
    history = []
    if checkpoint is None:
        train = dict(train, v=initial)
        net.refresh(train)
    else:
        history = restore(checkpoint, net, visual, opts, sampler, identity)
        del checkpoint
        require(history[-1]["updates"] == len(history)*8, "恢复轮次异常")
        train = dict(train, v=encode(model, tr_rows, device, guard, "resume_train"))
        progress(stage="restored", epoch=len(history), updates=len(history)*8)
    best = min(history, key=lambda r: r["validation"]) if history else None
    while len(history) < 200 and (not history or len(history) - best["epoch"] < 50):
        epoch = len(history) + 1
        start = time.monotonic()
        average = epoch_step(net, model, opts, train, data, sampler, epoch, device, guard)
        trained = time.monotonic()
        require(all(p._version == frozen[k] and p.grad is None for k, p in model.named_parameters()
                    if k in frozen), "冻结参数发生变化")
        train = dict(train, v=encode(model, tr_rows, device, guard, "refresh_train"))
        net.refresh(train)
        refreshed = time.monotonic()
        current = dict(val, v=encode(model, va_rows, device, guard, "validation"))
        loss, concept, disease = validate(net, current, epoch, False)
        row = dict(epoch=epoch, updates=8*epoch, train=average, validation=loss, concept=concept,
                   disease=disease, train_seconds=trained-start, refresh_seconds=refreshed-trained,
                   validation_seconds=time.monotonic()-refreshed)
        history.append(row)
        snapshot = state(net, visual, opts, sampler, history, identity)
        if best is None or loss < best["validation"]:
            best = row
            save(args.output / "best.pt", snapshot)
        save(args.output / "latest.pt", snapshot)
        progress(stage="epoch", **row, best=best["epoch"], seconds=time.monotonic()-start,
                 peak_allocated=torch.cuda.max_memory_allocated(device))
        del snapshot
    restored = read(args.output / "best.pt")
    require(restored["epoch"] == best["epoch"], "最优记录与检查点不符")
    restore(restored, net, visual, opts, sampler, identity)
    del restored
    current = dict(val, v=encode(model, va_rows, device, guard, "best_validation"))
    score = validate(net, current, best["epoch"], False)[0]
    require(abs(score-best["validation"]) <= 1.e-6, "最优验证损失无法复现")
    common = common_math(val, data["concepts"][134:])
    validation, vrisk = evaluate(net, current, data, common)
    final = dict(test, v=encode(model, te_rows, device, guard, "best_test"))
    metrics, trisk = evaluate(net, final, data, common)
    require(metrics["full_any"]["overall"]["positive"] == 1116, "预测集阳性组数变化")
    metrics["math_risk"] = math_risk(dict(validation=vrisk, test=trisk))
    return dict(arm="D2-42", identity=identity, epochs=len(history), updates=len(history)*8,
                best_epoch=best["epoch"], validation_loss=score, history=history, validation=validation,
                test=metrics, visual_paths=model.paths, vq_flow=model.vq_flow,
                peak_allocated=torch.cuda.max_memory_allocated(device),
                peak_reserved=torch.cuda.max_memory_reserved(device), invocation_seconds=time.monotonic()-started)
