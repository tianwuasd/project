# 2026-12-24 先心代码助手1-2。D2-42 两例联合更新与恢复检查。
import argparse
import io
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e3model import E3, B2
from e3train import _joint, optimizers, Updates
from ablations_d.visual42 import build, load_row


def _norm(parts):
    return math.hypot(*(float(x.detach().norm()) for x in parts))


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _head(data, vector):
    # 在 CPU 上逐项复用原 B2 两例短测，包括同一批全折参照和遮蔽随机流。
    train = dict(data["splits"][0], v=vector.detach())
    net = E3(data, B2, 42, smoke=True)
    opts = optimizers(net, False)
    net.refresh(train)
    with torch.no_grad():
        anchor = net(train)
        baseline = net.predict(anchor, train)
    net.train()
    ix = torch.randperm(2, generator=torch.Generator().manual_seed(43))
    batch = {k: v[ix] for k, v in train.items()}
    batch["v"] = vector[ix]
    out = net(batch)
    loss, value, disease = _joint(net, train, batch, out, anchor, baseline, ix,
                                  data["intervals"], 1, False, True)
    _require(torch.isfinite(loss), "联合损失非有限")
    dy, cc = torch.autograd.grad(disease, (vector, net.relations["CC"].delta), retain_graph=True)
    vector.grad = None
    loss.backward()
    grads = dict(y_to_v=_norm([dy]), y_to_cc=_norm([cc]), total_to_v=_norm([vector.grad]))
    for name, layer in net.relations.items():
        grads[name] = _norm([layer.delta.grad])
    _require(all(math.isfinite(x) for x in grads.values()) and grads["total_to_v"] > 0,
             "B2 回传异常")
    return net, opts, dict(loss=float(value.detach()), disease=float(disease.detach()), gradients=grads)


def _check_restore(net, named, opts):
    # 仅检验本步可变状态的反序列化；冻结骨干和文本沿用原权重，不复制数据。
    def tensors():
        yield from net.state_dict().items()
        for key, p in named.items():
            yield "visual." + key, p
        for i, opt in enumerate(opts):
            for field in ("m", "v", "steps"):
                for j, p in enumerate(getattr(opt, field)):
                    yield f"opt.{i}.{field}.{j}", p

    # 分张量写入内存，避免保留整套视觉投影与 Adam 状态的多份副本。
    count = size = 0
    with torch.no_grad():
        for key, t in tensors():
            with io.BytesIO() as f:
                torch.save({key: t.detach().cpu()}, f)
                size += f.tell()
                f.seek(0)
                saved = torch.load(f, weights_only=True, map_location="cpu")[key]
                _require(torch.equal(t.cpu(), saved), "检查点内容不符 " + key)
                t.zero_()
                t.copy_(saved)
                _require(torch.equal(t.cpu(), saved), "检查点恢复异常 " + key)
                del saved
                count += 1
    return dict(tensors=count, serialized_bytes=size, restored=True, storage="memory")


def run(args):
    started = time.monotonic()
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(42)
    data = torch.load(args.inputs, weights_only=True, map_location="cpu")
    train, = data["splits"]
    rows = data["images"]
    _require(len(rows) == 2 and [row[0] for row in rows] == [0, 1] and
             data["prepare42"]["selected_train_offsets"] == [2, 1] and
             train["v"].shape == (2, 512) and train["f"].shape == train["f_mask"].shape == (2, 323)
             and train["patient_index"].unique().numel() == 2, "要求指定的两名训练患者")
    layout = dict(spatial="visual_transformer.enc_spatial_transformer.layers.3",
                  temporal="visual_transformer.enc_temporal_transformer.layers.3",
                  evidence="D2-42 CT-CLIP encoder paths checked against original weights")
    model = build(args.weights, args.bert, device, layout=layout, checkpoint_visual=True)
    model.eval()
    named = {k: p for k, p in model.named_parameters() if p.requires_grad}
    _require(named, "视觉参数没有解冻")
    versions = {k: p._version for k, p in model.named_parameters() if not p.requires_grad}
    images, checks = [], []
    # 先取得本次真实编码以构造 B2 参照。缓存只用来核对行序及数值。
    with torch.no_grad():
        for i, row in enumerate(rows):
            index, image = load_row(row)
            _require(index == i and image.shape == (1, 1, 240, 480, 480), "CT 轴异常")
            images.append(image)
            checks.append(model.verify_frozen(image.to(device), train["v"][i], atol=2e-4, rtol=1e-4))
    model.train()
    # 单例激活重计算，两条图在 CPU 上汇合，共用一个联合损失和一次反向。
    vector = torch.cat([model(x.to(device)).cpu() for x in images])
    vector.retain_grad()
    net, opts, summary = _head(data, vector)
    summary.update(frozen_checks=checks, cache_max_abs=max(c["cache_max_abs_diff"] for c in checks),
                   visual_paths=dict(model.paths), head_lr=[o.lr for o in opts])
    del images, image, vector
    visual_groups = {k: [p for p in model.net.get_submodule(path).parameters() if p.requires_grad]
                     for k, path in model.paths.items()}
    summary.update(vq_flow=model.vq_flow, unused_context=sorted(model.unused))
    summary["visual_gradients"] = model.gradient_report()
    _require({id(p) for group in visual_groups.values() for p in group} == {id(p) for p in named.values()},
             "解冻参数范围不一致")
    summary["visual"] = {}
    probes = {}
    for name, params in visual_groups.items():
        lr = 1.e-5 if name == "projection" else 1.e-6
        _require(params and all(p.grad is not None for p in params), "缺少视觉梯度 " + name)
        norm = _norm([p.grad for p in params])
        _require(math.isfinite(norm) and norm > 0, "视觉梯度为零或非有限 " + name)
        p = max(params, key=lambda p: float(p.grad.norm()))
        index = int(torch.argmax(p.grad.detach().abs()))
        probes[name] = p, index, float(p.detach().flatten()[index])
        summary["visual"][name] = dict(lr=lr, grad_norm=norm, parameters=sum(x.numel() for x in params))
        opts.append(Updates(params, lr))
    for opt in opts:
        opt.step(1.)
        _require(all(step.item() == 1 for step in opt.steps), "更新数异常")
    for name, (p, index, before) in probes.items():
        delta = abs(float(p.detach().flatten()[index]) - before)
        _require(math.isfinite(delta) and delta > 0, "视觉参数未更新 " + name)
        summary["visual"][name]["probe_abs_delta"] = delta
    _require(all(p._version == versions[k] and p.grad is None
                 for k, p in model.named_parameters() if k in versions), "冻结参数被改动")
    summary["checkpoint"] = _check_restore(net, named, opts)
    torch.cuda.synchronize(device)
    summary.update(arm="D2-42", seed=42, samples=2, updates=1, frozen_unchanged=True,
                   batch_size=1, joint_batch=2, head_device="cpu", visual_device="cuda:0",
                   calibration=False, peak_allocated=torch.cuda.max_memory_allocated(device),
                   peak_reserved=torch.cuda.max_memory_reserved(device), seconds=time.monotonic()-started)
    return summary


def main():
    parser = argparse.ArgumentParser()
    for name in ("inputs", "weights", "bert", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    print(json.dumps(run(parser.parse_args()), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
