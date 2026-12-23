# 2026-12-23 科研助手1-2。每项数学概念只用验证折确定分类点，独立复核疾病层。
import numpy as np
import torch

from ablations_d import batch as runner, combined, fusion, further
from e3metrics import _diseases


def _binary(y, p, threshold):
    b = p >= threshold
    tp, fp, fn, tn = (int(x.sum()) for x in (b & y, b & ~y, ~b & y, ~b & ~y))
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None)


def thresholds(net, names, validation, v, test, t):
    results = {}
    for j in torch.where(net.active)[0].tolist():
        a = validation["m_mask"][:, j].bool()
        y, p = validation["m"][a, j].bool().numpy(), v["p"][a, 134 + j].numpy()
        use = int(y.sum()) >= 2 and int((~y).sum()) >= 2
        threshold = .5
        if use:
            grid = np.arange(1, 20) / 20
            threshold = float(max(grid, key=lambda x: (_binary(y, p, x)["f1"], -abs(x - .5), x)))
        b = test["m_mask"][:, j].bool()
        yt, pt = test["m"][b, j].bool().numpy(), t["p"][b, 134 + j].numpy()
        results[names[134 + j]] = dict(fitted=use, point=threshold, validation_pos=int(y.sum()),
            validation_neg=int((~y).sum()), validation=_binary(y, p, threshold),
            fixed=_binary(yt, pt, .5), selected=_binary(yt, pt, threshold))
    return results


def audit(data, smoke, net, row, out, q, test):
    if net.training or not q.isfinite().all():
        raise ValueError("评价态异常")
    plain = further.reconstruct(net, out)
    runner.inspect_model(net, row, out, plain, test, data, smoke)
    expected = fusion.recompute(net, out, test)
    row["forward_max_diff"] = float((expected - q).abs().max())
    if not torch.allclose(q, expected, rtol=1.e-6, atol=2.e-6):
        raise ValueError("联合读出未通过独立计算")
    if len(net.reader):
        row["output_norm"] = float(net.reader["output"].norm())
        if row["output_norm"] <= 0:
            raise ValueError("增量参数未更新")
    elif not torch.equal(plain, q):
        raise ValueError("基础预测发生偏移")
    if net.fusion_kind in fusion.IMAGE:
        removed = fusion.predict(net, out.copy(), test, disable_image=True)
        rebuilt = fusion.recompute(net, out, test, disable_image=True)
        if not torch.allclose(removed, rebuilt, rtol=1.e-6, atol=2.e-6):
            raise ValueError("关闭图像支路后的疾病分数有误")
        if net.fusion_kind != "joint" and not torch.equal(plain, removed):
            raise ValueError("图像分支未完全关闭")
        row["image_delta"] = float((q[:, net.fusion_js] - removed[:, net.fusion_js]).abs().mean())
        columns = {n: j for j, n in enumerate(data["diseases"])}
        row["without_image"] = _diseases(removed.double().numpy(), test["y"].numpy(), columns)
    val = test if smoke else data["splits"][1]
    vout = net(val)
    vq = net.predict(vout, val)
    row["calibrated_math"] = thresholds(net, data["concepts"], val, vout, test, out)
    if len(row["calibrated_math"]) != 31:
        raise ValueError("数学概念轴缺失")
    row["gamma_check"] = combined.compare(data, vq, q, smoke)["39"]
