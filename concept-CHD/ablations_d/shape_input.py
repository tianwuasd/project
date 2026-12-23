# 2026-12-23 先心代码助手1-2。D 系列三维形状输入，仅读取分割及身份、几何元数据。
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from scipy.ndimage import find_objects

from e3data import _json, _selected


# CHD1282 细类标签 1..10，与 Xu morphology.LABELS 对齐。0 是背景。
LABELS = ("LV", "RV", "LA", "RA", "AO", "PA", "Myo", "SVC", "IVC", "PV")
ROLES = ("train", "validation", "test")


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _roster(data, labels, smoke):
    spec = _json(labels / "split.json")
    _check(spec["version"].endswith("_v2.4"), "形状输入需要 v2.4")
    manifest = spec["prepared"]["manifest"]["cases"]
    roles = {r["case_id"]: r["roles"][0] for r in manifest if len(r["roles"]) == 1}
    _check(len(roles) == len(manifest) == 1270, "冻结清单重复或角色不唯一")
    parts = [[k for k in sorted(roles) if roles[k] == role] for role in ROLES]
    _check(list(map(len, parts)) == [686, 128, 456], "划分数量异常")
    if smoke:
        parts = [[parts[0][i] for i in (2, 1)]]
    _check(len(data["splits"]) == len(parts), "短测与正式分区不匹配")
    records = _selected(labels / "cases.csv", set(sum(parts, [])))
    used = set()
    for keys, batch in zip(parts, data["splits"], strict=True):
        _check("shape3d" not in batch and "visible3d" not in batch, "禁止重复装配形状")
        patients = [records[k]["subject_group"] for k in keys]
        ordered = {p: i for i, p in enumerate(dict.fromkeys(patients))}
        counts = Counter(patients)
        _check(all(patients) and used.isdisjoint(ordered) and (not smoke or len(ordered) == 2),
               "患者身份缺失、跨折重复或短测未分离")
        used.update(ordered)
        index = torch.tensor([ordered[p] for p in patients])
        weight = torch.tensor([1. / counts[p] for p in patients], dtype=torch.float32)
        _check(len(batch["v"]) == len(keys) and torch.equal(index, batch["patient_index"])
               and torch.allclose(weight, batch["patient_weight"].float()), "形状与患者顺序或权重不一致")
        for k in keys:
            row = records[k]
            _check(k and Path(k).name == k and not any(c in k for c in ("/", "\\", ":"))
                   and row["label_file"] == k + ".nii.gz" and row["scale_status"] == "author_spacing",
                   "分割键或作者间距来源无效")
    return parts, records


def _path(root, name, auto):
    if auto:
        candidates = [root / name]
    else:
        candidates = [root / part / "labels" / name for part in ("native", "review_required")]
    matches = [f for f in candidates if f.is_file()]
    _check(len(matches) == 1, "对应来源缺少唯一的分割文件")
    path = matches[0]
    _check(not path.is_symlink() and path.resolve(strict=True).is_relative_to(root),
           "分割路径超出该折指定来源")
    return path


def _geometry(nib, image, row):
    grid = tuple(int(x) for x in row["shape_xyz"].split("x"))
    spacing = np.asarray([float(row[f"spacing_{j}_mm"]) for j in "xyz"])
    _check(len(grid) == 3 and min(grid) > 0 and image.shape == grid, "分割与原始 XYZ 网格不一致")
    _check(np.isfinite(spacing).all() and (spacing > 0).all(), "无有效作者间距")
    affine = image.affine
    units = image.header.get_xyzt_units()[0]
    _check(units in ("mm", "unknown") and np.isfinite(affine).all(), "空间单位或仿射异常")
    q, qc = image.get_qform(coded=True)
    s, sc = image.get_sform(coded=True)
    _check(qc or sc, "缺少有效方向信息，禁止使用默认回退仿射")
    if qc and sc:
        _check(np.allclose(q, s, atol=1.e-3, rtol=1.e-5), "分割 qform 与 sform 冲突")
    size = nib.affines.voxel_sizes(affine)
    _check(np.isfinite(size).all() and (size > 0).all(), "退化分割网格")
    direction = affine[:3, :3] / size
    orient = nib.orientations.io_orientation(affine)
    _check(np.isfinite(orient).all() and sorted(orient[:, 0].tolist()) == [0., 1., 2.],
           "方向轴不完整")
    axes = orient[:, 0].astype(int)
    _check(np.allclose(direction, np.eye(3)[:, axes] * orient[:, 1], atol=1.e-4, rtol=0),
           "存在斜切或斜轴，单纯换轴与翻转不能统一解剖方向")
    # 此数据历史原图用单位网格表达索引，真实尺度来自作者表。拒绝第三套冲突尺度。
    def kind(step):
        if np.allclose(step, spacing, rtol=1.e-4, atol=1.e-5):
            return "author"
        _check(np.allclose(step, 1., rtol=0, atol=1.e-5), "分割间距与作者间距、单位网格均不符")
        return "index"

    policy = "affine_" + kind(size) + "_header_" + kind(image.header.get_zooms())
    return orient, spacing[np.argsort(axes)], policy, "".join(nib.aff2axcodes(affine)), units


def _bins(frame, region, spacing):
    # 边界按完整体素外缘定义，位置按体素中心定义。内部边界上的点归入较高一格。
    start = np.array([sl.start for sl in frame])
    stop = np.array([sl.stop for sl in frame])
    side = float(np.max((stop - start) * spacing))
    lut = []
    for i, sl in enumerate(region):
        twice = 2 * np.arange(sl.start, sl.stop) + 1 - start[i] - stop[i]
        cell = np.floor(2 + 2 * twice * spacing[i] / side).astype(np.int64)
        _check(cell.min() >= 0 and cell.max() <= 3, "体素中心超出等比例立方体")
        lut.append(cell * (16, 4, 1)[i])
    return lut


def _histograms(mask):
    boxes = find_objects(mask, max_label=10)
    present = [b for b in boxes if b is not None]
    _check(present, "空分割不允许生成形状")
    frame = tuple(slice(min(b[i].start for b in present), max(b[i].stop for b in present))
                  for i in range(3))
    return boxes, frame


def _one(nib, path, row):
    image = nib.load(path, mmap="r", keep_file_open=False)
    orient, spacing, policy, axes, units = _geometry(nib, image, row)
    vox = np.asanyarray(image.dataobj)
    _check(vox.dtype.kind in "iuf" and vox.min() >= 0 and vox.max() <= 10, "掩膜标签必须在 0..10")
    if vox.dtype.kind == "f":
        for i in range(0, vox.shape[2], 8):
            slab = vox[:, :, i:i+8]
            _check(np.array_equal(slab, np.rint(slab)), "分割标签不是有限整数")
        del slab
    # RAS+ 只对存储轴做排列和翻转，保留原体素，不插值。
    mask = nib.orientations.apply_orientation(vox.astype(np.uint8, copy=False), orient)
    del vox, image
    boxes, frame = _histograms(mask)
    features = np.zeros((10, 128), dtype=np.float32)
    visible = np.zeros(10, dtype=np.float32)
    for j, box in enumerate(boxes):
        if box is None:
            continue
        region = mask[box]
        maps = [_bins(cube, box, spacing) for cube in (box, frame)]
        counts = np.zeros((2, 64), dtype=np.int64)
        # 逐薄层处理，避免为整幅图或所有前景同时创建三套坐标。
        for i in range(0, region.shape[2], 8):
            x, y, z = np.nonzero(region[:, :, i:i+8] == j+1)
            z += i
            for idx, (a, b, c) in enumerate(maps):
                counts[idx] += np.bincount(a[x] + b[y] + c[z], minlength=64)
        n = counts.sum(1)
        _check(n[0] == n[1] and n[0] > 0, "局部与全局计数不一致")
        features[j] = np.sqrt(counts.reshape(-1) / n[0])
        visible[j] = 1.
    _check(np.allclose(np.square(features.reshape(10, 2, 64)).sum(2), visible[:, None],
                       rtol=0, atol=1.e-6), "形状质量不守恒")
    return features, visible, policy, axes, units


def _summary(features, visible):
    report = {}
    for j, name in enumerate(LABELS):
        seen = visible[:, j].astype(bool)
        n = int(seen.sum())
        row = dict(label=j+1, visible=n, missing=len(visible)-n)
        for frame, values in zip(("local", "global"), np.split(features[seen, j], 2, axis=1)):
            row[frame] = dict(
                occupied_bins_mean=float((values > 0).sum(1).mean()) if n else None,
                mean_bin_sd=float(values.std(axis=0).mean()) if n else None)
        report[name] = row
    return report


def attach(data, labels, manual, automatic, smoke=False, workers=4):
    """按 e3data 的折序原位附加未标准化的 CPU 形状及可见位。只返回匿名汇总。"""
    import nibabel as nib

    start = monotonic()
    _check(type(workers) is int and 1 <= workers <= 4, "形状读取线程数须在 1 至 4 之间")
    parts, records = _roster(data, Path(labels), smoke)
    manual = Path(manual).resolve(strict=True)
    if not smoke:
        automatic = Path(automatic).resolve(strict=True)
    report = dict(labels=list(LABELS), orientation="RAS", scale="v2.4 author_spacing in mm",
                  method="sqrt(voxel fraction), local then global, 4x4x4, Z fastest",
                  grid_check="mask shape vs metadata, coded orientation and spacing; no CT read",
                  workers=workers, smoke=smoke, splits={})
    tensors, done = [], 0
    total = sum(map(len, parts))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for role, keys in zip(ROLES, parts):
            began = monotonic()
            auto = role == "test"
            root = automatic if auto else manual
            hist, axes, units = Counter(), Counter(), Counter()
            feat = np.empty((len(keys), 10, 128), dtype=np.float32)
            vis = np.empty((len(keys), 10), dtype=np.float32)
            # 每个工作线程同时只持有一份掩膜。按小批提交，避免异常后仍排队整折。
            for first in range(0, len(keys), workers):
                jobs = [pool.submit(_one, nib, _path(root, records[k]["label_file"], auto), records[k])
                        for k in keys[first:first+workers]]
                for i, job in enumerate(jobs, first):
                    feat[i], vis[i], scale, axis, unit = job.result()
                    hist[scale] += 1
                    axes[axis] += 1
                    units[unit] += 1
                    done += 1
                    if done % 50 == 0 or done == total:
                        print(f"shape3d {done}/{total} {monotonic()-start:.1f}s", flush=True)
            tensors.append((torch.from_numpy(feat), torch.from_numpy(vis)))
            elapsed = monotonic() - began
            report["splits"][role] = dict(
                source="sixway_auto" if auto else "manual", scans=len(keys),
                grid_verified=len(keys), spacing_policy=dict(hist), input_axes=dict(axes),
                spatial_units=dict(units), missing_total=int((vis == 0).sum()),
                scans_missing_any=int((vis == 0).any(1).sum()), structures=_summary(feat, vis),
                seconds=elapsed, scans_per_second=len(keys)/max(elapsed, 1.e-9))
    for batch, (features, visible) in zip(data["splits"], tensors, strict=True):
        batch.update(shape3d=features, visible3d=visible)
    report.update(scans=done, seconds=monotonic()-start)
    return report
