# 2026-12-24 先心代码助手4。D2-42 两例输入和张量包。
import argparse
import csv
import json
import math
import os
import sys
import threading
import time
from pathlib import Path, PurePosixPath, PureWindowsPath

import torch
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from e3data import load
from encoding_ct import digest


def check(flag, message):
    if not flag:
        raise ValueError(message)


def _plain(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, Path):
        return str(value)
    if type(value) in (str, int, bool, type(None)):
        return value
    if type(value) is float:
        check(math.isfinite(value), "输出元数据含非有限数值")
        return value
    if type(value) is dict:
        check(all(type(k) in (str, int) for k in value), "输出字典键类型无效")
        return {k: _plain(v) for k, v in value.items()}
    if type(value) in (list, tuple):
        result = [_plain(v) for v in value]
        return tuple(result) if type(value) is tuple else result
    raise TypeError("输出仅接受weights_only可消费的张量与原生容器")


def _path(value, source_prefix, image_root):
    if source_prefix is None:
        check(Path(value).is_absolute(), "影像路径须为当前机器绝对路径或显式重绑定")
        return Path(value).resolve(strict=True)
    cls = PureWindowsPath if PureWindowsPath(source_prefix).drive else PurePosixPath
    original, prefix = cls(value), cls(source_prefix)
    check(original.is_absolute() and prefix.is_absolute(), "来源路径前缀必须为绝对路径")
    relative = original.relative_to(prefix)
    check(relative.parts and not any(k in ("..", ".") for k in relative.parts), "来源相对路径不安全")
    root = image_root.resolve(strict=True)
    path = root.joinpath(*relative.parts).resolve(strict=True)
    check(path.is_relative_to(root), "重绑定路径超出声明根")
    return path


def prepare(args):
    labels = args.labels.resolve(strict=True)
    images = args.images.resolve(strict=True) if args.images else labels / "images-author-v2.csv"
    check(digest(images) == args.images_sha256, "影像清单内容与批准摘要不符")
    cache = args.cache.resolve(strict=True)
    with (cache / "index.json").open(encoding="utf-8-sig") as stream:
        index = json.load(stream)
    check(index["identity"] == args.cache_identity, "缓存科学身份与指定身份不同")
    with (labels / "split.json").open(encoding="utf-8-sig") as stream:
        spec = json.load(stream)
    manifest = spec["prepared"]["manifest"]["cases"]
    roles = {}
    for row in manifest:
        check(row["case_id"] not in roles and len(row["roles"]) == 1, "冻结名单重复或角色含糊")
        roles[row["case_id"]] = row["roles"][0]
    order = sorted(roles)
    train = [k for k in order if roles[k] == "train"]
    check(len(order) == 1270 and len(train) == 686, "要求原冻结1270扫描及686训练轴")
    chosen = [train[i] for i in (2, 1)]
    check(len(set(chosen)) == 2, "两例训练选择重复")
    selected = {}
    seen = set()
    with images.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        expected = ["scan_id", "path", "sx", "sy", "sz", "offset", "orientation_checked", "sha256",
                    "geometry_policy", "scale_status", "nx", "ny", "nz"]
        check(reader.fieldnames == expected, "需要完整images-author-v2字段及顺序")
        for row in reader:
            key = row["scan_id"]
            check(key not in seen, "影像清单扫描键重复")
            seen.add(key)
            if key in chosen:
                selected[key] = row
    check(seen == set(order) and set(selected) == set(chosen), "影像清单与冻结扫描轴不符")
    rows = []
    for local_index, key in enumerate(chosen):
        row = selected[key]
        check(row["orientation_checked"] == "yes" and row["geometry_policy"] == "chd1282-author-ras-v1"
              and row["scale_status"] == "author_spacing" and row["offset"] == "1024", "两例方向或强度合同不符")
        spacing = tuple(float(row[k]) for k in ("sx", "sy", "sz"))
        shape = tuple(int(row[k]) for k in ("nx", "ny", "nz"))
        check(all(math.isfinite(v) and v > 0 for v in spacing) and min(shape) > 0, "间距或形状无效")
        check(len(row["sha256"]) == 64 and len(bytes.fromhex(row["sha256"])) == 32, "影像摘要格式无效")
        if args.server_reference_root:
            root = PurePosixPath(args.server_reference_root)
            original = PurePosixPath(row["path"])
            check(root.is_absolute() and original.is_absolute() and ".." not in original.parts,
                  "服务器引用必须为安全绝对路径")
            check(original.is_relative_to(root) and original != root, "原CSV引用不在批准服务器根内")
            path = row["path"]
        else:
            path = _path(row["path"], args.source_prefix, args.image_root)
            check(path.is_file(), "两例原始CT路径不可读")
        # index为两例batch内顺序，全缓存索引另外保存，保证与data.splits[0]逐行对应。
        rows.append((local_index, str(path), spacing, 1024, row["sha256"], shape))
    check(rows[0][1] != rows[1][1], "两例指向同一原始CT")
    data = load(labels, cache, None, args.plan, args.evidence, smoke=True)
    check(len(data["splits"]) == 1 and data["splits"][0]["v"].shape == (2, 512), "短测数据轴异常")
    data["images"] = rows
    data["prepare42"] = dict(date="2026-12-24", author="先心代码助手4", smoke=True,
                             selected_train_offsets=[2, 1], selected_cache_indices=[order.index(k) for k in chosen],
                             cache_identity=index["identity"], cache_axis=index["axis"],
                             images_sha256=args.images_sha256,
                             selected_cache_sha256=[index["files"][f"{order.index(k)}.pt"] for k in chosen],
                             ct_arrays_read=False, images_hashed=False,
                             note="load_image verifies original CT digest and header when explicitly executed")
    return _plain(data)


def main():
    parser = argparse.ArgumentParser()
    for key in ("labels", "cache", "plan", "evidence", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--images-sha256", required=True)
    parser.add_argument("--cache-identity", required=True)
    parser.add_argument("--source-prefix")
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--server-reference-root")
    args = parser.parse_args()
    check((args.source_prefix is None) == (args.image_root is None), "重绑定必须同时指定源前缀和当前影像根")
    check(not args.server_reference_root or args.source_prefix is None, "原服务器引用不能同时重绑定")
    check(args.output.parent.is_dir() and not args.output.exists(), "输出父目录须存在且目标必须全新")
    data = prepare(args)
    data["prepare42"]["server_reference_root"] = args.server_reference_root
    data["prepare42"]["server_path_stat_checked"] = False if args.server_reference_root else True
    with args.output.open("xb") as stream:
        torch.save(data, stream)
    verified = torch.load(args.output, weights_only=True, map_location="cpu")
    check(verified["images"] == data["images"]
          and torch.equal(verified["splits"][0]["v"], data["splits"][0]["v"]), "安全加载后的两例轴不符")
    print(json.dumps(dict(samples=2, output=str(args.output), bytes=args.output.stat().st_size,
                          weights_only_readback=True, training_updates=0, ct_arrays_read=0)))


if __name__ == "__main__":
    started = time.monotonic()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    process = psutil.Process()
    process.cpu_affinity(process.cpu_affinity()[:4])
    def guard():
        while True:
            group = [process, *process.children(recursive=True)]
            if sum(p.memory_info().rss for p in group) > 6 * 1024**3 or time.monotonic() - started > 480:
                os._exit(124)
            time.sleep(.1)
    threading.Thread(target=guard, daemon=True).start()
    main()
