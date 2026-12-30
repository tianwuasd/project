import argparse
import csv
import json
import math
import os
from pathlib import Path, PurePosixPath
import sys
import threading
import time

import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ablations_d.prepare42 import _plain, check
from e3data import load
from encoding_ct import digest


def image_rows(labels, prefix, subset):
    manifest = json.loads((labels / "split.json").read_text("utf-8-sig"))["prepared"]["manifest"]["cases"]
    ids = {m["case_id"]: m["roles"] for m in manifest}
    order = sorted(ids)
    roles = [[k for k in order if ids[k] == [role]] for role in ("train", "validation", "test")]
    check(len(ids) == len(manifest) == 1270 and list(map(len, roles)) == [686, 128, 456], "划分不符")
    if subset:
        roles = [[roles[0][j] for j in (2, 1)]]
    path = labels / "images-author-v2.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_id = {r["scan_id"]: r for r in rows}
    check(len(rows) == len(by_id) and sorted(by_id) == order, "影像清单与监督轴不一致")
    groups = []
    for role in roles:
        items = []
        for i, key in enumerate(role):
            r = by_id[key]
            source = PurePosixPath(r["path"])
            check(source.is_relative_to(prefix) and ".." not in source.parts and source != prefix,
                  "原图超出已有来源目录")
            check(r["orientation_checked"] == "yes" and r["geometry_policy"] == "chd1282-author-ras-v1"
                  and r["scale_status"] == "author_spacing" and r["offset"] == "1024", "作者空间或偏移不符")
            spacing = tuple(float(r[k]) for k in ("sx", "sy", "sz"))
            shape = tuple(int(r[k]) for k in ("nx", "ny", "nz"))
            check(all(math.isfinite(x) and x > 0 for x in spacing) and min(shape) > 0
                  and len(bytes.fromhex(r["sha256"])) == 32, "影像几何或摘要无效")
            items.append((i, str(source), spacing, 1024, r["sha256"], shape))
        groups.append(items)
    check(len({r[1] for role in groups for r in role}) == sum(map(len, roles)), "原图路径重复")
    return groups


def prepare(args):
    cfg = json.loads(args.paths.read_text("utf-8-sig"))["inputs"]
    base = args.paths.resolve().parents[2]
    paths = {key: base / cfg[key] for key in ("labels", "cache", "automatic", "plan", "evidence")}
    cache, labels = paths["cache"], paths["labels"]
    old = torch.load(args.pair, weights_only=True, map_location="cpu")
    ref = old["prepare42"]
    index = json.loads((cache / "index.json").read_text("utf-8-sig"))
    check(ref["selected_train_offsets"] == [2, 1] and index["identity"] == ref["cache_identity"]
          and index["axis"] == ref["cache_axis"] and digest(labels / "images-author-v2.csv") == ref["images_sha256"],
          "与两例冻结来源不同")
    rows = image_rows(labels, PurePosixPath(ref["server_reference_root"]), args.check)
    data = load(**paths, smoke=args.check)
    for i, j in enumerate((2, 1)):
        k = i if args.check else j
        check(rows[0][k][1:] == old["images"][i][1:], "两例映射不符")
        for field in ("v", "weak", "m", "m_mask", "y", "y_weight"):
            check(torch.equal(data["splits"][0][field][k], old["splits"][0][field][i]), "样本内容不符 " + field)
    check(data["plan"] == old["plan"] and torch.equal(data["text"], old["text"])
          and data["temperature"] == old["temperature"], "原始三表或文本变化")
    if args.check:
        from ablations_d.train_full42 import check_pair
        check(rows[0] == old["images"] and all(torch.equal(t, old["splits"][0][k])
              for k, t in data["splits"][0].items()), "两例训练输入不同")
        return check_pair(data)
    check(len(data["intervals"]) == 84, "预期 84 条有效群体约束")
    check(args.output and not args.output.exists() and args.output.parent.is_dir(), "包必须独占新建")
    data.update(images=rows, schema="D2-42.full.1", source=dict(
        cache_identity=index["identity"], cache_axis=index["axis"], images=ref["images_sha256"],
        split=digest(labels / "split.json"), inputs={k: digest(paths[k]) for k in ("automatic", "plan", "evidence")}))
    data = _plain(data)
    with args.output.open("xb") as f:
        torch.save(data, f)
        f.flush()
        os.fsync(f.fileno())
    size = args.output.stat().st_size
    check(size <= 64 * 2**20, "超出包容量")
    other = torch.load(args.output, map_location="cpu", weights_only=True)
    check(other["images"] == rows and other["plan"] == data["plan"] and other["source"] == data["source"]
          and torch.equal(other["text"], data["text"]), "输入元数据回读不一致")
    for a, b in zip(other["splits"], data["splits"], strict=True):
        check(all(torch.equal(a[k], b[k]) for k in b), "张量回读不符")
    return dict(samples=list(map(len, rows)), intervals=len(data["intervals"]), ct_arrays=0, updates=0,
                bytes=size, sha256=digest(args.output), readback=True)


if __name__ == "__main__":
    start = time.monotonic()
    proc = psutil.Process()
    proc.cpu_affinity(proc.cpu_affinity()[:4])
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    peak = [0]

    def guard():
        while True:
            peak[0] = max(peak[0], proc.memory_info().rss)
            if peak[0] > 6 * 2**30 or time.monotonic() - start > 870:
                os._exit(124)
            time.sleep(.1)

    threading.Thread(target=guard, daemon=True).start()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--paths", required=True, type=Path)
    parser.add_argument("--pair", required=True, type=Path)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--check", action="store_true")
    output.add_argument("--output", type=Path)
    result = prepare(parser.parse_args())
    print(json.dumps(dict(result, seconds=time.monotonic()-start, rss_sample_peak=peak[0]), allow_nan=False))
