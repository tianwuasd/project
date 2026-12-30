import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def write_result(root, name, item):
    dest = root / name
    partial = dest.with_suffix(".partial")
    with partial.open("w", encoding="utf8") as f:
        json.dump(item, f, allow_nan=False, separators=(",", ":"))
        f.flush()
        os.fsync(f.fileno())
    os.replace(partial, dest)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for key in ("base", "vendor", "registry", "inputs", "weights", "bert", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    for key in ("revision", "base-revision", "inputs-sha"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    with args.vendor.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != "6d6edce17776d2685ec46022b88526ddc8f0dc90c99784cd251a47de5669d509":
            raise ValueError("调度库与已验版本不一致")
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(args.base), str(args.vendor)]
    from chd_segmentation.acceleration import ResourceDemand, ResourceSession, RuntimeRequest
    from chd_segmentation.acceleration.host import host_capacity
    from chd_segmentation.acceleration.legacy import SessionGuard
    capacity = host_capacity()
    resources = dict(device="cuda", cpu_threads=8, cpu_processes=1, cpu_fraction=.95,
                     memory_policy="host_fraction", ram_fraction=.95, memory_margin_fraction=0.,
                     reserve_ram_bytes=max(2**30, int(capacity["total_bytes"]*.05)), max_wait=None,
                     gpu_ids=None, gpu_count=1, min_gpus=None, precision="fp32", share=False,
                     wait_seconds=None, batch_layout=None, vram_reserve_bytes=4*2**30,
                     peak_margin=1.2, vram_reserve_fraction=.1, gpu_query_timeout_seconds=30,
                     gpu_query_retries=2, share_window_seconds=30)
    demand = ResourceDemand(workspace_bytes=24*2**30, cpu_slots=8, gpu_count=1, local_batches=[1])
    request = RuntimeRequest(str(args.output), "training", args.registry, str(args.output), resources, demand)
    allowed = set(os.environ["CUDA_VISIBLE_DEVICES"].split(","))
    print("D2-42 waiting for one GPU", args.revision, flush=True)
    with ResourceSession(request) as session, SessionGuard(session.handle) as guard:
        gpu, = session.allocation.gpus
        if gpu["uuid"] not in allowed:
            raise RuntimeError("设备超出授权范围")
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
        import torch
        if torch.cuda.is_initialized() or torch.cuda.device_count() != 1:
            raise RuntimeError("单卡隔离检查失败")
        torch.set_num_threads(8)
        torch.set_num_interop_threads(1)
        from ablations_d.train_full42 import run
        guard.check_active()
        print("D2-42 single GPU ready", gpu["uuid"], flush=True)
        result = run(args, guard.check_active)
        guard.check_active()
        write_result(args.output, "metrics.json", result)
        summary = {k: v for k, v in result.items() if k not in ("history", "validation", "test")}
        for role in ("validation", "test"):
            summary[role] = {k: result[role]["full_any"][k] for k in ("overall", "macro")}
        write_result(args.output, "summary.json", summary)
        print("D2-42 complete", result["updates"], result["peak_allocated"], flush=True)


if __name__ == "__main__":
    main()
