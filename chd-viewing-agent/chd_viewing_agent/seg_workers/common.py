# 2026-11-30 | GPT-6 / 先心agent项目助手1 | Worker输入白名单与可取消资源采样
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys
import time

import nibabel as nib
import numpy as np
import psutil

from ..contracts import CaseInput, Budget, require_ct_only
from ..input_guard import install_input_guard, register_generated_files, register_asset_roots
from ..segmentation_config import SegmentationConfig


def read_request():
    value = json.loads(sys.stdin.read())
    if set(value) - {"case", "config", "budget", "paths", "structures", "boxes", "revisions", "window", "spacing", "matrix", "stage"}:
        raise ValueError("未知Worker请求字段")
    value["case"] = CaseInput.model_validate(value["case"])
    require_ct_only(value["case"])
    value["config"] = SegmentationConfig.model_validate(value["config"])
    value["budget"] = Budget.model_validate(value["budget"])
    install_input_guard(value["case"])
    names = {"oriented_input.nii", "restore_prediction.nii.gz", "coarse_prediction.npy", "fine_prediction.npy", "candidate_prediction.npy"}
    paths = [Path(p).resolve() for p in value["paths"].values()]
    if len({p.parent for p in paths}) != 1 or {p.name for p in paths} != names or not paths[0].parent.name.startswith("chd-seg-"):
        raise ValueError("Worker临时文件不符合父进程的固定运行白名单")
    register_generated_files(paths, existing=True)
    settings = value["config"]
    register_asset_roots([settings.voxtell.source_root, settings.voxtell.weights_dir, settings.voxtell.embedding_bank.parent,
        settings.medsam3.adapter_root, settings.medsam3.official_root, settings.medsam3.checkpoint.parent,
        settings.voxtell.python.parent.parent, settings.medsam3.python.parent])
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
        CUDA_VISIBLE_DEVICES=str(settings.gpu_index), CUDA_CACHE_DISABLE="1", MPLBACKEND="Agg")
    return value


def check_resources(request, started):
    process = psutil.Process()
    rss = process.memory_info().rss
    memory = psutil.virtual_memory()
    budget = request["budget"]
    if rss > budget.ram_gb*1024**3 or memory.available < memory.total*(1-budget.available_fraction):
        raise MemoryError(f"Worker内存超过本批上限或整机{1-budget.available_fraction:.0%}保留量")
    if time.monotonic()-started > min(request["config"].total_timeout_sec, budget.max_seconds):
        raise TimeoutError("分割Worker时间预算耗尽")
    return rss


def load_ct(request):
    image = nib.load(request["case"].image)
    case = request["case"]
    region = tuple(slice(a, b) for a, b in case.roi_vox) if case.roi_vox else (slice(None),)*3
    array = np.asarray(image.dataobj[region], dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError("CT包含非有限值")
    return image, array


def worker_main(function):
    request = read_request()
    started = time.monotonic()
    with redirect_stdout(sys.stderr):
        result = function(request, started)
    print(json.dumps({**result, "mask_source": "prediction", "elapsed_sec": time.monotonic()-started}, allow_nan=False), flush=True)
