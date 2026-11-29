# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 本机后端显存等待与取消
import csv
import io
from pathlib import Path
import subprocess
import sys
import time
import json


def wait_for_gpu(config, deadline):
    if config.gpu_min_free_mb == 0:
        return
    if not config.gpu_uuid:
        raise ValueError("显存等待需要明确gpu_uuid")
    while True:
        if config.cancel_file is not None and Path(config.cancel_file).exists():
            raise InterruptedError("显存等待已由取消文件终止")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("显存等待耗尽病例时间预算")
        result = subprocess.run(["nvidia-smi", "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"],
                                capture_output=True, encoding="utf-8", check=True, timeout=min(5, remaining))
        devices = {row[0].strip(): int(row[1].strip()) for row in csv.reader(io.StringIO(result.stdout))}
        if config.gpu_uuid not in devices:
            raise ValueError("指定GPU UUID不在本机设备列表")
        if devices[config.gpu_uuid] >= config.gpu_min_free_mb:
            return
        print(json.dumps({"stage": "waiting_gpu", "free_mb": devices[config.gpu_uuid],
                          "required_mb": config.gpu_min_free_mb, "reservation": False}), file=sys.stderr)
        time.sleep(min(1, remaining))
