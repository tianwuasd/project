from __future__ import annotations

import ctypes
import math
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from uuid import UUID

import psutil


def _groups():
    # 同时检查当前 cgroup v2 和可见上级的限制。
    root = Path("/sys/fs/cgroup")
    if sys.platform != "linux" or not (root / "cgroup.controllers").exists():
        return
    entry = next(line for line in Path("/proc/self/cgroup").read_text().splitlines()
                 if line.startswith("0::"))
    path = (root / entry[3:].lstrip("/")).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("无法定位本进程 cgroup")
    while True:
        yield path
        if path == root:
            break
        path = path.parent


def _allowed():
    return sorted(os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity")
                  else psutil.Process().cpu_affinity())


def _quotas():
    for group in _groups():
        file = group / "cpu.max"
        if file.exists():
            quota, period = file.read_text().split()
            if quota != "max":
                yield group, int(quota) / int(period)


def cpu_threads(workers: int) -> int:
    if workers < 1:
        raise ValueError("进程数须为正")
    slots = min([len(_allowed()), *(int(limit) for _, limit in _quotas())])
    return max(1, slots // workers)


def _usage(group):
    return int(dict(line.split() for line in (group / 'cpu.stat').read_text().splitlines())['usage_usec'])


def _available():
    # 仅在当前进程可用的 CPU 中采样，同时扣除同一配额中已经消耗的算力。
    allowed = _allowed()
    quotas = [(g, limit, _usage(g)) for g, limit in _quotas()]
    start = time.monotonic()
    busy = psutil.cpu_percent(interval=0.5, percpu=True)
    duration = (time.monotonic() - start) * 1e6
    capacity = sum((100 - busy[i]) / 100 for i in allowed)
    for group, limit, before in quotas:
        capacity = min(capacity, limit - (_usage(group) - before) / duration)
    return sorted(allowed, key=busy.__getitem__), max(0, int(capacity + 0.05))


def _reserve_cpu(stack, choices, requested, root):
    # 文件锁只协调共用同一目录的进程，进程退出即释放。
    import fcntl

    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    selected = []
    for index in choices:
        handle = stack.enter_context((root / f"cpu-{index}.lock").open("a"))
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            continue
        selected.append(index)
        if len(selected) == requested:
            break
    return selected


def memory_ready(extra=0) -> bool:
    host = psutil.virtual_memory()
    if (host.available - extra) * 20 < host.total:
        return False
    for group in _groups():
        for name in ("memory.max", "memory.high"):
            path = group / name
            if path.exists():
                limit = path.read_text().strip()
                if limit != "max" and (int((group / "memory.current").read_text()) + extra) * 20 > int(limit) * 19:
                    return False
    return True


def wait_memory(wait, extra=0):
    start = time.monotonic()
    while not memory_ready(extra):
        elapsed = time.monotonic() - start
        if wait is not None and elapsed >= wait:
            raise TimeoutError("等待内存余量超时")
        print("等待主机和 cgroup 的可用内存恢复", flush=True)
        time.sleep(30 if wait is None else min(30, wait-elapsed))


def preparation_bytes(row):
    import nibabel as nib

    _, path, (sx, sy, sz), _, _ = row[:5]
    x, y, z = nib.load(path).shape
    resized = int(z * (sz / 1.5)) * int(x * (sx / .75)) * int(y * (sy / .75))
    # 估计原图、连续副本、插值、缩放与填充张量。仅用于限制提前读取。
    return 4 * (2*x*y*z + 2*resized + 240*480*480)


def prefetch(rows, load, workers, wait):
    import torch

    pending = deque()
    cursor = 0
    pool = ThreadPoolExecutor(workers, thread_name_prefix='ct', initializer=torch.init_num_threads)
    try:
        while pending or cursor < len(rows):
            # 先消费已有结果，避免后台线程持有图像互相等待内存。
            while cursor < len(rows) and len(pending) < workers:
                row = rows[cursor]
                size = preparation_bytes(row)
                if pending and not memory_ready(size + sum(n for _, n in pending)):
                    break
                if not pending:
                    wait_memory(wait, size)
                pending.append((pool.submit(load, row), size))
                cursor += 1
            current = pending.popleft()[0].result()
            if cursor < len(rows):
                size = preparation_bytes(rows[cursor])
                if memory_ready(size + sum(n for _, n in pending)):
                    pending.append((pool.submit(load, rows[cursor]), size))
                    cursor += 1
            yield current
            del current
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def _visible(nv):
    # 用驱动实际可见的逻辑序号查询 UUID，避免把 NVML 物理索引当作 CUDA 索引。
    driver = ctypes.CDLL("libcuda.so.1")
    def call(fn, *args):
        code = fn(*args)
        if code:
            raise RuntimeError(f"{fn.__name__} 失败，CUDA 错误码 {code}")

    call(driver.cuInit, 0)
    total = ctypes.c_int()
    call(driver.cuDeviceGetCount, ctypes.byref(total))
    result = []
    for index in range(total.value):
        device = ctypes.c_int()
        call(driver.cuDeviceGet, ctypes.byref(device), index)
        raw = ctypes.create_string_buffer(16)
        call(driver.cuDeviceGetUuid_v2, raw, device)
        uid = "GPU-" + str(UUID(bytes=raw.raw))
        handle = nv.nvmlDeviceGetHandleByUUID(uid)
        if nv.nvmlDeviceGetUUID(handle) != uid:
            raise RuntimeError("无法确认完整 GPU 的 CUDA 与 NVML 映射")
        result.append((uid, handle))
    return result


def _idle(nv, handle):
    mem = nv.nvmlDeviceGetMemoryInfo(handle)
    return (mem.free * 10 >= mem.total * 9
            and nv.nvmlDeviceGetUtilizationRates(handle).gpu <= 5
            and not nv.nvmlDeviceGetComputeRunningProcesses(handle)
            and not nv.nvmlDeviceGetGraphicsRunningProcesses(handle))


def _claim(stack, nv, devices, choices, count, root):
    import fcntl

    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    selected = []
    for i in choices:
        uid, handle = devices[i]
        lock = stack.enter_context((root / (uid + ".lock")).open("a"))
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            # 非阻塞锁竞争只表示该卡正在由同账号的另一任务使用。
            continue
        if _idle(nv, handle):
            selected.append(i)
        else:
            lock.close()
        if len(selected) == count:
            # 2026-12-20 先心代码助手1-2，等 CPU/内存期间共享登记可能变化，取得锁后再次核准。
            registry = os.environ.get('CONCEPT_QUEUE_REGISTRY')
            if registry:
                from .queue_gpu import idle
                expected = {devices[j][0] for j in selected}
                if len(expected) != 2 or set(idle(expected, registry)) != expected:
                    break
                time.sleep(5)
                if set(idle(expected, registry)) != expected:
                    break
            if all(_idle(nv, devices[j][1]) for j in selected):
                return [f"cuda:{j}" for j in selected]
            break
    return []


@contextmanager
def allocate(count: int, ids: list[int] | None = None, wait: float | None = None,
             *, threads=None, lock_dir=None, readonly=False, persistent_memory=False):
    if count not in range(5) or (wait is not None and (wait < 0 or not math.isfinite(wait))):
        raise ValueError("GPU 数量应为 0 至 4，等待秒数须为非负有限值或 None")
    if ids is not None and (len(ids) != count or len(set(ids)) != count):
        raise ValueError("指定的 CUDA 逻辑序号须唯一，数量与申请一致")
    if threads is not None and (type(threads) is not int or threads < 1):
        raise ValueError("CPU 线程总数须为正整数")
    if readonly and (count or lock_dir):
        raise ValueError("只读审计不能申请 GPU 或创建锁")
    root = None if readonly else (lock_dir or Path.home() / ".local" / "state" / "concept-CHD")
    start = time.monotonic()
    with ExitStack() as session:
        if count:
            if sys.platform != "linux":
                raise RuntimeError("自动 GPU 调度需要 Linux")
            import pynvml as nv

            nv.nvmlInit()
            session.callback(nv.nvmlShutdown)
            devices = _visible(nv)
            choices = list(range(len(devices))) if ids is None else ids
            if count > len(devices) or any(i not in range(len(devices)) for i in choices):
                raise ValueError("可见 GPU 数量不足或所选序号不可见，请核对 CUDA_VISIBLE_DEVICES")
        while True:
            with ExitStack() as claims:
                reason = "等待主机及 cgroup 内存余量"
                ready = memory_ready()
                waiting_memory = persistent_memory and not ready
                assigned = []
                if ready and threads is not None:
                    cpus, available = _available()
                    if available >= threads and len(cpus) >= threads:
                        assigned = (_reserve_cpu(claims, cpus, threads, root)
                                    if sys.platform == "linux" and not readonly else cpus[:threads])
                        available = len(assigned)
                    ready = len(assigned) == threads
                    reason = f"等待 CPU 线程，申请 {threads}，当前可用 {available}"
                if ready:
                    reason = f"等待 {count} 张空闲 GPU"
                    chosen = _claim(claims, nv, devices, choices, count, root) if count else ["cpu"]
                    if chosen:
                        if assigned and sys.platform == "linux":
                            original = os.sched_getaffinity(0)
                            os.sched_setaffinity(0, assigned)
                            claims.callback(os.sched_setaffinity, 0, original)
                        yield chosen
                        return
            # 本轮不足时先释放全部已选卡，再等待下一轮。
            elapsed = time.monotonic() - start
            if not waiting_memory and wait is not None and elapsed >= wait:
                raise TimeoutError(reason)
            print(f"{reason}，已等待 {elapsed:.0f} 秒", file=sys.stderr, flush=True)
            paused = time.monotonic()
            time.sleep(30 if waiting_memory or wait is None else min(30, wait - elapsed))
            if waiting_memory:
                start += time.monotonic() - paused
