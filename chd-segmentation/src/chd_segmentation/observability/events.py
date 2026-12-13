from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import wraps
import json
import os
import sys
from pathlib import Path
import threading
from time import perf_counter
import traceback

from filelock import FileLock, Timeout

from ..artifacts.store import require_output,json_dumps


_event_guards = {}
_event_guards_lock = threading.Lock()


def _reset_event_guards():
    global _event_guards, _event_guards_lock
    _event_guards = {}
    _event_guards_lock = threading.Lock()


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_reset_event_guards)


@contextmanager
def _event_lock(path):
    lock_path = path.parent.resolve()/path.name
    key = os.path.normcase(str(lock_path))
    with _event_guards_lock:
        guard = _event_guards.setdefault(key, threading.RLock())
    deadline = perf_counter()+30
    if not guard.acquire(timeout=30):
        raise Timeout(key)
    try:
        with FileLock(str(lock_path), timeout=30, is_singleton=True).acquire(timeout=max(0, deadline-perf_counter())):
            yield
    finally:
        guard.release()


# 2026-12-13，N1：显式诊断运行由控制端接管应用日志，默认文件行为保持。
def local_log_enabled():
    value = os.environ.get('CHD_Q3_LOCAL_LOG')
    if value not in (None, '1'):
        raise ValueError('CHD_Q3_LOCAL_LOG仅允许显式值1或不设置')
    return value == '1'


def event(directory, kind, console=True, **fields):
    record = {"time_utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid(), "event": kind, **fields}
    line = json_dumps(record,
                      ensure_ascii=False, allow_nan=False) + "\n"
    if local_log_enabled():
        print(line, end="", file=sys.stderr, flush=True)
        return
    if directory is not None:
        path = Path(directory) / "events.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        # 同路径线程先互斥；进程间文件锁仍覆盖完整轮转和追加。
        with _event_lock(path.with_suffix('.lock')):
            if path.exists() and path.stat().st_size + len(line.encode("utf-8")) > 16 * 1024 ** 2:
                for index in range(3, 0, -1):
                    old = path.with_suffix(f".jsonl.{index}")
                    if old.exists():
                        if index == 3:
                            old.unlink()
                        else:
                            old.replace(path.with_suffix(f".jsonl.{index + 1}"))
                path.replace(path.with_suffix(".jsonl.1"))
            with path.open("a", encoding="utf-8") as stream:
                stream.write(line)
                stream.flush()
    if console:
        print(line, end="", flush=True)


def log_directory(config):
    return require_output(config["run_dir"], config["work_root"],
                          [config["manifest"], config["pretrained"], Path(__file__).parents[3]])


class Stage:
    def __init__(self, directory, name, heartbeat_seconds=15, enabled=True, console=True, **fields):
        self.directory, self.name, self.interval = directory, name, heartbeat_seconds
        self.enabled, self.fields = enabled, fields
        self.console = console
        self.stop = threading.Event()
        self.guard = threading.Lock()

    def emit(self, kind, console=None, **fields):
        if self.enabled:
            with self.guard:
                current = dict(self.fields)
            event(self.directory, kind, stage=self.name, elapsed_seconds=perf_counter() - self.started,
                  console=self.console if console is None else console, **{**current, **fields})

    def update(self, **fields):
        with self.guard:
            self.fields.update(fields)

    def _heartbeat(self):
        while not self.stop.wait(self.interval):
            self.emit("heartbeat", console=True, message="进程仍在等待当前阶段结束；心跳不代表病例或训练步已完成")

    def __enter__(self):
        self.started = perf_counter()
        if self.enabled:
            self.emit("stage_started")
            if self.interval > 0:
                self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="progress")
                self.future = self.executor.submit(self._heartbeat)
        return self

    def __exit__(self, exception_type, exception, trace):
        if self.enabled:
            heartbeat_error = None
            if self.interval > 0:
                self.stop.set()
                self.executor.shutdown(wait=True)
                heartbeat_error = self.future.exception()
            primary = exception if exception is not None else heartbeat_error
            if exception is not None and heartbeat_error is not None:
                exception.add_note('阶段心跳同时失败：\n'+''.join(traceback.format_exception(heartbeat_error)))
            fields = {} if primary is None else {
                'error_type': type(primary).__name__, 'error': str(primary),
                'traceback': ''.join(traceback.format_exception(primary))}
            if heartbeat_error is not None:
                fields['heartbeat_error'] = dict(type=type(heartbeat_error).__name__, message=str(heartbeat_error))
            if primary is None:
                self.emit('stage_completed' if primary is None else 'stage_failed', **fields)
            else:
                with ThreadPoolExecutor(max_workers=1, thread_name_prefix='progress-close') as executor:
                    log_error = executor.submit(self.emit, 'stage_failed', **fields).exception()
                if log_error is not None:
                    primary.add_note('阶段结束日志同时失败：\n'+''.join(traceback.format_exception(log_error)))
            if exception is None and heartbeat_error is not None:
                raise heartbeat_error
        return False


def stage(config, name, **fields):
    settings = config.get("logging", {})
    return Stage(log_directory(config), name, settings.get("heartbeat_seconds", 15), **fields)


def logged(name, config_argument=0, config_key=None):
    def decorate(function):
        @wraps(function)
        def invoke(*args, **kwargs):
            config = args[config_argument] if len(args) > config_argument else kwargs["config"]
            if config_key is not None:
                config = config[config_key]
            fields = {"rank": args[0]} if config_key is not None else {}
            with stage(config, name, dataset=config["dataset"], fold=config["fold"], **fields):
                return function(*args, **kwargs)
        return invoke
    return decorate


def logged_directory(name):
    def decorate(function):
        @wraps(function)
        def invoke(directory, *args, **kwargs):
            with Stage(directory, name):
                return function(directory, *args, **kwargs)
        return invoke
    return decorate
