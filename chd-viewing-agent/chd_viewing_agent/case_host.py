# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 桌面复用现有常驻病例CLI与内存缓存
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import threading
import time

from .processes import stop_process_tree


class CaseHost:
    def __init__(self, command, cwd, timeout):
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        cwd=cwd, text=True, encoding="utf-8", shell=False,
                                        env=dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1"),
                                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                                        start_new_session=os.name != "nt")
        self.reader = ThreadPoolExecutor(max_workers=1)
        self.stderr = ""
        self.errors = threading.Thread(target=self.read_errors, daemon=True)
        self.errors.start()
        self.deadline = time.monotonic() + timeout
        self.inventory = None
        self.calls = 0
        self.latest_progress = None
        self.progress_history = []
        self.closed = False

    def read_errors(self):
        for line in self.process.stderr:
            self.stderr = (self.stderr + line)[-8192:]

    def read(self, job):
        while True:
            pending = self.reader.submit(self.process.stdout.readline, 16 * 1024**2 + 1)
            while not pending.done() and not job.cancelled.wait(0.05) and time.monotonic() < self.deadline:
                pass
            if not pending.done():
                self.close()
                if job.cancelled.is_set():
                    raise InterruptedError("已取消病例工具并释放缓存")
                raise TimeoutError("病例工具时间预算耗尽，已释放缓存")
            line = pending.result()
            if not line:
                self.close()
                raise RuntimeError("病例工具进程已结束：" + self.stderr)
            if len(line) > 16 * 1024**2:
                self.close()
                raise ValueError("病例工具输出超过16MiB")
            value = json.loads(line)
            if value.get("protocol") != "chd-progress-v1":
                return value
            self.latest_progress = value["event"]
            if self.latest_progress.get("phase", "").startswith("segmentation_"):
                self.progress_history.append({key: item for key, item in self.latest_progress.items() if key != "observation"})

    def execute(self, tool, arguments, job):
        if self.inventory is None:
            self.inventory = self.read(job)
            if self.inventory.get("protocol") != "chd-host-json-v1":
                self.close()
                raise ValueError("病例宿主协议不匹配")
            self.latest_progress = {"phase": "全心概览", "rounds": self.inventory.get("rounds", 1), "tool_calls": self.inventory.get("tool_calls_used", 1), "model_calls": 0,
                "observation": self.inventory.get("observation")}
        if self.process.poll() is not None:
            raise RuntimeError("病例缓存进程已结束，请释放缓存后重新打开")
        self.calls += 1
        self.process.stdin.write(json.dumps({"tool_name": tool, "arguments": arguments, "call_id": f"gui_{self.calls}"}) + "\n")
        self.process.stdin.flush()
        return self.read(job)

    def close(self):
        if self.closed:
            return
        stop_process_tree(self.process)
        self.reader.shutdown(wait=True, cancel_futures=True)
        self.errors.join(timeout=2)
        self.process.stdin.close()
        self.process.stdout.close()
        self.process.stderr.close()
        self.closed = True
