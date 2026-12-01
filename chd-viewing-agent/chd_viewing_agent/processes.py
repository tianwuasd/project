# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 核实整棵进程树退出，允许关闭过程中自然退出
import os
import locale
import signal
import subprocess

import psutil


def stop_process_tree(process):
    rows = {p.pid: p for p in psutil.process_iter(["pid", "ppid"], ad_value=None)}
    owned = {process.pid}
    while True:
        expanded = owned | {pid for pid, p in rows.items() if p.info["ppid"] in owned}
        if expanded == owned:
            break
        owned = expanded
    tracked = [rows[pid] for pid in owned if pid in rows]
    result = None
    if process.poll() is None:
        if os.name == "nt":
            result = subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                capture_output=True, check=False, creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            os.killpg(process.pid, signal.SIGKILL)
    _, alive = psutil.wait_procs(tracked, timeout=5)
    if alive or process.poll() is None:
        detail = "" if result is None else (result.stderr + result.stdout).decode(locale.getencoding(), errors="replace")[-2000:]
        raise RuntimeError(f"本批进程树尚未确认退出：{[p.pid for p in alive]}；{detail}")
    process.wait()

