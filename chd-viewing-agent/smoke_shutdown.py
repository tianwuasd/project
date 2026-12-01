# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 实际子进程自然退出、关闭和原始错误保留检查
import json
from pathlib import Path
import sys
import time
import unittest

from chd_viewing_agent.assistant import ProcessJob
from chd_viewing_agent.case_host import CaseHost


def main():
    started = time.monotonic()
    root = Path(__file__).resolve().parent
    host = CaseHost([sys.executable, "-B", "-c", "print('{}',flush=True)"], root, 5)
    assert host.read(ProcessJob()) == {}
    host.process.wait(timeout=5)
    host.close()
    host.close()
    waiting = CaseHost([sys.executable, "-B", "-c", "import sys;sys.stdin.readline()"], root, 5)
    waiting.close()
    assert waiting.process.poll() is not None
    failing = CaseHost([sys.executable, "-B", "-c", "raise ValueError('nonclinical shutdown check')"], root, 5)
    try:
        with unittest.TestCase().assertRaisesRegex(RuntimeError, "nonclinical shutdown check"):
            failing.read(ProcessJob())
    finally:
        failing.close()
    with unittest.TestCase().assertRaisesRegex(TimeoutError, "本次任务超过时间预算"):
        ProcessJob().run([sys.executable, "-B", "-c", "import time;time.sleep(30)"], "", root, .2)
    print(json.dumps({"status": "passed", "actual_processes": 4, "elapsed_sec": round(time.monotonic()-started, 3),
        "clinical_cases": 0, "model_calls": 0, "temporary_files": 0}))


if __name__ == "__main__":
    main()
