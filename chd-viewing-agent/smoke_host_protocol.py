# 2026-11-30 | GPT-6 / 先心agent项目助手1 | 常驻进程输出及时送达的无病例回归检查
import json
from pathlib import Path
import sys
import time

from chd_viewing_agent.assistant import ProcessJob
from chd_viewing_agent.case_host import CaseHost


WORKER = """
import sys
from chd_viewing_agent.cli import check_dependencies, emit
from chd_viewing_agent.knowledge import textbook
emit(check_dependencies())
assert sys.stdin.readline().strip() == 'knowledge'
emit(textbook())
assert sys.stdin.readline().strip() == 'close'
"""


def main():
    started = time.monotonic()
    host = CaseHost([sys.executable, "-X", "utf8", "-B", "-c", WORKER], Path(__file__).resolve().parent, 5)
    job = ProcessJob()
    try:
        dependencies = host.read(job)
        assert dependencies["model_calls"] == dependencies["clinical_cases"] == dependencies["writes"] == 0
        assert host.process.poll() is None
        host.process.stdin.write("knowledge\n")
        host.process.stdin.flush()
        knowledge = host.read(job)
        assert len(knowledge) == 18 and {"VSD", "PDA", "APVC"} <= knowledge.keys()
        assert host.process.poll() is None
        host.process.stdin.write("close\n")
        host.process.stdin.flush()
        assert host.process.wait(timeout=2) == 0
    finally:
        host.close()
    print(json.dumps({"status": "passed", "protocol_frames_received_before_worker_exit": 2,
        "elapsed_sec": round(time.monotonic()-started, 3), "clinical_cases": 0, "model_calls": 0,
        "files_written": 0, "memory_peak": "未测量", "gpu_used": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
