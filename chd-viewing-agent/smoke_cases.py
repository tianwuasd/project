# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 显式许可范围内的1至2例真实短测
import argparse
import gc
import json
from pathlib import Path
import threading
import time

import psutil

from chd_viewing_agent.contracts import AgentAction, read_config
from chd_viewing_agent.datasets import load_cases
from chd_viewing_agent.runtime import ViewingSession


class PeakSampler:
    def __init__(self):
        self.peak = 0
        self.stop = threading.Event()
        self.process = psutil.Process()
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        while not self.stop.wait(0.02):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *error):
        self.stop.set()
        self.thread.join()


def action(name, arguments, suffix):
    return AgentAction(tool_name=name, arguments=arguments, call_id="smoke_" + suffix)


def main():
    parser = argparse.ArgumentParser(description="Requires a separately approved real-case test scope")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = read_config(args.config)
    cases = load_cases(config.cases, config.groups)
    if not 1 <= len(cases) <= 2 or config.backend.backend_type != "deterministic":
        raise ValueError("短测只允许1至2例与确定性后端")
    if config.budget.max_tool_calls > 16 or config.budget.max_seconds > 300 or config.budget.ram_gb > 6:
        raise ValueError("短测上限为16次工具请求/300秒/6GiB采样保护")
    output = args.output_dir.resolve(strict=True)
    started = time.monotonic()
    summary = []
    with PeakSampler() as sampling:
        for index, case in enumerate(cases, 1):
            t0 = time.monotonic()
            checkpoint = output / f"sample_{index}.checkpoint.json"
            session = ViewingSession(case, config.backend, config.budget, checkpoint)
            loaded_sec = time.monotonic() - t0
            first = session.execute(action("inspect_interface_contact", {"struct_a": "AO", "struct_b": "PA"}, "contact"))
            repeated = session.execute(action("inspect_interface_contact", {"struct_a": "AO", "struct_b": "PA"}, "repeat"))
            assert repeated["evidence"]["cache_hit"] and repeated["result"] == first["result"]
            if first["result"]["center_vox"] is not None:
                session.execute(action("render_local_zoom_strip", {"struct_a": "AO", "struct_b": "PA", "center_vox": first["result"]["center_vox"]}, "zoom"))
            else:
                session.execute(action("components", {"structure": "AO"}, "components"))
            session.save()
            before = session.used_calls
            ledger_ids = [entry["evidence_id"] for entry in session.ledger.entries]
            del first, repeated, session
            gc.collect()
            restore_start = time.monotonic()
            restored = ViewingSession(case, config.backend, config.budget, checkpoint, resume=True)
            assert restored.used_calls == before
            assert [entry["evidence_id"] for entry in restored.ledger.entries] == ledger_ids
            restore_sec = time.monotonic() - restore_start
            report = restored.run()
            assert report["status"] == "completed"
            assert report["tool_calls_used"] <= 16
            assert report["usage"]["model_requests"] == 0
            assert all(j["state"] in {"unknown", "unevaluable"} for j in report["submission"]["judgments"])
            assert any(entry["cache_hit"] for entry in report["evidence_ledger"][before:])
            sampling.peak = max(sampling.peak, sampling.process.memory_info().rss)
            if sampling.peak > 6 * 1024**3:
                raise MemoryError("短测采样RSS超过6GiB保护范围")
            report["smoke_validation"] = {"initial_load_inventory_sec": loaded_sec, "restore_load_sec": restore_sec,
                "wall_sec": time.monotonic() - t0, "cache_hit_verified": True, "restore_count_verified": True,
                "sampled_peak_rss_bytes": sampling.peak, "sample_interval_seconds": 0.02,
                "gpu": "not_used", "training_updates": 0, "truth_read": False}
            path = output / f"sample_{index}.report.json"
            path.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            summary.append({"sample": index, "dataset": case.dataset, "tool_calls": report["tool_calls_used"],
                            "validation": report["smoke_validation"]})
            del restored, report
            gc.collect()
            files = list(output.iterdir())
            if sum(p.stat().st_size for p in files if p.is_file()) > 50 * 1024**2:
                raise RuntimeError("短测目录超过50MiB上限")
    print(json.dumps({"samples": summary, "total_wall_sec": time.monotonic() - started,
                      "clinical_performance_evaluated": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
