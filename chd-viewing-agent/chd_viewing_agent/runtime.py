# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 清点、核查、判断及有界恢复
import hashlib
import json
from pathlib import Path
import sys
import time

from .backends import RemoteBackend, create_backend
from .contracts import AgentAction
from .knowledge import baseline_judgments, textbook
from .ledger import Ledger, read_checkpoint, write_checkpoint
from .toolbox import dispatch, images_in, tool_schemas, without_images
from .volume import CaseVolume

SYSTEM_PROMPT = (
    "你是先心CT研究阅片助手。先完成结构和覆盖范围清点，逐项按18类核查条件检查原图。"
    "掩膜接触、相近HU、连通分量数、体积比均只作为候选。PDA需峡部至肺动脉分叉的独立管腔及两个开口。"
    "缺少可识别结构、完整覆盖、可信毫米尺度或原始HU时使用unknown或unevaluable。"
    "supported/refuted必须引用已收到的原图EV编号、描述真实可识别解剖并声明核查范围。"
    "refuted仅限完整可评价范围的反证，未检查不能成为阴性。最终调用submit_diagnosis，逐项提交18类四态。"
    "不推测身份、病名文件名或未提供的真值。病例记忆仅来自冻结训练集。"
)


def code_fingerprint():
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(root.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


class ViewingSession:
    def __init__(self, case, backend_config, budget, checkpoint=None, resume=False, training_memory=None, control_mode="backend", intervention=None, occlusion_boxes=None):
        self.started = time.monotonic()
        self.vol = CaseVolume(case, budget)
        self.intervention, self.occlusion_boxes = intervention, occlusion_boxes
        memory_context = None if training_memory is None else training_memory.context(case, self.vol.profile())
        self.backend_config, self.budget = backend_config, budget
        self.checkpoint = None if checkpoint is None else Path(checkpoint)
        self.identity = {"case_fingerprint": self.vol.fingerprint, "code_fingerprint": code_fingerprint(),
                         "backend": backend_config.model_dump(mode="json"), "budget": budget.model_dump(mode="json"),
                         "memory_context_hash": hashlib.sha256(json.dumps(memory_context, sort_keys=True).encode()).hexdigest(),
                         "control_mode": control_mode, "intervention": intervention, "occlusion_boxes": occlusion_boxes}
        self.backend = create_backend(backend_config, budget)
        self.ledger = Ledger()
        self.used_calls = 0
        self.prior_seconds = 0
        self.final = None
        self.status = "inventory"
        self.pending_request = False
        self.initial_result = None
        if resume:
            if self.checkpoint is None:
                raise ValueError("恢复运行需要指定checkpoint")
            saved = read_checkpoint(self.checkpoint)
            if saved["identity"] != self.identity:
                raise ValueError("恢复文件的病例、代码、后端、预算或记忆版本不一致")
            if saved["pending_request"]:
                raise RuntimeError("上次模型请求结果未确认，自动恢复已停止；请人工核实调用记录以避免重复计费")
            if saved["status"] == "tool_pending":
                raise RuntimeError("上次工具结果未确认，请核实失败动作后使用新会话")
            self.ledger.entries = saved["ledger"]
            self.used_calls, self.final, self.status = saved["used_calls"], saved["final"], saved["status"]
            self.prior_seconds = saved["elapsed_sec"]
            for name, value in saved["backend_state"].items():
                setattr(self.backend, name, value)
            if isinstance(self.backend, RemoteBackend):
                self.backend.deadline -= self.prior_seconds
            self.vol.resources.started -= self.prior_seconds
            for entry in self.ledger.entries:
                result = entry["result"]
                if not result.get("raw_image") and not result.get("views"):
                    size = len(json.dumps(result).encode())
                    if self.vol.cache_bytes + size <= budget.cache_mb * 1024**2:
                        self.vol.cache[entry["view_key"]] = (result, size)
                        self.vol.cache_bytes += size
            return
        if self.checkpoint is not None and self.checkpoint.exists():
            raise FileExistsError("恢复文件已存在；使用resume或新的运行路径")
        overview = self.execute(AgentAction(tool_name="get_volume_overview", arguments={}, call_id="inventory"))
        self.initial_result = overview
        profile = self.vol.profile()
        state = {"dataset": case.dataset, "profile": profile, "knowledge": textbook(),
                 "present_structures": [k for k, v in profile["structures"].items() if v["present"]],
                 "inventory_evidence_id": overview["evidence"]["evidence_id"], "training_context": memory_context,
                 "max_tool_calls": budget.max_tool_calls, "remaining_tool_calls": budget.max_tool_calls - self.used_calls}
        self.backend.reset(SYSTEM_PROMPT, json.dumps(state, ensure_ascii=False), list(images_in(overview["result"])), tool_schemas())
        self.status = "inspection"
        self.save()

    def elapsed(self):
        return self.prior_seconds + time.monotonic() - self.started

    def overview_response(self):
        if self.initial_result is not None:
            return self.initial_result
        return self.execute(AgentAction(tool_name="get_volume_overview", arguments={}, call_id="restored_overview"))

    def event(self, stage, **values):
        print(json.dumps({"stage": stage, "completed_tool_calls": self.used_calls,
                          "elapsed_sec": round(self.elapsed(), 4), **values}, ensure_ascii=False), file=sys.stderr)

    def execute(self, action):
        self.vol.resources.check()
        if self.final is not None:
            raise RuntimeError("诊断已提交，当前会话不再接收工具调用")
        if action.tool_name == "submit_diagnosis":
            self.final = self.ledger.validate_submission(action.arguments, self.vol)
            self.status = "completed"
            self.save()
            self.event("completed")
            return {"accepted": True, "submission": self.final}
        if self.used_calls >= self.budget.max_tool_calls:
            raise RuntimeError("工具调用预算耗尽")
        if self.used_calls == 0 and action.tool_name != "get_volume_overview":
            raise ValueError("首个工具必须完成全心清点")
        prior_status = self.status
        self.status = "tool_pending"
        self.used_calls += 1
        self.save()
        started = time.monotonic()
        result, hit, key = dispatch(self.vol, action.tool_name, action.arguments)
        if self.intervention is not None:
            from .interventions import intervene

            result = intervene(result, self.intervention, self.occlusion_boxes)
        self.status = prior_status
        entry = self.ledger.append(action, result, hit, key, time.monotonic() - started)
        self.event("tool_completed", tool=action.tool_name, evidence_id=entry["evidence_id"], cache_hit=hit)
        return {"evidence": entry, "result": result, "remaining_tool_calls": self.budget.max_tool_calls - self.used_calls}

    def save(self):
        if self.checkpoint is None:
            return
        names = ("history", "tools", "system", "request_count", "input_tokens", "output_tokens", "usage_complete", "last_call") if isinstance(self.backend, RemoteBackend) else ("initial", "queue", "counter")
        state = {name: getattr(self.backend, name) for name in names if hasattr(self.backend, name)}
        write_checkpoint(self.checkpoint, {"schema_version": 1, "identity": self.identity,
            "ledger": self.ledger.entries, "used_calls": self.used_calls, "elapsed_sec": self.elapsed(),
            "final": self.final, "status": self.status, "pending_request": self.pending_request, "backend_state": state})

    def run(self):
        while self.final is None:
            self.vol.resources.check()
            if self.used_calls >= self.budget.max_tool_calls:
                self.status = "budget_exhausted"
                self.final = {"judgments": baseline_judgments(self.vol.case.dataset, {n for n, s in self.vol.profile()["structures"].items() if s["present"]})}
                self.save()
                self.event("budget_exhausted")
                break
            self.pending_request = True
            self.save()
            action = self.backend.next_action()
            result = self.execute(action)
            if action.tool_name != "submit_diagnosis":
                views = list(images_in(result["result"]))
                self.backend.observe_tool_result(action, json.dumps(without_images(result), ensure_ascii=False), views[0] if views else None)
            self.pending_request = False
            self.save()
        return self.report()

    def report(self):
        return {"schema_version": 1, "research_ids": ["Q-3-agent-01", "Q-3-agent-02"],
                "dataset": self.vol.case.dataset, "split": self.vol.case.split,
                "case_fingerprint": self.vol.fingerprint, "mask_source": self.vol.case.mask_source,
                "backend": self.backend_config.backend_type, "model": self.backend_config.model,
                "budget": self.budget.model_dump(), "tool_calls_used": self.used_calls,
                "elapsed_sec": self.elapsed(), "status": self.status, "submission": self.final,
                "evidence_ledger": self.ledger.entries, "inventory": self.vol.profile(),
                "memory_peak_rss_sampled_bytes": self.vol.resources.peak_rss,
                "gpu_peak_bytes": None, "code_fingerprint": self.identity["code_fingerprint"],
                "intervention": self.intervention,
                "usage": self.backend.usage() if isinstance(self.backend, RemoteBackend) else {"model_requests": 0}}
