# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 清点、核查、判断及有界恢复
import hashlib
import json
from pathlib import Path
import sys
import time

from .backends import RemoteBackend, create_backend
from .contracts import AgentAction, require_ct_only
from .knowledge import baseline_judgments, textbook
from .diagnosis import diagnosis_summary
from .ledger import Ledger, read_checkpoint, write_checkpoint
from .toolbox import available_tools, dispatch, images_in, image_records, tool_schemas, without_images
from .ct_only import CTOnlyVolume
from .stopping import InformationGainTracker
from .prompts import CT_SYSTEM_PROMPT, SYSTEM_PROMPT


def code_fingerprint():
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    from .rules.registry import load_thresholds
    digest.update(json.dumps(load_thresholds(), sort_keys=True).encode())
    return digest.hexdigest()


def require_segmentation_budget(budget):
    if budget.max_tool_calls < 3:
        raise ValueError("自动分割至少需要3次工具预算：粗分割、精分割和全心概览")


class ViewingSession:
    def __init__(self, case, backend_config, budget, checkpoint=None, resume=False, training_memory=None, control_mode="backend", intervention=None, occlusion_boxes=None, expert_tools=False, user_prompt="", segmentation_config=None, progress_callback=None):
        self.started = time.monotonic()
        require_ct_only(case)
        if segmentation_config is not None and segmentation_config.enabled:
            require_segmentation_budget(budget)
            from .segmentation_config import preflight
            preflight(segmentation_config)
        if training_memory is not None or expert_tools:
            raise PermissionError("CT独立推理不加载旧结构标签记忆或标签专家工具")
        if control_mode == "backend" and backend_config.backend_type == "deterministic" and not (segmentation_config and segmentation_config.enabled):
            raise ValueError("确定性几何规则需要分割输入，不能用于CT独立诊断；请选择实际视觉后端")
        from .input_guard import install_input_guard

        install_input_guard(case, backend_config.codex_workspace, checkpoint)
        self.vol = CTOnlyVolume(case, budget)
        self.intervention, self.occlusion_boxes = intervention, occlusion_boxes
        self.expert_tools, self.on_event, self.latest_result = expert_tools, progress_callback, None
        memory_context = None
        self.backend_config, self.budget = backend_config, budget
        self.checkpoint = None if checkpoint is None else Path(checkpoint)
        self.identity = {"case_fingerprint": self.vol.fingerprint, "code_fingerprint": code_fingerprint(),
                         "backend": backend_config.model_dump(mode="json"), "budget": budget.model_dump(mode="json"),
                         "memory_context_hash": hashlib.sha256(json.dumps(memory_context, sort_keys=True).encode()).hexdigest(),
                         "control_mode": control_mode, "intervention": intervention, "occlusion_boxes": occlusion_boxes, "expert_tools": expert_tools, "user_prompt": user_prompt}
        self.backend = create_backend(backend_config, budget)
        self.backend.expert_tools = expert_tools
        self.ledger = Ledger()
        self.used_calls = 0
        self.prior_seconds = 0
        self.final = None
        self.status = "inventory"
        self.pending_request = False
        self.initial_result = None
        self.tracker = InformationGainTracker(budget)
        self.termination_reason = None
        self.failure = None
        self.rule_diagnosis = None
        self.segmentation = None
        self.segmentation_cleanup = None
        try:
            self._initialize(case, budget, resume, segmentation_config, user_prompt, memory_context)
        finally:
            if sys.exception() is not None:
                self.close()

    def _initialize(self, case, budget, resume, segmentation_config, user_prompt, memory_context):
        if segmentation_config is not None and segmentation_config.enabled:
            if resume:
                raise ValueError("双模型预测会话不能复用未核实的旧分割检查点")
            from .seg_workers.pipeline import SegmentationPipeline
            self.segmentation = SegmentationPipeline(self.vol, segmentation_config, self.event)
            self.vol.segmentation = self.segmentation
            coarse = self.execute(AgentAction(tool_name="segment_with_voxtell", arguments={"structures": self.segmentation.names,
                "pad_mm": segmentation_config.voxtell.pad_mm}, call_id="seg_coarse"))
            self.execute(AgentAction(tool_name="refine_with_medsam3", arguments={"structures": self.segmentation.names,
                "box_evidence_id": coarse["evidence"]["evidence_id"]}, call_id="seg_fine"))
            from .seg_workers.iterative_refiner import defects, revisions_for
            settings = segmentation_config.iterative_refinement
            if settings.enabled:
                for iteration in range(settings.max_iters):
                    if self.used_calls >= budget.max_tool_calls-1:
                        break
                    queue = defects(self.segmentation.labels, self.segmentation.a, self.segmentation.b, self.segmentation.names, settings)
                    if not queue:
                        break
                    self.execute(AgentAction(tool_name="iterate_refine_defects", arguments={"revisions": revisions_for(queue,
                        self.segmentation.labels, self.segmentation.names, settings)}, call_id=f"seg_refine_{iteration}"))
                    if not self.segmentation.iterations[-1]["accepted_layers"]:
                        break
            self.segmentation.save_segmentation()
            self.event("segmentation_4_of_4", detail="Agent主动核查与双结果输出")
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
            self.tracker = InformationGainTracker(budget, saved["stopping_state"])
            self.termination_reason = saved["termination_reason"]
            self.rule_diagnosis = saved.get("rule_diagnosis")
            for name, value in saved["backend_state"].items():
                setattr(self.backend, name, value)
            if isinstance(self.backend, RemoteBackend):
                self.backend.deadline -= self.prior_seconds
            self.vol.resources.started -= self.prior_seconds
            for entry in self.ledger.entries:
                result = entry["result"]
                if not result.get("raw_image") and not result.get("views") and not result.get("images"):
                    size = len(json.dumps(result).encode())
                    if self.vol.cache_bytes + size <= budget.cache_mb * 1024**2:
                        self.vol.cache[entry["view_key"]] = (result, size)
                        self.vol.cache_bytes += size
            return
        if self.checkpoint is not None and self.checkpoint.exists():
            raise FileExistsError("恢复文件已存在；使用resume或新的运行路径")
        overview = self.execute(AgentAction(tool_name="look_whole_heart", arguments={}, call_id="inventory"))
        self.initial_result = overview
        profile = self.vol.profile()
        state = {"dataset": case.dataset, "profile": profile, "knowledge": textbook(),
                 "input_mode": "prediction_assisted" if self.segmentation else "ct_only", "label_access": "generated_prediction_only" if self.segmentation else "forbidden",
                 "inventory_evidence_id": overview["evidence"]["evidence_id"], "training_context": memory_context,
                 "max_tool_calls": budget.max_tool_calls, "remaining_tool_calls": budget.max_tool_calls - self.used_calls,
                 "min_rounds": budget.min_rounds, "max_rounds": budget.max_rounds,
                 "hints": overview["result"]["metrics"]["hints"], "evidence_ledger": self.ledger.entries,
                 "model_calls_include_retries_and_finalization": True}
        prompt = SYSTEM_PROMPT + "\n全部掩膜来自本次冻结模型prediction；禁止读取人工GT。预测边界和接触只能用于定位，诊断须核查原始CT。" if self.segmentation else CT_SYSTEM_PROMPT
        initial_records = list(image_records(overview["result"]))
        if self.segmentation is not None:
            quality = self.segmentation.quality_views
            initial_records += [quality[0], quality[-1]] if len(quality) > 1 else quality
            state["segmentation_budget_remaining"] = {"voxtell": segmentation_config.voxtell.max_calls-1,
                "medsam3_initial": segmentation_config.medsam3.max_initial_calls-1,
                "refinement_iterations": segmentation_config.iterative_refinement.max_iters-len(self.segmentation.iterations)}
            state["segmentation_defect_queue"] = self.segmentation.defect_queue
            prompt += "\n自动前置精修采用CPU无监督提示策略；附图额外提供粗分割及最新精修的原图/轮廓/差异审查，按剩余分割预算决定是否靶向追加。"
        identifiers = {image["view_hash"]: entry["evidence_id"] for entry in self.ledger.entries for image in entry["result"].get("images", [])}
        state["initial_image_evidence"] = [{"image_number": index+1, "evidence_id": identifiers[image["view_hash"]],
            "view_hash": image["view_hash"]} for index, image in enumerate(initial_records)]
        initial_images = [image["image_base64"] for image in initial_records]
        self.backend.reset(prompt + "\n当前任务：" + user_prompt, json.dumps(state, ensure_ascii=False), initial_images, self.schemas())
        self.status = "inspection"
        self.save()

    def close(self):
        if self.segmentation is not None and self.segmentation_cleanup is None:
            self.segmentation_cleanup = self.segmentation.cleanup()
            self.event("segmentation_cleanup", **self.segmentation_cleanup)
        return self.segmentation_cleanup

    def elapsed(self):
        return self.prior_seconds + time.monotonic() - self.started

    def schemas(self):
        return tool_schemas(self.expert_tools, ct_only=self.vol.ct_only, segmentation_enabled=self.segmentation is not None)

    def overview_response(self):
        if self.initial_result is not None:
            return self.initial_result
        return self.execute(AgentAction(tool_name="look_whole_heart", arguments={}, call_id="restored_overview"))

    def event(self, stage, **values):
        print(json.dumps({"stage": stage, "completed_tool_calls": self.used_calls,
                          "elapsed_sec": round(self.elapsed(), 4), **values}, ensure_ascii=False), file=sys.stderr)
        if self.on_event is not None:
            self.on_event({"phase": stage, "rounds": self.tracker.state["rounds"], "tool_calls": self.used_calls,
                "model_calls": self.backend.request_count if isinstance(self.backend, RemoteBackend) else 0,
                "elapsed_sec": self.elapsed(), "observation": self.latest_result, **values})

    def execute(self, action):
        if self.segmentation_cleanup is not None:
            raise RuntimeError("分割会话已结束并清理；请显式新建会话")
        allowed = set(available_tools(self.expert_tools, ct_only=self.vol.ct_only, segmentation_enabled=self.segmentation is not None)) | {"finish_diagnosis"}
        if action.tool_name not in allowed:
            raise ValueError("工具不在本会话公开协议中；原子工具需要显式--expert-tools")
        self.vol.resources.check()
        if self.final is not None:
            raise RuntimeError("诊断已提交，当前会话不再接收工具调用")
        if action.tool_name == "finish_diagnosis" or self.expert_tools and action.tool_name == "submit_diagnosis":
            self.final = self.ledger.validate_submission(action.arguments, self.vol)
            if self.backend_config.backend_type == "deterministic" and (self.identity["control_mode"] == "backend" or getattr(self, "running_backend", False)):
                from .prototype_rules import synthesize_rule_diagnosis

                self.rule_diagnosis = synthesize_rule_diagnosis(self.vol.profile(), self.ledger.entries)
            self.termination_reason = self.termination_reason or "agent_submitted"
            self.status = "completed"
            self.save()
            self.event("completed")
            return {"accepted": True, "submission": self.final}
        if self.status == "finalizing":
            raise ValueError("最终阶段仅接受finish_diagnosis")
        reached = self.tracker.reason(self.used_calls)
        if reached:
            self.termination_reason, self.status = reached, "finalizing"
            self.save()
            return {"inspection_stopped": True, "termination_reason": reached, "next_tool": "finish_diagnosis"}
        if self.used_calls >= self.budget.max_tool_calls:
            raise RuntimeError("工具调用预算耗尽")
        if self.used_calls == 0 and action.tool_name not in {"look_whole_heart", "segment_with_voxtell"}:
            raise ValueError("首个工具必须完成全心清点")
        prior_status = self.status
        self.status = "tool_pending"
        self.used_calls += 1
        self.save()
        started = time.monotonic()
        self.event("tool_started", tool=action.tool_name, arguments=action.arguments)
        result, hit, key = dispatch(self.vol, action.tool_name, action.arguments, self.expert_tools)
        if action.tool_name in allowed:
            result = {**result, "evidence_id": f"EV_{len(self.ledger.entries)+1:04d}", "budget_remaining": {
                "tools": self.budget.max_tool_calls-self.used_calls, "models": self.budget.max_model_calls-(self.backend.request_count if isinstance(self.backend, RemoteBackend) else 0), "seconds": max(0, self.budget.max_seconds-self.elapsed())}}
        if self.intervention is not None:
            from .interventions import intervene

            result = intervene(result, self.intervention, self.occlusion_boxes)
        self.status = prior_status
        entry = self.ledger.append(action, result, hit, key, time.monotonic() - started)
        if action.tool_name == "segment_with_voxtell":
            self.segmentation.box_evidence_ids = {entry["evidence_id"]}
        hashes = [view["view_hash"] for view in result.get("images", result.get("views", [result])) if "view_hash" in view]
        if action.tool_name in {"segment_with_voxtell", "refine_with_medsam3", "iterate_refine_defects"}:
            entry["info_gain"] = None
        else:
            entry["info_gain"] = self.tracker.observe(json.dumps(hashes) if hashes else key, hit,
                advance_round=getattr(self.backend, "round_complete", True))
        self.save()
        self.latest_result = {"evidence": entry, "result": result}
        self.event("tool_completed", tool=action.tool_name, evidence_id=entry["evidence_id"], cache_hit=hit)
        return {"evidence": entry, "result": result, "remaining_tool_calls": self.budget.max_tool_calls - self.used_calls}

    def save(self):
        if self.checkpoint is None:
            return
        names = ("history", "tools", "system", "request_count", "request_limit", "input_tokens", "output_tokens", "usage_complete", "last_call") if isinstance(self.backend, RemoteBackend) else ("initial", "queue", "counter", "recorded_entries", "round_complete")
        state = {name: getattr(self.backend, name) for name in names if hasattr(self.backend, name)}
        write_checkpoint(self.checkpoint, {"schema_version": 1, "identity": self.identity,
            "ledger": self.ledger.entries, "used_calls": self.used_calls, "elapsed_sec": self.elapsed(),
            "final": self.final, "status": self.status, "pending_request": self.pending_request, "backend_state": state,
            "stopping_state": self.tracker.state, "termination_reason": self.termination_reason, "failure": self.failure,
            "rule_diagnosis": self.rule_diagnosis})

    def run(self):
        if self.backend_config.backend_type == "deterministic" and self.segmentation is None:
            raise ValueError("CT独立诊断需要真实视觉后端；标签几何规则不参与此流程")
        self.running_backend = True
        try:
            while self.final is None:
                self.vol.resources.check()
                external = isinstance(self.backend, RemoteBackend)
                reason = self.termination_reason or self.tracker.reason(self.used_calls, self.backend.request_count if external else 0, external)
                if external and self.elapsed() >= self.budget.max_seconds - min(self.backend_config.timeout_sec, self.budget.max_seconds / 3):
                    reason = reason or "final_time_reserved"
                if reason:
                    self.termination_reason, self.status = reason, "finalizing"
                    self.backend.prepare_finalization({"termination_reason": reason, "evidence_ledger": self.ledger.entries,
                        "remaining_tool_calls": 0, "calibration": self.vol.metadata()})
                elif external:
                    self.backend.request_limit = self.budget.max_model_calls - 1
                self.pending_request = True
                self.save()
                self.event("model_wait" if external else "planning")
                action = self.backend.next_action()
                if reason and action.tool_name != "finish_diagnosis":
                    raise ValueError("最终请求必须提交诊断，不能再调用观察工具")
                result = self.execute(action)
                if action.tool_name != "finish_diagnosis":
                    views = list(images_in(result.get("result", {})))
                    self.backend.observe_tool_result(action, json.dumps(without_images(result), ensure_ascii=False), views)
                self.pending_request = False
                self.save()
            return self.report()
        finally:
            if sys.exception() is not None:
                self.failure = {"type": type(sys.exception()).__name__, "message": str(sys.exception())}
                self.status = "failed"
                try:
                    self.save()
                finally:
                    self.close()

    def report(self):
        result = None
        try:
            result = self._report()
            return result
        finally:
            if self.final is not None or sys.exception() is not None:
                cleanup = self.close()
                if result is not None and cleanup is not None:
                    result["segmentation_cleanup"] = cleanup

    def _report(self):
        evidence_report = None if self.final is None else diagnosis_summary(self.final["judgments"], self.termination_reason, self.vol.metadata()["data_calibration_summary"], self.ledger.entries)
        selected = self.rule_diagnosis if self.rule_diagnosis is not None else self.final.get("prototype_submission") if self.final else None
        report = {"schema_version": 1, "research_ids": ["Q-3-agent-01", "Q-3-agent-02"],
                "dataset": self.vol.case.dataset, "split": self.vol.case.split,
                "case_fingerprint": self.vol.fingerprint, "mask_source": "prediction" if self.segmentation else None,
                "input_mode": "prediction_assisted" if self.segmentation else "ct_only",
                "backend": self.backend_config.backend_type, "model": self.backend_config.model,
                "budget": self.budget.model_dump(), "tool_calls_used": self.used_calls,
                "elapsed_sec": self.elapsed(), "status": self.status, "submission": self.final,
                "evidence_ledger": self.ledger.entries, "inventory": self.vol.profile(),
                "memory_peak_rss_sampled_bytes": self.vol.resources.peak_rss,
                "gpu_peak_bytes": None, "code_fingerprint": self.identity["code_fingerprint"],
                "intervention": self.intervention, "termination_reason": self.termination_reason,
                "stopping": self.tracker.state, "failure": self.failure,
                "minimum_rounds_completed": self.tracker.state["rounds"] >= self.budget.min_rounds,
                "final_report": {**selected, "termination_reason": self.termination_reason} if selected is not None else evidence_report,
                "evidence_based_report": evidence_report,
                "usage": self.backend.usage() if isinstance(self.backend, RemoteBackend) else {"model_requests": 0}}
        if self.segmentation is not None and self.final is not None:
            report["deliverables"] = self.segmentation.save_diagnosis(report)
        return report

    def last_views(self):
        from .toolbox import image_records
        views = {}
        for result, _ in self.vol.cache.values():
            for image in image_records(result):
                views[image["view_hash"]] = image
        if self.segmentation is not None:
            views.update({image["view_hash"]: image for image in self.segmentation.quality_views})
        selected, used = [], 0
        for image in reversed(list(views.values())):
            size = len(image["image_base64"])
            if used + size <= 8 * 1024**2:
                selected.append(image); used += size
        return list(reversed(selected))
