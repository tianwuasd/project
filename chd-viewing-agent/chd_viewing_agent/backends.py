# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 厂商协议、真实图片与有界网络请求
from abc import ABC, abstractmethod
import json
import os
import subprocess
import time
from urllib import request, parse

from .contracts import AgentAction, BackendConfig, Budget
from .knowledge import SCREENING_PAIRS, baseline_judgments


class AgentBackend(ABC):
    @abstractmethod
    def reset(self, system_prompt, initial_state_json, initial_images_b64, tool_schemas):
        raise NotImplementedError

    @abstractmethod
    def next_action(self) -> AgentAction:
        raise NotImplementedError

    @abstractmethod
    def observe_tool_result(self, action, result_json, image_b64=None):
        raise NotImplementedError


class DeterministicBackend(AgentBackend):
    def reset(self, system_prompt, initial_state_json, initial_images_b64, tool_schemas):
        self.initial = json.loads(initial_state_json)
        available = set(self.initial["profile"]["structures"])
        self.queue = [pair for pair in SCREENING_PAIRS if set(pair) <= available]
        context = self.initial.get("training_context") or {}
        preferred = {"VSD": [("LV", "RV")], "ASD": [("LA", "RA")], "PDA": [("AO", "PA")],
                     "APVC": [("PV", "LA"), ("PV", "RA"), ("PV", "SVC"), ("PV", "IVC")],
                     "DORV": [("RV", "AO"), ("RV", "PA")], "TGA": [("RV", "AO"), ("LV", "PA")]}
        priority = [pair for reminder in context.get("reminders", []) for pair in preferred.get(reminder["code"], [])]
        self.queue = list(dict.fromkeys([pair for pair in priority if pair in self.queue] + self.queue))
        self.counter = 0
        self.contacts = []
        self.zoom_queue = None
        self.round_complete = True
        self.stopped = False

    def next_action(self):
        self.counter += 1
        if self.queue:
            a, b = self.queue.pop(0)
            self.round_complete = not self.queue
            return AgentAction(tool_name="inspect_interface_contact", arguments={"struct_a": a, "struct_b": b}, call_id=f"baseline_{self.counter}")
        self.round_complete = True
        if self.zoom_queue is None:
            self.zoom_queue = sorted([row for row in self.contacts if row["contact_faces"] and row["center_vox"] is not None and row["pair"] != ["PV", "LA"]],
                                     key=lambda row: row["contact_area_mm2"] or 0, reverse=True)
        if self.zoom_queue:
            row = self.zoom_queue.pop(0)
            return AgentAction(tool_name="render_local_zoom_strip", arguments={"center_vox": row["center_vox"], "struct_a": row["pair"][0], "struct_b": row["pair"][1]}, call_id=f"baseline_{self.counter}")
        if not self.stopped:
            self.stopped = True
            return AgentAction(tool_name="stop_inspection", arguments={"reason": "no_more_useful_info"}, call_id="baseline_stop")
        return AgentAction(tool_name="submit_diagnosis", arguments={"judgments": baseline_judgments(self.initial["dataset"], set(self.initial["present_structures"]))}, call_id="baseline_submit")

    def observe_tool_result(self, action, result_json, image_b64=None):
        if action.tool_name == "inspect_interface_contact":
            self.contacts.append(json.loads(result_json)["result"])

    def prepare_finalization(self, summary):
        self.queue = []
        self.zoom_queue = []
        self.stopped = True


class StatusResponse(request.HTTPErrorProcessor):
    def http_response(self, req, response):
        return response

    https_response = http_response


class RejectRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError("后端重定向被拒绝，防止凭据或临床数据转发至其他地址")


class RemoteBackend(AgentBackend):
    def __init__(self, config: BackendConfig, budget: Budget):
        self.config, self.budget = config, budget
        self.request_count = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.usage_complete = True
        self.deadline = time.monotonic() + budget.max_seconds
        self.history = []
        self.key = os.environ.get(config.api_key_env, "")
        self.tools = []
        self.system = ""
        self.last_call = 0
        self.request_limit = budget.max_model_calls

    def reset(self, system_prompt, initial_state_json, initial_images_b64, tool_schemas):
        self.system, self.tools = system_prompt, tool_schemas
        self.history = [{"kind": "initial", "text": initial_state_json, "images": initial_images_b64}]

    def observe_tool_result(self, action, result_json, image_b64=None):
        self.history.append({"kind": "result", "action": action.model_dump(), "text": result_json,
                             "images": [] if image_b64 is None else image_b64 if isinstance(image_b64, list) else [image_b64]})

    def prepare_finalization(self, summary):
        self.tools = [tool for tool in self.tools if tool["function"]["name"] == "submit_diagnosis"]
        self.history.append({"kind": "initial", "images": [], "text": json.dumps({"phase": "finalize", "instruction": "仅调用submit_diagnosis，提交overall_status和diagnoses：18类词表异常组合或唯一NO_ABNORMALITY；每项附真实evidence_ids、rationale、certainty_level及未经校准的certainty_score。缺少所需结构类别时列入unevaluable_diseases，说明实际检查范围和限制。", **summary}, ensure_ascii=False)})
        self.request_limit = self.budget.max_model_calls

    def _messages(self):
        vendor = self.config.backend_type
        messages = []
        if vendor == "openai_compat":
            messages.append({"role": "system", "content": self.system})
        for row in self.history:
            if row["kind"] == "assistant":
                messages.append(row["message"])
                continue
            images = row.get("images", [])
            if vendor == "openai_compat":
                if row["kind"] == "result":
                    messages.append({"role": "tool", "tool_call_id": row["action"]["call_id"], "content": row["text"]})
                    if not images:
                        continue
                content = [{"type": "text", "text": row["text"] if row["kind"] == "initial" else "工具原图"}]
                content += [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}} for b64 in images]
                messages.append({"role": "user", "content": content})
            elif vendor == "anthropic":
                blocks = [{"type": "text", "text": row["text"]}]
                blocks += [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}} for b64 in images]
                if row["kind"] == "result":
                    blocks = [{"type": "tool_result", "tool_use_id": row["action"]["call_id"], "content": blocks}]
                messages.append({"role": "user", "content": blocks})
            elif vendor == "gemini":
                parts = [{"text": row["text"]}] if row["kind"] == "initial" else [{"functionResponse": {"name": row["action"]["tool_name"], "id": row["action"]["call_id"], "response": json.loads(row["text"])}}]
                parts += [{"inlineData": {"mimeType": "image/png", "data": b64}} for b64 in images]
                messages.append({"role": "user", "parts": parts})
        return messages

    def request_spec(self):
        base, model = self.config.base_url.rstrip("/"), self.config.model
        if not model:
            raise ValueError("模型后端需要明确model")
        vendor = self.config.backend_type
        messages = self._messages()
        if vendor == "openai_compat":
            return base + "/chat/completions", {"Content-Type": "application/json", "Authorization": "Bearer " + (self.key or "local")}, {
                "model": model, "messages": messages, "tools": self.tools, "tool_choice": "required",
                "parallel_tool_calls": False, "max_tokens": self.budget.max_output_tokens}
        if vendor == "anthropic":
            if not self.key:
                raise ValueError("指定的API密钥环境变量为空")
            tools = [{"name": t["function"]["name"], "description": t["function"]["description"], "input_schema": t["function"]["parameters"]} for t in self.tools]
            return base + "/v1/messages", {"Content-Type": "application/json", "x-api-key": self.key, "anthropic-version": "2023-06-01"}, {
                "model": model, "system": self.system, "messages": messages, "tools": tools,
                "tool_choice": {"type": "any", "disable_parallel_tool_use": True}, "max_tokens": self.budget.max_output_tokens}
        tools = [{"name": t["function"]["name"], "description": t["function"]["description"], "parametersJsonSchema": t["function"]["parameters"]} for t in self.tools]
        if not self.key:
            raise ValueError("指定的API密钥环境变量为空")
        return base + "/models/" + parse.quote(model, safe="") + ":generateContent", {"Content-Type": "application/json", "x-goog-api-key": self.key}, {
            "systemInstruction": {"parts": [{"text": self.system}]}, "contents": messages,
            "tools": [{"functionDeclarations": tools}], "toolConfig": {"functionCallingConfig": {"mode": "ANY"}},
            "generationConfig": {"maxOutputTokens": self.budget.max_output_tokens}}

    def accept_response(self, response):
        vendor = self.config.backend_type
        self.last_call += 1
        if vendor == "openai_compat":
            message = response["choices"][0]["message"]
            calls = message.get("tool_calls", [])
            actions = [AgentAction(tool_name=c["function"]["name"], arguments=json.loads(c["function"]["arguments"]), call_id=c["id"]) for c in calls]
            usage = response.get("usage", {})
            incoming, outgoing = usage.get("prompt_tokens"), usage.get("completion_tokens")
        elif vendor == "anthropic":
            message = {"role": "assistant", "content": response["content"]}
            actions = [AgentAction(tool_name=c["name"], arguments=c["input"], call_id=c["id"]) for c in response["content"] if c["type"] == "tool_use"]
            usage = response.get("usage", {})
            incoming, outgoing = usage.get("input_tokens"), usage.get("output_tokens")
        else:
            message = response["candidates"][0]["content"]
            calls = [p["functionCall"] for p in message["parts"] if "functionCall" in p]
            actions = [AgentAction(tool_name=c["name"], arguments=c.get("args", {}), call_id=c.get("id", f"gemini_{self.last_call}_{i}")) for i, c in enumerate(calls)]
            usage = response.get("usageMetadata", {})
            incoming, outgoing = usage.get("promptTokenCount"), usage.get("candidatesTokenCount")
        if len(actions) != 1:
            raise ValueError("后端必须每次返回一个工具调用；当前响应的调用数无效")
        self.history.append({"kind": "assistant", "message": message})
        self.usage_complete &= incoming is not None and outgoing is not None
        self.input_tokens += incoming or 0
        self.output_tokens += outgoing or 0
        return actions[0]

    def next_action(self):
        url, headers, payload = self.request_spec()
        parsed = parse.urlsplit(url)
        loopback = parsed.hostname in {"127.0.0.1", "localhost", "::1"}
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("后端URL不能包含凭据、query或fragment")
        if not loopback and (not self.config.allow_external_data or parsed.scheme != "https"):
            raise PermissionError("外部后端需要明确数据传输授权和HTTPS")
        if parsed.scheme not in {"http", "https"}:
            raise ValueError("仅支持HTTP/HTTPS后端")
        if self.config.gpu_min_free_mb:
            if not loopback:
                raise ValueError("本机显存等待仅适用于loopback后端")
            from .resource_wait import wait_for_gpu

            wait_for_gpu(self.config, self.deadline)
        proxy = {} if loopback or not self.config.proxy_url else {"http": self.config.proxy_url, "https": self.config.proxy_url}
        opener = request.build_opener(request.ProxyHandler(proxy), RejectRedirect(), StatusResponse())
        for attempt in range(self.config.max_retries + 1):
            remaining = self.deadline - time.monotonic()
            if self.request_count >= self.request_limit or remaining <= 0:
                raise TimeoutError("模型请求或时间预算耗尽")
            self.request_count += 1
            req = request.Request(url, data=json.dumps(payload, allow_nan=False).encode(), headers=headers, method="POST")
            with opener.open(req, timeout=min(self.config.timeout_sec, remaining)) as response:
                if response.status in {429, 503} and attempt < self.config.max_retries and self.request_count < self.request_limit:
                    delay = float(response.headers.get("Retry-After", 1))
                    if delay < 0 or delay > min(30, self.deadline - time.monotonic()):
                        raise TimeoutError("限流等待超出剩余预算")
                    time.sleep(delay)
                    continue
                if response.status != 200:
                    raise RuntimeError(f"模型HTTP状态{response.status}；响应正文和密钥未写入日志")
                raw = response.read(16 * 1024**2 + 1)
                if len(raw) > 16 * 1024**2:
                    raise ValueError("后端响应超过16MiB")
                return self.accept_response(json.loads(raw))
        raise RuntimeError("后端请求未完成")

    def usage(self):
        cost = None
        if self.usage_complete and self.config.input_usd_per_million is not None and self.config.output_usd_per_million is not None:
            cost = (self.input_tokens * self.config.input_usd_per_million + self.output_tokens * self.config.output_usd_per_million) / 1e6
        return {"model_requests": self.request_count, "input_tokens_reported": self.input_tokens,
                "output_tokens_reported": self.output_tokens, "usage_complete": self.usage_complete,
                "estimated_usd": cost, "billing_verified": False}


class CLIAgentBackend(RemoteBackend):
    def next_action(self):
        if not self.config.cli_command or not self.config.allow_external_data:
            raise PermissionError("CLI桥接需要明确命令和宿主数据传输授权")
        remaining = self.deadline - time.monotonic()
        if self.request_count >= self.request_limit or remaining <= 0:
            raise TimeoutError("宿主调用预算耗尽")
        self.request_count += 1
        self.usage_complete = False
        envelope = {"protocol": "chd-agent-json-v1", "system_prompt": self.system, "tools": self.tools,
                    "history": self.history, "output_format": AgentAction.model_json_schema()}
        result = subprocess.run(list(self.config.cli_command), input=json.dumps(envelope, ensure_ascii=False),
                                encoding="utf-8", capture_output=True, check=True, shell=False,
                                timeout=min(self.config.timeout_sec, remaining))
        action = AgentAction.model_validate_json(result.stdout)
        self.history.append({"kind": "assistant", "message": action.model_dump()})
        return action


def create_backend(config, budget):
    if config.backend_type == "deterministic":
        return DeterministicBackend()
    if config.backend_type == "cli_agent":
        return CLIAgentBackend(config, budget)
    return RemoteBackend(config, budget)
