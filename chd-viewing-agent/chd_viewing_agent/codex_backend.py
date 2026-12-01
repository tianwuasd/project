# 2026-11-30 | GPT-6 / 先心agent项目助手1 | Codex登录复用的宿主JSON动作后端
import base64
import hashlib
import json
from pathlib import Path
import tempfile
import time
import psutil

from .assistant import ProcessJob, codex_answer
from .backends import RemoteBackend
from .contracts import AgentAction
from .workbench import WorkbenchProfile
from .workspace_cleanup import observation_image_limit


class CodexAgentBackend(RemoteBackend):
    def reset(self, system_prompt, initial_state_json, initial_images_b64, tool_schemas):
        super().reset(system_prompt, initial_state_json, initial_images_b64, tool_schemas)
        self.expert_tools = any(row["function"]["name"] == "get_volume_overview" for row in tool_schemas)

    def next_action(self):
        if not self.config.allow_external_data or self.config.codex_workspace is None:
            raise PermissionError("Codex病例后端需要本批影像传输及临时文件许可，并显式提供私有codex_workspace")
        root = self.config.codex_workspace.resolve(strict=True)
        public = Path(__file__).resolve().parent.parent
        if root.is_relative_to(public) or not root.is_dir():
            raise ValueError("Codex临时工作目录必须位于公开源码目录之外")
        remaining = self.deadline - time.monotonic()
        if self.request_count >= self.request_limit or remaining <= 0:
            raise TimeoutError("Codex调用预算耗尽")
        directory = (root / f"call-{self.request_count+1:04d}").resolve()
        if directory.parent != root:
            raise ValueError("临时目录超出已指定范围")
        directory.mkdir(exist_ok=False)
        owned, images, digests, history = [], [], {}, []
        try:
            for row in self.history:
                references = []
                for encoded in row.get("images", []):
                    raw = base64.b64decode(encoded, validate=True)
                    digest = hashlib.sha256(raw).hexdigest()
                    if digest not in digests:
                        if len(images) >= observation_image_limit(self.budget.max_tool_calls, self.expert_tools) or sum(path.stat().st_size for path in images) + len(raw) > 150 * 1024**2:
                            raise ValueError("本次Codex临时PNG超过当前工具协议的图像上限或150MiB")
                        path = directory / f"view{len(images)+1:03d}.png"
                        owned.append(path); path.write_bytes(raw); images.append(path)
                        digests[digest] = len(images)
                    references.append(digests[digest])
                history.append({**{key: value for key, value in row.items() if key != "images"}, "attached_image_numbers": references})
            schema = directory / "action.schema.json"
            owned.append(schema)
            schema.write_text(json.dumps({"type": "object", "additionalProperties": False,
                "properties": {"tool_name": {"type": "string", "enum": [tool["function"]["name"] for tool in self.tools]},
                    "arguments_json": {"type": "string"}, "call_id": {"type": "string"}},
                "required": ["tool_name", "arguments_json", "call_id"]}), encoding="utf-8")
            profile = WorkbenchProfile(workspace=directory, codex_executable=self.config.codex_executable, codex_model=self.config.model,
                budget=self.budget.model_copy(update={"max_seconds": min(remaining, self.config.timeout_sec)}),
                system_prompt=self.system + "\n通过宿主JSON选择一个实际工具；arguments_json是该工具参数的JSON字符串。附图编号对应history的attached_image_numbers。全部工具由宿主本机执行，禁止自行执行命令或读取文件。")
            self.request_count += 1
            job = ProcessJob()
            def monitor():
                memory = psutil.virtual_memory()
                rows = {p.info["pid"]: p.info for p in psutil.process_iter(["pid", "ppid", "memory_info"], ad_value=None)}
                owned_pids = {job.process.pid} if job.process is not None else set()
                while True:
                    expanded = owned_pids | {pid for pid, row in rows.items() if row["ppid"] in owned_pids}
                    if expanded == owned_pids:
                        break
                    owned_pids = expanded
                rss = psutil.Process().memory_info().rss + sum(rows[pid]["memory_info"].rss for pid in owned_pids if pid in rows and rows[pid]["memory_info"] is not None)
                self.sampled_task_rss = max(getattr(self, "sampled_task_rss", 0), rss)
                if memory.available < memory.total * (1-self.budget.available_fraction) or rss > self.budget.ram_gb * 1024**3:
                    return f"Codex及本机工具可观测RSS超出预算，或整机剩余低于{1-self.budget.available_fraction:.0%}"
                return None
            job.monitor = monitor
            response = codex_answer(profile, [{"role": "user", "content": json.dumps({"tools": self.tools, "history": history}, ensure_ascii=False)}], job, images, schema)
            raw_action = json.loads(response["text"])
            action = AgentAction(tool_name=raw_action["tool_name"], arguments=json.loads(raw_action["arguments_json"]), call_id=raw_action["call_id"])
            self.history.append({"kind": "assistant", "message": action.model_dump()})
            self.usage_complete = False
            self.reported_model = response["model"]
            self.input_tokens += response["usage"].get("input_tokens", 0)
            self.output_tokens += response["usage"].get("output_tokens", 0)
            return action
        finally:
            for path in owned:
                if path.is_symlink() or path.resolve().parent != directory:
                    raise ValueError("本次Codex临时文件归属发生变化")
                path.unlink(missing_ok=True)
            if not any(directory.iterdir()):
                directory.rmdir()

    def usage(self):
        return {**super().usage(), "model_reported": getattr(self, "reported_model", "模型未提供"),
            "sampled_task_observable_rss_bytes": getattr(self, "sampled_task_rss", None), "protocol": "codex_host_json_actions"}
