# 2026-11-29 | GPT-6 / 先心agent项目助手1 | 登录复用、文字问答与结果生成
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import threading
import time

from .backends import RemoteBackend


class ProcessJob:
    def __init__(self, monitor=None):
        self.cancelled = threading.Event()
        self.monitor = monitor
        self.process = None

    def cancel(self):
        self.cancelled.set()

    def run(self, command, text, cwd, timeout, include_stderr=False):
        if self.cancelled.is_set():
            raise InterruptedError("任务已取消")
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   cwd=cwd, encoding="utf-8", errors="strict", shell=False,
                                   env=dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1"),
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                                   start_new_session=os.name != "nt")
        self.process = process
        deadline = time.monotonic() + timeout
        resource_failure = None
        with ThreadPoolExecutor(max_workers=1) as reader:
            pending = reader.submit(process.communicate, text)
            while process.poll() is None and time.monotonic() < deadline and not self.cancelled.wait(0.1):
                if self.monitor is not None:
                    resource_failure = self.monitor()
                    if resource_failure:
                        break
            stopped = process.poll() is None
            if stopped:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, check=True,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
                else:
                    os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = pending.result()
        if stopped:
            if resource_failure:
                raise MemoryError(resource_failure)
            if self.cancelled.is_set():
                raise InterruptedError("已取消本次任务")
            raise TimeoutError("本次任务超过时间预算，进程已终止")
        if process.returncode:
            raise RuntimeError(f"程序退出码{process.returncode}：{stderr[-2000:]}")
        if len(stdout.encode("utf-8")) > 16 * 1024**2:
            raise ValueError("程序输出超过16MiB")
        return stdout + (stderr if include_stderr else "")


def codex_command(profile):
    executable = shutil.which(profile.codex_executable)
    if executable is None:
        raise FileNotFoundError("未找到Codex CLI，请在配置中指定已安装程序")
    return executable


def codex_login_status(profile, job):
    status = job.run([codex_command(profile), "login", "status"], "", profile.workspace, 15, include_stderr=True).strip()
    if not status:
        raise ValueError("Codex未返回登录状态")
    return status


def codex_answer(profile, messages, job, image_paths=(), output_schema=None):
    command = [codex_command(profile), "exec", "--json", "--ephemeral", "--sandbox", "read-only",
               "--skip-git-repo-check", "--color", "never", "-c", 'forced_login_method="chatgpt"', "-C", str(profile.workspace)]
    if profile.codex_model:
        command += ["--model", profile.codex_model]
    if image_paths:
        command += ["--ignore-user-config", "-c", 'web_search="disabled"']
        for feature in ("shell_tool", "unified_exec", "apps", "plugins", "view_image", "computer_use", "browser_use", "in_app_browser", "image_generation", "multi_agent", "memories", "code_mode_host", "goals", "sleep_tool"):
            command += ["--disable", feature]
        for path in image_paths:
            source = Path(path).resolve(strict=True)
            if source.suffix.lower() != ".png":
                raise ValueError("影像问答仅接收已授权的脱敏PNG")
            command += ["--image", str(source)]
    if output_schema is not None:
        command += ["--output-schema", str(output_schema)]
    command.append("-")
    prompt = json.dumps({"instruction": profile.system_prompt, "conversation": messages}, ensure_ascii=False)
    raw = job.run(command, prompt, profile.workspace, profile.budget.max_seconds)
    events = [json.loads(line) for line in raw.splitlines() if line.strip()]
    errors = [e for e in events if e.get("type") in {"error", "turn.failed"}]
    if errors:
        raise RuntimeError(json.dumps(errors, ensure_ascii=False))
    answers = [e["item"]["text"] for e in events if e.get("type") == "item.completed"
               and e.get("item", {}).get("type") == "agent_message"]
    completed = [e for e in events if e.get("type") == "turn.completed"]
    item_types = [e["item"]["type"] for e in events if e.get("type") == "item.completed"]
    text_event_types = {"agent_message", "reasoning", "todo_list", "error"}
    unexpected = [e["item"] for e in events if e.get("type") == "item.completed" and e["item"]["type"] not in text_event_types]
    if image_paths and unexpected:
        descriptions = [{k: item[k] for k in ("type", "server", "tool", "status") if k in item} for item in unexpected]
        raise PermissionError("影像分析出现非文字工具事件：" + json.dumps(descriptions, ensure_ascii=False))
    if not answers or not completed:
        raise ValueError("Codex没有返回完整回答")
    return {"text": answers[-1], "backend": "codex", "model": profile.codex_model or "模型未提供（Codex默认配置）",
            "usage": completed[-1].get("usage", {}), "session_persisted": False,
            "completed_item_types": item_types, "image_count": len(image_paths),
            "notifications": [e["item"]["message"] for e in events if e.get("type") == "item.completed" and e["item"]["type"] == "error"]}


class TextBackend(RemoteBackend):
    def __init__(self, profile, messages):
        config = profile.backend.model_copy(update={"backend_type": profile.assistant})
        super().__init__(config, profile.budget)
        self.system = profile.system_prompt
        self.messages = messages

    def request_spec(self):
        vendor, base = self.config.backend_type, self.config.base_url.rstrip("/")
        if not self.config.model:
            raise ValueError("请配置实际模型名称")
        if vendor == "openai_compat":
            return base + "/chat/completions", {"Content-Type": "application/json", "Authorization": "Bearer " + (self.key or "local")}, {
                "model": self.config.model, "messages": [{"role": "system", "content": self.system}] + self.messages,
                "max_tokens": self.budget.max_output_tokens}
        if not self.key:
            raise ValueError("指定的API密钥环境变量为空")
        if vendor == "anthropic":
            return base + "/v1/messages", {"Content-Type": "application/json", "x-api-key": self.key, "anthropic-version": "2023-06-01"}, {
                "model": self.config.model, "system": self.system, "messages": self.messages, "max_tokens": self.budget.max_output_tokens}
        from urllib.parse import quote

        return base + "/models/" + quote(self.config.model, safe="") + ":generateContent", {"Content-Type": "application/json", "x-goog-api-key": self.key}, {
            "systemInstruction": {"parts": [{"text": self.system}]},
            "contents": [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]} for m in self.messages],
            "generationConfig": {"maxOutputTokens": self.budget.max_output_tokens}}

    def accept_response(self, response):
        if self.config.backend_type == "openai_compat":
            text, usage = response["choices"][0]["message"]["content"], response.get("usage", {})
        elif self.config.backend_type == "anthropic":
            text = "\n".join(b["text"] for b in response["content"] if b["type"] == "text")
            usage = response.get("usage", {})
        else:
            text = "\n".join(p["text"] for p in response["candidates"][0]["content"]["parts"] if "text" in p)
            usage = response.get("usageMetadata", {})
        if not isinstance(text, str) or not text.strip():
            raise ValueError("模型未返回文字结果")
        return {"text": text, "backend": self.config.backend_type, "model": self.config.model, "usage": usage}


def answer(profile, messages, job):
    if sum(len(m["content"]) for m in messages) > 120000:
        raise ValueError("会话超过120000字符，请保存后新建会话")
    if profile.assistant == "codex":
        return codex_answer(profile, messages, job)
    if profile.assistant == "cli_agent":
        if not profile.backend.cli_command or not profile.backend.allow_external_data:
            raise PermissionError("宿主CLI需要明确命令和数据传输许可")
        raw = job.run(list(profile.backend.cli_command), json.dumps({"protocol": "chd-text-json-v1", "system": profile.system_prompt,
                       "messages": messages}, ensure_ascii=False), Path(profile.workspace), profile.budget.max_seconds)
        result = json.loads(raw)
        if not isinstance(result.get("text"), str) or not result["text"].strip():
            raise ValueError("宿主CLI必须返回含非空text的JSON对象")
        return {"text": result["text"], "backend": "cli_agent", "model": result.get("model", "模型未提供"), "usage": result.get("usage", {})}
    return TextBackend(profile, messages).next_action()
