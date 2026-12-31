import asyncio
import json
import os
from typing import Any

from memorch.llm.client import LlmCall, LlmClient, LlmError, LlmReply
from memorch.llm.json_parse import parse_json_object
from memorch.llm.schema_prompt import prompt_with_schema
from memorch.settings.model import LlmSettings


class OpencodeCliClient(LlmClient):
    def __init__(self, settings: LlmSettings) -> None:
        self.settings = settings

    async def complete(self, call: LlmCall) -> LlmReply:
        model = call.model or self.settings.model
        timeout = float(call.timeout_sec or self.settings.timeout_sec)
        proc = await self._start_process(call)
        stdout, stderr = await self._communicate(proc, timeout=timeout)
        text = _text_from_jsonl(stdout, error_clip_chars=self.settings.error_clip_chars)
        self._raise_for_failed_process(proc.returncode, stderr, text)
        return LlmReply(
            text=text,
            output=parse_json_object(text, call.output_schema),
            model=model,
        )

    def command(self, call: LlmCall) -> list[str]:
        return [
            "opencode",
            "run",
            "--standalone",
            "--format",
            "json",
            "--agent",
            self.settings.agent,
            "--model",
            call.model or self.settings.model,
            prompt_with_schema(call),
        ]

    def environment(self, call: LlmCall) -> dict[str, str]:
        agent_config = {
            "mode": "primary",
            "tools": {"*": False},
            "prompt": call.system_prompt,
        }
        config = {"agent": {self.settings.agent: agent_config}}
        return {
            "OPENCODE_CONFIG_CONTENT": json.dumps(config),
            "MEMORCH_BYPASS": "1",
        }

    async def _start_process(self, call: LlmCall) -> asyncio.subprocess.Process:
        argv = self.command(call)
        env = {**os.environ, **self.environment(call)}
        kwargs: dict[str, Any] = {
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
            "env": env,
        }
        if call.cwd:
            kwargs["cwd"] = call.cwd
        try:
            return await asyncio.create_subprocess_exec(*argv, **kwargs)
        except OSError as error:
            raise LlmError(f"failed to start opencode: {error}") from error

    async def _communicate(
        self, proc: asyncio.subprocess.Process, *, timeout: float
    ) -> tuple[bytes, bytes]:
        try:
            return await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except TimeoutError as error:
            await self._kill_process(proc)
            raise LlmError(f"opencode timed out after {timeout:g}s") from error
        except OSError as error:
            raise LlmError(f"opencode run failed: {error}") from error

    async def _kill_process(self, proc: asyncio.subprocess.Process) -> None:
        try:
            proc.kill()
            await asyncio.wait_for(proc.wait(), timeout=self.settings.kill_wait_sec)
        except (OSError, TimeoutError) as error:
            raise LlmError(f"failed to stop opencode process: {error}") from error

    def _raise_for_failed_process(
        self, returncode: int | None, stderr: bytes | str, text: str
    ) -> None:
        if returncode in (0, None) or text:
            return
        stderr_text = stderr.decode(errors="replace") if isinstance(stderr, bytes) else stderr
        said = stderr_text.strip()[: self.settings.error_clip_chars]
        detail = f": {said}" if said else ""
        raise LlmError(f"opencode exited {returncode}{detail} (no text returned)")


def _text_from_jsonl(stdout: bytes | str, *, error_clip_chars: int) -> str:
    raw = stdout.decode(errors="replace") if isinstance(stdout, bytes) else stdout
    parts: list[str] = []
    for line in raw.splitlines():
        text_value = _text_from_jsonl_line(line, error_clip_chars=error_clip_chars)
        if text_value is not None:
            parts.append(text_value)
    return "".join(parts)


def _text_from_jsonl_line(line: str, *, error_clip_chars: int) -> str | None:
    stripped = line.strip()
    if not stripped:
        return None
    try:
        payload: Any = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("type") == "error":
        raise LlmError(_error_text(payload, stripped, error_clip_chars=error_clip_chars))
    return _text_value_from_payload(payload)


def _text_value_from_payload(payload: dict[str, Any]) -> str | None:
    part = payload.get("part")
    text_value: Any = part.get("text") if isinstance(part, dict) else payload.get("text")
    if payload.get("type") == "text" and isinstance(text_value, str):
        return text_value
    return None


def _error_text(payload: dict[str, Any], fallback: str, *, error_clip_chars: int) -> str:
    error = payload.get("error")
    if isinstance(error, dict):
        message = error.get("message") or error.get("name") or error.get("data")
        detail = str(message) if message else json.dumps(error)
        return f"opencode error: {detail}"[:error_clip_chars]
    if isinstance(error, str) and error:
        return f"opencode error: {error}"[:error_clip_chars]
    message = payload.get("message")
    if isinstance(message, str) and message:
        return f"opencode error: {message}"[:error_clip_chars]
    return f"opencode error: {fallback}"[:error_clip_chars]
