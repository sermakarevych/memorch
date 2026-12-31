"""OpenCode standalone CLI judge client (`opencode run --standalone`)."""

import asyncio
import contextlib
import json
import os
from typing import Any

from memorch.llm.client import LlmCall, LlmClient, LlmError, LlmReply
from memorch.llm.json_parse import parse_json_object
from memorch.settings.model import LlmSettings

SCHEMA_ASK = (
    "Reply with a single raw JSON object and nothing else: no words before or after it, "
    "no code fence. It must match this JSON schema:"
)


def prompt_of(call: LlmCall) -> str:
    """The prompt, with the schema and how to answer it when there is one."""
    if call.output_schema is None:
        return call.prompt
    return f"{call.prompt}\n\n{SCHEMA_ASK}\n{json.dumps(call.output_schema)}"


class OpencodeCliClient(LlmClient):
    """`opencode run` as a plain model call.

    OpenCode has no flag to drop the tools or set the system prompt, so an
    agent carrying both is defined for the run in OPENCODE_CONFIG_CONTENT
    (merged into the user's config, for this process only) with every tool
    off and our prompt. MEMORCH_BYPASS=1 is always set so an OpenCode plugin
    hosting this process never recurses into another judge call.
    """

    def __init__(self, settings: LlmSettings | None = None) -> None:
        self.settings = settings or LlmSettings()

    def command(self, call: LlmCall) -> list[str]:
        """The argv for one call: prompt last, after --agent and --model."""
        model = call.model or self.settings.model
        return [
            "opencode",
            "run",
            "--standalone",
            "--format",
            "json",
            "--agent",
            self.settings.agent,
            "--model",
            model,
            prompt_of(call),
        ]

    # Short alias kept for callers that expect the argv builder by this name.
    def _argv(self, call: LlmCall) -> list[str]:
        return self.command(call)

    def environment(self, call: LlmCall) -> dict[str, str]:
        """The env overlay for the call: no tools, the call's system prompt."""
        agent = {
            "mode": "primary",
            "tools": {"*": False},
            "prompt": call.system_prompt,
        }
        config = {"agent": {self.settings.agent: agent}}
        return {
            "OPENCODE_CONFIG_CONTENT": json.dumps(config),
            "MEMORCH_BYPASS": "1",
        }

    def _prompt_text(self, call: LlmCall) -> str:
        return prompt_of(call)

    async def complete(self, call: LlmCall) -> LlmReply:
        model = call.model or self.settings.model
        timeout = float(call.timeout_sec or self.settings.timeout_sec)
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
            proc = await asyncio.create_subprocess_exec(*argv, **kwargs)
        except OSError as error:
            raise LlmError(f"failed to start opencode: {error}") from None
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except TimeoutError:
            await self._kill(proc)
            raise LlmError(f"opencode timed out after {timeout:g}s") from None
        except Exception as error:  # noqa: BLE001 - surfaced as LlmError below
            raise LlmError(f"opencode run failed: {error}") from None
        text = self._text_from_jsonl(stdout)
        if proc.returncode not in (0, None) and not text:
            if isinstance(stderr, bytes):
                said = stderr.decode(errors="replace").strip()[:500]
            elif isinstance(stderr, str):
                said = stderr.strip()[:500]
            else:
                said = ""
            detail = f": {said}" if said else ""
            raise LlmError(f"opencode exited {proc.returncode}{detail} (no text returned)")
        return LlmReply(
            text=text,
            output=parse_json_object(text, call.output_schema),
            model=model,
        )

    async def _kill(self, proc: Any) -> None:
        kill = getattr(proc, "kill", None)
        if callable(kill):
            with contextlib.suppress(Exception):
                kill()
        wait = getattr(proc, "wait", None)
        if callable(wait):
            with contextlib.suppress(Exception):
                await asyncio.wait_for(wait(), timeout=1.0)

    def _text_from_jsonl(self, stdout: bytes | str) -> str:
        raw = stdout.decode(errors="replace") if isinstance(stdout, bytes) else stdout
        parts: list[str] = []
        for line in raw.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload: Any = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict):
                continue
            line_type = payload.get("type")
            if line_type == "error":
                raise LlmError(self._error_text(payload, stripped))
            if line_type == "text":
                part = payload.get("part")
                text_value: Any = (
                    part.get("text") if isinstance(part, dict) else payload.get("text")
                )
                if isinstance(text_value, str):
                    parts.append(text_value)
        return "".join(parts)

    @staticmethod
    def _error_text(payload: dict[str, Any], fallback: str) -> str:
        error = payload.get("error")
        if isinstance(error, dict):
            message = error.get("message") or error.get("name") or error.get("data")
            if message:
                return f"opencode error: {message}"[:500]
            return f"opencode error: {json.dumps(error)[:500]}"
        if isinstance(error, str) and error:
            return f"opencode error: {error[:500]}"
        message = payload.get("message")
        if isinstance(message, str) and message:
            return f"opencode error: {message[:500]}"
        return f"opencode error: {fallback[:500]}"
