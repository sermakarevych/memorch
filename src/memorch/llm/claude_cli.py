"""Claude CLI judge client (`claude -p`)."""

import asyncio
import contextlib
import json
import os
from typing import Any

from memorch.llm.client import LlmCall, LlmClient, LlmError, LlmReply
from memorch.llm.json_parse import parse_json_object
from memorch.settings.model import LlmSettings

_DEFAULT_MODEL = "haiku"


class ClaudeCliClient(LlmClient):
    """`claude -p` as a plain model call.

    `--tools ""` is what makes it one request: with no tool to call the model
    answers and stops. `--strict-mcp-config` keeps the user's MCP servers
    out, `--json-schema` makes the model emit the object as
    `structured_output`. stdin is DEVNULL because claude hangs on an open
    stdin, and MEMORCH_BYPASS=1 is always set so a Claude Code hook hosting
    this process never recurses into another judge call.
    """

    def __init__(self, settings: LlmSettings | None = None) -> None:
        self.settings = settings if settings is not None else LlmSettings()

    def _model(self, call: LlmCall) -> str:
        return call.model or self.settings.model or _DEFAULT_MODEL

    def command(self, call: LlmCall) -> list[str]:
        """The argv for one call."""
        model = self._model(call)
        argv = [
            "claude",
            "-p",
            call.prompt,
            "--tools",
            "",
            "--max-turns",
            str(self.settings.schema_turns if call.output_schema else 1),
            "--strict-mcp-config",
            "--output-format",
            "json",
            "--model",
            model,
        ]
        if call.system_prompt:
            argv += ["--system-prompt", call.system_prompt]
        if call.output_schema is not None:
            argv += ["--json-schema", json.dumps(call.output_schema)]
        return argv

    # Short alias kept for callers that expect the argv builder by this name.
    def _argv(self, call: LlmCall) -> list[str]:
        return self.command(call)

    async def complete(self, call: LlmCall) -> LlmReply:
        model = self._model(call)
        timeout = float(call.timeout_sec or self.settings.timeout_sec)
        argv = self.command(call)
        kwargs: dict[str, Any] = {
            "stdin": asyncio.subprocess.DEVNULL,
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
            "env": {**os.environ, "MEMORCH_BYPASS": "1"},
        }
        if call.cwd:
            kwargs["cwd"] = call.cwd
        try:
            proc = await asyncio.create_subprocess_exec(*argv, **kwargs)
        except OSError as error:
            raise LlmError(f"failed to start claude: {error}") from None
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except TimeoutError:
            await self._kill(proc)
            raise LlmError(f"claude timed out after {timeout:g}s") from None
        except Exception as error:  # noqa: BLE001 - surfaced as LlmError below
            raise LlmError(f"claude run failed: {error}") from None
        return self._reply(stdout, stderr, proc.returncode, call, model)

    async def _kill(self, proc: Any) -> None:  # noqa: ANN401 - duck-typed process in tests
        kill = getattr(proc, "kill", None)
        if callable(kill):
            with contextlib.suppress(Exception):
                kill()
        wait = getattr(proc, "wait", None)
        if callable(wait):
            with contextlib.suppress(Exception):
                await asyncio.wait_for(wait(), timeout=1.0)

    def _reply(
        self,
        stdout: bytes | str,
        stderr: bytes | str,
        returncode: int | None,
        call: LlmCall,
        model: str,
    ) -> LlmReply:
        raw = stdout.decode(errors="replace") if isinstance(stdout, bytes) else stdout
        try:
            payload: Any = json.loads(raw)
        except json.JSONDecodeError:
            said = stderr.decode(errors="replace") if isinstance(stderr, bytes) else stderr
            said = said.strip()[:500] if isinstance(said, str) else ""
            detail = f"; stderr: {said}" if said else ""
            raise LlmError(
                f"claude printed no result object (non-JSON output, exit {returncode}): "
                f"{raw.strip()[:500]}{detail}"
            ) from None
        if not isinstance(payload, dict):
            raise LlmError(
                f"claude printed no result object (non-JSON output, exit {returncode}): "
                f"{raw.strip()[:500]}"
            )
        result_value: Any = payload.get("result")
        result = result_value if isinstance(result_value, str) else ""
        if payload.get("is_error"):
            subtype_value: Any = payload.get("subtype")
            subtype = subtype_value if isinstance(subtype_value, str) and subtype_value else "error"
            raise LlmError(f"claude {subtype}: {result[:500]}")
        structured: Any = payload.get("structured_output")
        output: dict[str, Any] | None
        if call.output_schema is not None:
            if isinstance(structured, dict):
                output = parse_json_object(json.dumps(structured), call.output_schema)
            else:
                output = parse_json_object(result, call.output_schema)
        else:
            output = structured if isinstance(structured, dict) else None
        return LlmReply(text=result, output=output, model=model)
