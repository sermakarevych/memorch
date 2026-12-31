import asyncio
import json
import os
from typing import Any

from memorch.llm.client import LlmCall, LlmClient, LlmError, LlmReply
from memorch.llm.json_parse import parse_json_object
from memorch.settings.model import LlmSettings


class ClaudeCliClient(LlmClient):
    def __init__(self, settings: LlmSettings) -> None:
        self.settings = settings

    async def complete(self, call: LlmCall) -> LlmReply:
        model = self._model_for(call)
        timeout = float(call.timeout_sec or self.settings.timeout_sec)
        proc = await self._start_process(call)
        stdout, stderr = await self._communicate(proc, timeout=timeout)
        return self._reply_from(
            stdout,
            stderr,
            returncode=proc.returncode,
            call=call,
            model=model,
        )

    def command(self, call: LlmCall) -> list[str]:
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
            self._model_for(call),
        ]
        if call.system_prompt:
            argv += ["--system-prompt", call.system_prompt]
        if call.output_schema is not None:
            argv += ["--json-schema", json.dumps(call.output_schema)]
        return argv

    def _model_for(self, call: LlmCall) -> str:
        return call.model or self.settings.claude_default_model

    async def _start_process(self, call: LlmCall) -> asyncio.subprocess.Process:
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
            return await asyncio.create_subprocess_exec(*argv, **kwargs)
        except OSError as error:
            raise LlmError(f"failed to start claude: {error}") from error

    async def _communicate(
        self, proc: asyncio.subprocess.Process, *, timeout: float
    ) -> tuple[bytes, bytes]:
        try:
            return await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except TimeoutError as error:
            await self._kill_process(proc)
            raise LlmError(f"claude timed out after {timeout:g}s") from error
        except OSError as error:
            raise LlmError(f"claude run failed: {error}") from error

    async def _kill_process(self, proc: asyncio.subprocess.Process) -> None:
        try:
            proc.kill()
            await asyncio.wait_for(proc.wait(), timeout=self.settings.kill_wait_sec)
        except (OSError, TimeoutError) as error:
            raise LlmError(f"failed to stop claude process: {error}") from error

    def _reply_from(
        self,
        stdout: bytes | str,
        stderr: bytes | str,
        *,
        returncode: int | None,
        call: LlmCall,
        model: str,
    ) -> LlmReply:
        raw = stdout.decode(errors="replace") if isinstance(stdout, bytes) else stdout
        try:
            payload: Any = json.loads(raw)
        except json.JSONDecodeError as error:
            stderr_text = stderr.decode(errors="replace") if isinstance(stderr, bytes) else stderr
            said = stderr_text.strip()[: self.settings.error_clip_chars]
            detail = f"; stderr: {said}" if said else ""
            raise LlmError(
                f"claude printed no result object (non-JSON output, exit {returncode}): "
                f"{raw.strip()[: self.settings.error_clip_chars]}{detail}"
            ) from error
        if not isinstance(payload, dict):
            raise LlmError(
                f"claude printed no result object (non-JSON output, exit {returncode}): "
                f"{raw.strip()[: self.settings.error_clip_chars]}"
            )
        result_value: Any = payload.get("result")
        result = result_value if isinstance(result_value, str) else ""
        if payload.get("is_error"):
            subtype_value: Any = payload.get("subtype")
            subtype = subtype_value if isinstance(subtype_value, str) and subtype_value else "error"
            raise LlmError(f"claude {subtype}: {result[: self.settings.error_clip_chars]}")
        output = self._output_from(payload, result=result, call=call)
        return LlmReply(text=result, output=output, model=model)

    def _output_from(
        self, payload: dict[str, Any], *, result: str, call: LlmCall
    ) -> dict[str, Any] | None:
        structured = payload.get("structured_output")
        if call.output_schema is None:
            return structured if isinstance(structured, dict) else None
        if isinstance(structured, dict):
            return parse_json_object(json.dumps(structured), call.output_schema)
        return parse_json_object(result, call.output_schema)
