"""Offline tests for ClaudeCliClient (monkeypatched subprocess)."""

import asyncio
import json
from typing import Any

import pytest

from memorch.llm.claude_cli import ClaudeCliClient
from memorch.llm.client import BadOutput, LlmCall, LlmError
from memorch.settings.model import LlmSettings

SCHEMA = {
    "type": "object",
    "properties": {"language": {"type": "string"}},
    "required": ["language"],
}


class FakeProcess:
    def __init__(
        self,
        stdout: bytes = b"",
        stderr: bytes = b"",
        returncode: int | None = 0,
        delay: float = 0.0,
    ) -> None:
        self._stdout = stdout
        self._stderr = stderr
        self.returncode = returncode
        self._delay = delay
        self.killed = False

    async def communicate(self) -> tuple[bytes, bytes]:
        if self._delay:
            await asyncio.sleep(self._delay)
        return self._stdout, self._stderr

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    async def wait(self) -> int | None:
        return self.returncode


def make_client(**overrides: Any) -> ClaudeCliClient:
    fields: dict[str, Any] = {
        "backend": "claude_cli",
        "model": "haiku",
        "schema_turns": 2,
        "timeout_sec": 5,
    }
    fields.update(overrides)
    return ClaudeCliClient(LlmSettings(**fields))


def install_fake(
    monkeypatch: pytest.MonkeyPatch,
    proc: FakeProcess,
    captured: dict[str, Any],
) -> None:
    async def fake_exec(*args: Any, **kwargs: Any) -> FakeProcess:
        captured["argv"] = list(args)
        captured["kwargs"] = kwargs
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)


def result_payload(**overrides: Any) -> bytes:
    payload: dict[str, Any] = {
        "is_error": False,
        "subtype": "success",
        "result": "German",
        "structured_output": None,
    }
    payload.update(overrides)
    return json.dumps(payload).encode()


def test_command_builds_the_claude_argv() -> None:
    client = make_client()
    argv = client.command(LlmCall(prompt="Which language?", model="sonnet"))
    assert argv == [
        "claude",
        "-p",
        "Which language?",
        "--tools",
        "",
        "--max-turns",
        "1",
        "--strict-mcp-config",
        "--output-format",
        "json",
        "--model",
        "sonnet",
    ]


def test_command_adds_system_prompt_schema_and_schema_turns() -> None:
    client = make_client(schema_turns=3)
    argv = client.command(LlmCall(prompt="Which?", system_prompt="Be brief.", output_schema=SCHEMA))
    assert argv[argv.index("--tools") + 1] == ""
    assert "--strict-mcp-config" in argv
    assert argv[argv.index("--max-turns") + 1] == "3"
    assert argv[argv.index("--system-prompt") + 1] == "Be brief."
    assert argv[argv.index("--json-schema") + 1] == json.dumps(SCHEMA)
    # System prompt and schema come after --model, schema last.
    assert argv.index("--model") < argv.index("--system-prompt") < argv.index("--json-schema")


def test_command_omits_system_prompt_and_schema_when_absent() -> None:
    argv = make_client().command(LlmCall(prompt="?"))
    assert "--system-prompt" not in argv
    assert "--json-schema" not in argv


def test_model_falls_back_to_haiku_when_call_and_settings_are_empty() -> None:
    client = make_client(model="")
    argv = client.command(LlmCall(prompt="?"))
    assert argv[argv.index("--model") + 1] == "haiku"


async def test_complete_uses_devnull_stdin_bypass_env_and_cwd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proc = FakeProcess(stdout=result_payload())
    captured: dict[str, Any] = {}
    install_fake(monkeypatch, proc, captured)

    reply = await make_client().complete(
        LlmCall(prompt="Which language?", timeout_sec=5, cwd="/tmp/workdir")
    )

    assert reply.text == "German"
    assert reply.output is None
    assert reply.model == "haiku"
    kwargs = captured["kwargs"]
    assert kwargs["stdin"] == asyncio.subprocess.DEVNULL
    assert kwargs["stdin"] is asyncio.subprocess.DEVNULL
    assert kwargs["stdout"] == asyncio.subprocess.PIPE
    assert kwargs["stderr"] == asyncio.subprocess.PIPE
    assert kwargs["env"]["MEMORCH_BYPASS"] == "1"
    assert kwargs["cwd"] == "/tmp/workdir"
    assert captured["argv"][:2] == ["claude", "-p"]


async def test_complete_omits_cwd_when_not_set(monkeypatch: pytest.MonkeyPatch) -> None:
    proc = FakeProcess(stdout=result_payload())
    captured: dict[str, Any] = {}
    install_fake(monkeypatch, proc, captured)

    await make_client().complete(LlmCall(prompt="?", timeout_sec=5))
    assert "cwd" not in captured["kwargs"]


async def test_complete_validates_structured_output(monkeypatch: pytest.MonkeyPatch) -> None:
    proc = FakeProcess(
        stdout=result_payload(
            result="ignored text",
            structured_output={"language": "German"},
        )
    )
    captured: dict[str, Any] = {}
    install_fake(monkeypatch, proc, captured)

    reply = await make_client().complete(
        LlmCall(prompt="Which?", output_schema=SCHEMA, timeout_sec=5)
    )

    assert reply.text == "ignored text"
    assert reply.output == {"language": "German"}
    assert captured["argv"][captured["argv"].index("--json-schema") + 1] == json.dumps(SCHEMA)


async def test_complete_falls_back_to_parsing_result_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proc = FakeProcess(stdout=result_payload(result='{"language": "German"}'))
    install_fake(monkeypatch, proc, {})

    reply = await make_client().complete(
        LlmCall(prompt="Which?", output_schema=SCHEMA, timeout_sec=5)
    )

    assert reply.text == '{"language": "German"}'
    assert reply.output == {"language": "German"}


async def test_complete_rejects_structured_output_that_breaks_the_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proc = FakeProcess(stdout=result_payload(structured_output={"language": 7}))
    install_fake(monkeypatch, proc, {})

    with pytest.raises(BadOutput):
        await make_client().complete(LlmCall(prompt="Which?", output_schema=SCHEMA, timeout_sec=5))


async def test_complete_missing_structured_output_and_bad_text_raises_bad_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proc = FakeProcess(stdout=result_payload(result="not json"))
    install_fake(monkeypatch, proc, {})

    with pytest.raises(BadOutput):
        await make_client().complete(LlmCall(prompt="Which?", output_schema=SCHEMA, timeout_sec=5))


async def test_is_error_raises_llm_error(monkeypatch: pytest.MonkeyPatch) -> None:
    proc = FakeProcess(
        stdout=result_payload(is_error=True, subtype="error_max_turns", result="gave up")
    )
    install_fake(monkeypatch, proc, {})

    with pytest.raises(LlmError, match="error_max_turns"):
        await make_client().complete(LlmCall(prompt="?", timeout_sec=5))


async def test_non_json_output_raises_llm_error(monkeypatch: pytest.MonkeyPatch) -> None:
    proc = FakeProcess(stdout=b"not json at all", stderr=b"boom")
    install_fake(monkeypatch, proc, {})

    with pytest.raises(LlmError, match="non-JSON"):
        await make_client().complete(LlmCall(prompt="?", timeout_sec=5))


async def test_nonzero_exit_without_valid_json_raises_llm_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proc = FakeProcess(stdout=b"", stderr=b"boom", returncode=2)
    install_fake(monkeypatch, proc, {})

    with pytest.raises(LlmError, match="exit 2"):
        await make_client().complete(LlmCall(prompt="?", timeout_sec=5))


async def test_timeout_kills_the_subprocess_and_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proc = FakeProcess(delay=10.0)
    install_fake(monkeypatch, proc, {})

    with pytest.raises(LlmError, match="timed out"):
        await make_client().complete(LlmCall(prompt="?", timeout_sec=1))
    assert proc.killed is True
