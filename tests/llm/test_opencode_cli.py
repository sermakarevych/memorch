"""Offline tests for OpencodeCliClient (monkeypatched subprocess)."""

import asyncio
import json
from typing import Any

import pytest

from memorch.llm.client import LlmCall, LlmError
from memorch.llm.opencode_cli import OpencodeCliClient, prompt_of
from memorch.settings.model import LlmSettings

SCHEMA = {
    "type": "object",
    "properties": {"language": {"type": "string"}},
    "required": ["language"],
}


def line(type_: str, **part: Any) -> str:
    return json.dumps({"type": type_, "sessionID": "ses_1", "part": part})


def text_line(text: str) -> str:
    return line("text", type="text", text=text)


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


def make_client() -> OpencodeCliClient:
    return OpencodeCliClient(
        LlmSettings(
            backend="opencode_cli",
            model="opencode-go/muse-ember-1.1",
            agent="memorch-judge",
            timeout_sec=5,
        )
    )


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


def test_command_names_agent_model_and_sends_prompt_last() -> None:
    client = make_client()
    call = LlmCall(prompt="Which language?", model="opencode-go/muse-ember-1.1")
    argv = client.command(call)
    assert argv[:5] == ["opencode", "run", "--standalone", "--format", "json"]
    assert argv[argv.index("--agent") + 1] == "memorch-judge"
    assert argv[argv.index("--model") + 1] == "opencode-go/muse-ember-1.1"
    assert argv[-1] == "Which language?"


def test_command_falls_back_to_the_settings_model() -> None:
    client = make_client()
    argv = client.command(LlmCall(prompt="Hi?"))
    assert argv[argv.index("--model") + 1] == "opencode-go/muse-ember-1.1"


def test_prompt_of_appends_schema_instructions_only_with_a_schema() -> None:
    assert prompt_of(LlmCall(prompt="Which?")) == "Which?"
    text = prompt_of(LlmCall(prompt="Which?", output_schema=SCHEMA))
    assert text.startswith("Which?\n\n")
    assert "single raw JSON object" in text
    assert text.endswith(json.dumps(SCHEMA))


def test_environment_disables_tools_sets_system_prompt_and_bypasses_recursion() -> None:
    client = make_client()
    env = client.environment(LlmCall(prompt="?", system_prompt="Be brief."))
    assert env["MEMORCH_BYPASS"] == "1"
    config = json.loads(env["OPENCODE_CONFIG_CONTENT"])
    agent = config["agent"]["memorch-judge"]
    assert agent["mode"] == "primary"
    assert agent["tools"] == {"*": False}
    assert agent["prompt"] == "Be brief."


async def test_complete_builds_argv_and_env_and_joins_text_parts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stdout = "\n".join(
        [line("step_start"), text_line("Ger"), text_line("man"), line("step_finish")]
    ).encode()
    proc = FakeProcess(stdout=stdout)
    captured: dict[str, Any] = {}
    install_fake(monkeypatch, proc, captured)

    reply = await make_client().complete(
        LlmCall(prompt="Which language?", system_prompt="Be brief.", timeout_sec=5)
    )

    assert reply.text == "German"
    assert reply.output is None
    assert reply.model == "opencode-go/muse-ember-1.1"
    argv = captured["argv"]
    assert argv[:5] == ["opencode", "run", "--standalone", "--format", "json"]
    assert argv[argv.index("--agent") + 1] == "memorch-judge"
    assert argv[argv.index("--model") + 1] == "opencode-go/muse-ember-1.1"
    assert argv[-1] == "Which language?"
    env = captured["kwargs"]["env"]
    assert env["MEMORCH_BYPASS"] == "1"
    agent = json.loads(env["OPENCODE_CONFIG_CONTENT"])["agent"]["memorch-judge"]
    assert agent["tools"] == {"*": False}
    assert agent["prompt"] == "Be brief."


async def test_complete_appends_schema_instructions_and_validates_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = json.dumps({"language": "German"})
    proc = FakeProcess(stdout=text_line(body).encode())
    captured: dict[str, Any] = {}
    install_fake(monkeypatch, proc, captured)

    reply = await make_client().complete(
        LlmCall(prompt="Which?", output_schema=SCHEMA, timeout_sec=5)
    )

    prompt_sent = captured["argv"][-1]
    assert "single raw JSON object" in prompt_sent
    assert prompt_sent.endswith(json.dumps(SCHEMA))
    assert reply.text == body
    assert reply.output == {"language": "German"}


async def test_complete_ignores_non_json_lines(monkeypatch: pytest.MonkeyPatch) -> None:
    stdout = f"some log noise\n{text_line('hello')}\n".encode()
    proc = FakeProcess(stdout=stdout)
    install_fake(monkeypatch, proc, {})

    reply = await make_client().complete(LlmCall(prompt="?", timeout_sec=5))
    assert reply.text == "hello"


async def test_an_error_line_raises_llm_error(monkeypatch: pytest.MonkeyPatch) -> None:
    stream = json.dumps(
        {"type": "error", "sessionID": "ses_1", "error": {"name": "AuthError", "message": "nope"}}
    )
    proc = FakeProcess(stdout=stream.encode())
    install_fake(monkeypatch, proc, {})

    with pytest.raises(LlmError, match="nope"):
        await make_client().complete(LlmCall(prompt="?", timeout_sec=5))


async def test_nonzero_exit_without_text_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    proc = FakeProcess(stdout=b"", stderr=b"boom", returncode=2)
    install_fake(monkeypatch, proc, {})

    with pytest.raises(LlmError, match="exited 2"):
        await make_client().complete(LlmCall(prompt="?", timeout_sec=5))


async def test_nonzero_exit_with_text_still_returns_the_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proc = FakeProcess(stdout=text_line("German").encode(), stderr=b"warn", returncode=1)
    install_fake(monkeypatch, proc, {})

    reply = await make_client().complete(LlmCall(prompt="?", timeout_sec=5))
    assert reply.text == "German"


async def test_timeout_kills_the_subprocess_and_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    proc = FakeProcess(delay=10.0)
    install_fake(monkeypatch, proc, {})

    with pytest.raises(LlmError, match="timed out"):
        await make_client().complete(LlmCall(prompt="?", timeout_sec=1))
    assert proc.killed is True
