"""Tests for the Codex harness adapter."""

import json

import pytest

from memorch.contract import AuditDecision
from memorch.harnesses.base import HarnessHook
from memorch.harnesses.codex import CodexHook

BYPASS_VALUES = ["1", "true", "yes", "on", " TRUE ", "Yes"]


@pytest.fixture
def hook() -> CodexHook:
    return CodexHook()


def test_is_harness_hook_with_name(hook: CodexHook) -> None:
    assert isinstance(hook, HarnessHook)
    assert hook.name == "codex"


def test_parse_pre_basic_session_id_preferred(hook: CodexHook) -> None:
    payload = {
        "session_id": "s1",
        "turn_id": "t1",
        "thread_id": "th1",
        "prompt": "hello",
        "cwd": "/tmp/proj",
    }
    result = hook.parse_pre(payload, {})
    assert result is not None
    assert result.harness == "codex"
    assert result.session_id == "s1"
    assert result.prompt == "hello"
    assert result.cwd == "/tmp/proj"
    assert result.raw == payload


def test_parse_pre_falls_back_to_turn_id(hook: CodexHook) -> None:
    result = hook.parse_pre({"turn_id": "t1", "thread_id": "th1", "prompt": "hi"}, {})
    assert result is not None
    assert result.session_id == "t1"


def test_parse_pre_falls_back_to_thread_id(hook: CodexHook) -> None:
    result = hook.parse_pre({"thread_id": "th1", "prompt": "hi"}, {})
    assert result is not None
    assert result.session_id == "th1"


def test_parse_pre_falls_back_to_default_session(hook: CodexHook) -> None:
    result = hook.parse_pre({"prompt": "hi"}, {})
    assert result is not None
    assert result.session_id == "default"


def test_parse_pre_empty_session_falls_back(hook: CodexHook) -> None:
    payload = {"session_id": "", "turn_id": "t9", "prompt": "hi"}
    result = hook.parse_pre(payload, {})
    assert result is not None
    assert result.session_id == "t9"


@pytest.mark.parametrize("prompt", ["", "   "])
def test_parse_pre_empty_prompt_returns_none(hook: CodexHook, prompt: str) -> None:
    assert hook.parse_pre({"session_id": "s1", "prompt": prompt}, {}) is None


@pytest.mark.parametrize("value", BYPASS_VALUES)
def test_parse_pre_bypass_env_guard(hook: CodexHook, value: str) -> None:
    payload = {"session_id": "s1", "prompt": "hello"}
    assert hook.parse_pre(payload, {"MEMORCH_BYPASS": value}) is None


@pytest.mark.parametrize("value", BYPASS_VALUES)
def test_parse_post_bypass_env_guard(hook: CodexHook, value: str) -> None:
    payload = {"session_id": "s1", "last_assistant_message": "done"}
    assert hook.parse_post(payload, {"MEMORCH_BYPASS": value}) is None


def test_format_pre_returns_context_on_stdout(hook: CodexHook) -> None:
    out = hook.format_pre("memory block")
    assert out.stdout == "memory block"
    assert out.exit_code == 0


def test_parse_post_last_assistant_message_preferred(hook: CodexHook) -> None:
    payload = {
        "session_id": "s1",
        "last_assistant_message": "from last",
        "assistant_message": "from assistant",
        "output": "from output",
        "cwd": "/tmp/proj",
        "stop_hook_active": False,
    }
    result = hook.parse_post(payload, {})
    assert result is not None
    assert result.harness == "codex"
    assert result.session_id == "s1"
    assert result.assistant_message == "from last"
    assert result.cwd == "/tmp/proj"
    assert result.raw == payload


def test_parse_post_falls_back_to_assistant_message(hook: CodexHook) -> None:
    payload = {"session_id": "s1", "assistant_message": "from assistant", "output": "out"}
    result = hook.parse_post(payload, {})
    assert result is not None
    assert result.assistant_message == "from assistant"


def test_parse_post_falls_back_to_output(hook: CodexHook) -> None:
    payload = {"session_id": "s1", "output": "from output"}
    result = hook.parse_post(payload, {})
    assert result is not None
    assert result.assistant_message == "from output"


def test_parse_post_session_fallbacks(hook: CodexHook) -> None:
    by_turn = hook.parse_post({"turn_id": "t1", "assistant_message": "x"}, {})
    assert by_turn is not None
    assert by_turn.session_id == "t1"

    by_thread = hook.parse_post({"thread_id": "th1", "assistant_message": "x"}, {})
    assert by_thread is not None
    assert by_thread.session_id == "th1"

    by_default = hook.parse_post({"assistant_message": "x"}, {})
    assert by_default is not None
    assert by_default.session_id == "default"


def test_parse_post_stop_hook_active_skips(hook: CodexHook) -> None:
    payload = {"session_id": "s1", "assistant_message": "x", "stop_hook_active": True}
    assert hook.parse_post(payload, {}) is None


@pytest.mark.parametrize("message", ["", "   "])
def test_parse_post_empty_assistant_returns_none(hook: CodexHook, message: str) -> None:
    payload = {"session_id": "s1", "assistant_message": message}
    assert hook.parse_post(payload, {}) is None


def test_parse_post_missing_assistant_returns_none(hook: CodexHook) -> None:
    assert hook.parse_post({"session_id": "s1"}, {}) is None


def test_format_post_passed(hook: CodexHook) -> None:
    out = hook.format_post(AuditDecision(passed=True))
    assert out.exit_code == 0
    assert out.stdout == ""
    assert out.stderr == ""


def test_format_post_failed_exit_code_2_with_feedback(hook: CodexHook) -> None:
    out = hook.format_post(AuditDecision(passed=False, feedback="revise"))
    assert out.exit_code == 2
    assert out.stderr == "revise"


def test_format_post_failed_default_feedback(hook: CodexHook) -> None:
    out = hook.format_post(AuditDecision(passed=False))
    assert out.exit_code == 2
    assert out.stderr == "MemOrch audit failed; please revise."


def _command_of(group: list[dict]) -> str:
    return str(group[0]["hooks"][0]["command"])


def test_install_snippet_is_valid_pretty_json(hook: CodexHook) -> None:
    snippet = hook.install_snippet()
    data = json.loads(snippet)
    assert "\n  " in snippet
    hooks = data["hooks"]
    assert _command_of(hooks["UserPromptSubmit"]) == "memorch hook pre --harness codex"
    assert _command_of(hooks["Stop"]) == "memorch hook post --harness codex"


def test_install_snippet_custom_bin(hook: CodexHook) -> None:
    data = json.loads(hook.install_snippet("my-memorch"))
    assert _command_of(data["hooks"]["UserPromptSubmit"]) == "my-memorch hook pre --harness codex"
    assert _command_of(data["hooks"]["Stop"]) == "my-memorch hook post --harness codex"
