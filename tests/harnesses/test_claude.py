"""Tests for the Claude Code harness adapter."""

import json

import pytest

from memorch.contract import AuditDecision
from memorch.harnesses.base import HarnessHook
from memorch.harnesses.claude import ClaudeHook

BYPASS_VALUES = ["1", "true", "yes", "on", " TRUE ", "Yes"]


@pytest.fixture
def hook() -> ClaudeHook:
    return ClaudeHook()


def test_is_harness_hook_with_name(hook: ClaudeHook) -> None:
    assert isinstance(hook, HarnessHook)
    assert hook.name == "claude"


def test_parse_pre_basic(hook: ClaudeHook) -> None:
    payload = {"session_id": "s1", "prompt": "hello world", "cwd": "/tmp/proj"}
    result = hook.parse_pre(payload, {})
    assert result is not None
    assert result.harness == "claude"
    assert result.session_id == "s1"
    assert result.prompt == "hello world"
    assert result.cwd == "/tmp/proj"
    assert result.raw == payload


def test_parse_pre_default_session(hook: ClaudeHook) -> None:
    result = hook.parse_pre({"prompt": "hi"}, {})
    assert result is not None
    assert result.session_id == "default"
    assert result.cwd == ""


@pytest.mark.parametrize("prompt", ["", "   ", "\n\t"])
def test_parse_pre_empty_prompt_returns_none(hook: ClaudeHook, prompt: str) -> None:
    assert hook.parse_pre({"session_id": "s1", "prompt": prompt}, {}) is None


@pytest.mark.parametrize("value", BYPASS_VALUES)
def test_parse_pre_bypass_env_guard(hook: ClaudeHook, value: str) -> None:
    payload = {"session_id": "s1", "prompt": "hello", "cwd": "/tmp"}
    assert hook.parse_pre(payload, {"MEMORCH_BYPASS": value}) is None


@pytest.mark.parametrize("value", BYPASS_VALUES)
def test_parse_post_bypass_env_guard(hook: ClaudeHook, value: str) -> None:
    payload = {"session_id": "s1", "last_assistant_message": "done", "cwd": "/tmp"}
    assert hook.parse_post(payload, {"MEMORCH_BYPASS": value}) is None


@pytest.mark.parametrize("value", ["0", "false", "", "off"])
def test_non_bypass_values_do_not_block(hook: ClaudeHook, value: str) -> None:
    env = {"MEMORCH_BYPASS": value}
    assert hook.parse_pre({"prompt": "hi"}, env) is not None
    payload = {"session_id": "s1", "last_assistant_message": "done"}
    assert hook.parse_post(payload, env) is not None


def test_format_pre_returns_context_on_stdout(hook: ClaudeHook) -> None:
    out = hook.format_pre("memory block")
    assert out.stdout == "memory block"
    assert out.stderr == ""
    assert out.exit_code == 0


def test_format_pre_empty_context(hook: ClaudeHook) -> None:
    out = hook.format_pre("")
    assert out.stdout == ""
    assert out.exit_code == 0


def test_parse_post_basic(hook: ClaudeHook) -> None:
    payload = {
        "session_id": "s1",
        "last_assistant_message": "all done",
        "cwd": "/tmp/proj",
        "stop_hook_active": False,
    }
    result = hook.parse_post(payload, {})
    assert result is not None
    assert result.harness == "claude"
    assert result.session_id == "s1"
    assert result.assistant_message == "all done"
    assert result.cwd == "/tmp/proj"
    assert result.raw == payload


def test_parse_post_stop_hook_active_skips(hook: ClaudeHook) -> None:
    payload = {
        "session_id": "s1",
        "last_assistant_message": "all done",
        "stop_hook_active": True,
    }
    assert hook.parse_post(payload, {}) is None


@pytest.mark.parametrize("message", ["", "   "])
def test_parse_post_empty_assistant_returns_none(hook: ClaudeHook, message: str) -> None:
    payload = {"session_id": "s1", "last_assistant_message": message}
    assert hook.parse_post(payload, {}) is None


def test_parse_post_missing_assistant_returns_none(hook: ClaudeHook) -> None:
    assert hook.parse_post({"session_id": "s1"}, {}) is None


def test_format_post_passed(hook: ClaudeHook) -> None:
    out = hook.format_post(AuditDecision(passed=True))
    assert out.exit_code == 0
    assert out.stdout == ""
    assert out.stderr == ""


def test_format_post_failed_exit_code_2_with_feedback(hook: ClaudeHook) -> None:
    out = hook.format_post(AuditDecision(passed=False, feedback="revise this"))
    assert out.exit_code == 2
    assert out.stderr == "revise this"


def test_format_post_failed_default_feedback(hook: ClaudeHook) -> None:
    out = hook.format_post(AuditDecision(passed=False))
    assert out.exit_code == 2
    assert out.stderr == "MemOrch audit failed; please revise."


def _command_of(group: list[dict]) -> str:
    return str(group[0]["hooks"][0]["command"])


def test_install_snippet_is_valid_pretty_json(hook: ClaudeHook) -> None:
    snippet = hook.install_snippet()
    data = json.loads(snippet)
    assert "\n  " in snippet
    assert data["autoMemoryEnabled"] is False
    hooks = data["hooks"]
    assert _command_of(hooks["UserPromptSubmit"]) == "memorch hook pre --harness claude"
    assert _command_of(hooks["Stop"]) == "memorch hook post --harness claude"


def test_install_snippet_custom_bin(hook: ClaudeHook) -> None:
    data = json.loads(hook.install_snippet("/opt/memorch/bin/memorch"))
    assert (
        _command_of(data["hooks"]["UserPromptSubmit"])
        == "/opt/memorch/bin/memorch hook pre --harness claude"
    )
    assert (
        _command_of(data["hooks"]["Stop"]) == "/opt/memorch/bin/memorch hook post --harness claude"
    )
