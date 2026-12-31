"""Tests for the Antigravity (agy) harness adapter."""

import json
from pathlib import Path

import pytest

from memorch.contract import AuditDecision
from memorch.harnesses.agy import AgyHook
from memorch.harnesses.base import HarnessHook

BYPASS_VALUES = ["1", "true", "yes", "on", " TRUE ", "Yes"]


@pytest.fixture
def hook() -> AgyHook:
    return AgyHook()


def test_is_harness_hook_with_name(hook: AgyHook) -> None:
    assert isinstance(hook, HarnessHook)
    assert hook.name == "agy"


def test_parse_pre_camel_case_basic(hook: AgyHook) -> None:
    payload = {
        "conversationId": "conv-1",
        "lastUserInput": "write the code",
        "cwd": "/tmp/proj",
        "invocationNum": 0,
    }
    result = hook.parse_pre(payload, {})
    assert result is not None
    assert result.harness == "agy"
    assert result.session_id == "conv-1"
    assert result.prompt == "write the code"
    assert result.cwd == "/tmp/proj"
    assert result.raw == payload


def test_parse_pre_missing_invocation_num_defaults_to_zero(hook: AgyHook) -> None:
    result = hook.parse_pre({"conversationId": "c1", "lastUserInput": "hi"}, {})
    assert result is not None
    assert result.session_id == "c1"


def test_parse_pre_default_session(hook: AgyHook) -> None:
    result = hook.parse_pre({"lastUserInput": "hi", "invocationNum": 0}, {})
    assert result is not None
    assert result.session_id == "default"


@pytest.mark.parametrize("num", [1, 2, 10])
def test_parse_pre_invocation_num_nonzero_skips(hook: AgyHook, num: int) -> None:
    payload = {"conversationId": "c1", "lastUserInput": "hi", "invocationNum": num}
    assert hook.parse_pre(payload, {}) is None


@pytest.mark.parametrize("prompt", ["", "   "])
def test_parse_pre_empty_prompt_returns_none(hook: AgyHook, prompt: str) -> None:
    payload = {"conversationId": "c1", "lastUserInput": prompt, "invocationNum": 0}
    assert hook.parse_pre(payload, {}) is None


@pytest.mark.parametrize("value", BYPASS_VALUES)
def test_parse_pre_bypass_env_guard(hook: AgyHook, value: str) -> None:
    payload = {"conversationId": "c1", "lastUserInput": "hi", "invocationNum": 0}
    assert hook.parse_pre(payload, {"MEMORCH_BYPASS": value}) is None


@pytest.mark.parametrize("value", BYPASS_VALUES)
def test_parse_post_bypass_env_guard(hook: AgyHook, value: str) -> None:
    payload = {"conversationId": "c1", "lastAssistantMessage": "done"}
    assert hook.parse_post(payload, {"MEMORCH_BYPASS": value}) is None


def test_format_pre_empty_context_is_noop_json(hook: AgyHook) -> None:
    for block in ["", "   "]:
        out = hook.format_pre(block)
        assert out.stdout == "{}"
        assert json.loads(out.stdout) == {}
        assert out.exit_code == 0


def test_format_pre_inject_steps_strict_camel_case(hook: AgyHook) -> None:
    out = hook.format_pre("ctx block")
    assert out.exit_code == 0
    assert json.loads(out.stdout) == {
        "injectSteps": [{"systemMessage": {"systemMessage": "ctx block"}}]
    }
    assert "inject_steps" not in out.stdout
    assert "system_message" not in out.stdout


def test_parse_post_with_last_assistant_message(hook: AgyHook) -> None:
    payload = {
        "conversationId": "conv-9",
        "lastUserInput": "do it",
        "cwd": "/tmp/proj",
        "continuationActive": False,
        "lastAssistantMessage": "finished",
    }
    result = hook.parse_post(payload, {})
    assert result is not None
    assert result.harness == "agy"
    assert result.session_id == "conv-9"
    assert result.assistant_message == "finished"
    assert result.prompt == "do it"
    assert result.cwd == "/tmp/proj"


def test_parse_post_continuation_active_skips(hook: AgyHook) -> None:
    payload = {
        "conversationId": "c1",
        "lastAssistantMessage": "finished",
        "continuationActive": True,
    }
    assert hook.parse_post(payload, {}) is None


def test_parse_post_no_assistant_text_returns_none(hook: AgyHook) -> None:
    assert hook.parse_post({"conversationId": "c1"}, {}) is None
    payload = {"conversationId": "c1", "lastAssistantMessage": "  "}
    assert hook.parse_post(payload, {}) is None


def _write_jsonl(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_parse_post_reads_last_assistant_from_transcript(hook: AgyHook, tmp_path: Path) -> None:
    transcript = _write_jsonl(
        tmp_path / "transcript.jsonl",
        [
            json.dumps({"role": "user", "content": "a question"}),
            json.dumps({"type": "PLANNER_RESPONSE", "content": "earlier answer"}),
            json.dumps({"role": "assistant", "content": "latest answer"}),
            json.dumps({"type": "TOOL_RESULT", "content": "ignore me"}),
            "this is not json",
            json.dumps({"role": "assistant", "content": ""}),
            "",
        ],
    )
    payload = {
        "conversationId": "c1",
        "lastUserInput": "a question",
        "transcriptPath": str(transcript),
        "lastAssistantMessage": "",
    }
    result = hook.parse_post(payload, {})
    assert result is not None
    assert result.assistant_message == "latest answer"


def test_parse_post_reads_planner_response_from_transcript(hook: AgyHook, tmp_path: Path) -> None:
    transcript = _write_jsonl(
        tmp_path / "transcript.jsonl",
        [
            json.dumps({"role": "assistant", "content": "old"}),
            json.dumps({"type": "PLANNER_RESPONSE", "content": "planner final"}),
        ],
    )
    payload = {"conversationId": "c1", "transcriptPath": str(transcript)}
    result = hook.parse_post(payload, {})
    assert result is not None
    assert result.assistant_message == "planner final"


def test_parse_post_direct_message_takes_precedence_over_transcript(
    hook: AgyHook, tmp_path: Path
) -> None:
    transcript = _write_jsonl(
        tmp_path / "transcript.jsonl",
        [json.dumps({"role": "assistant", "content": "from transcript"})],
    )
    payload = {
        "conversationId": "c1",
        "transcriptPath": str(transcript),
        "lastAssistantMessage": "direct",
    }
    result = hook.parse_post(payload, {})
    assert result is not None
    assert result.assistant_message == "direct"


def test_parse_post_missing_transcript_file_returns_none(hook: AgyHook, tmp_path: Path) -> None:
    payload = {
        "conversationId": "c1",
        "transcriptPath": str(tmp_path / "does-not-exist.jsonl"),
    }
    assert hook.parse_post(payload, {}) is None


def test_parse_post_transcript_without_assistant_returns_none(
    hook: AgyHook, tmp_path: Path
) -> None:
    transcript = _write_jsonl(
        tmp_path / "transcript.jsonl",
        [
            json.dumps({"role": "user", "content": "q"}),
            json.dumps({"type": "TOOL_RESULT", "content": "tool output"}),
        ],
    )
    payload = {"conversationId": "c1", "transcriptPath": str(transcript)}
    assert hook.parse_post(payload, {}) is None


def test_format_post_passed(hook: AgyHook) -> None:
    out = hook.format_post(AuditDecision(passed=True))
    assert out.stdout == "{}"
    assert out.exit_code == 0


def test_format_post_failed_continue_with_feedback(hook: AgyHook) -> None:
    out = hook.format_post(AuditDecision(passed=False, feedback="fix tone"))
    assert out.exit_code == 0
    assert json.loads(out.stdout) == {"decision": "continue", "reason": "fix tone"}


def test_format_post_failed_default_reason(hook: AgyHook) -> None:
    out = hook.format_post(AuditDecision(passed=False))
    assert out.exit_code == 0
    assert json.loads(out.stdout) == {
        "decision": "continue",
        "reason": "MemOrch audit failed; please revise.",
    }


def test_install_snippet_is_valid_pretty_json(hook: AgyHook) -> None:
    snippet = hook.install_snippet()
    data = json.loads(snippet)
    assert "\n  " in snippet
    entry = data["memorch"]
    assert entry["PreInvocation"][0]["command"] == "memorch hook pre --harness agy"
    assert entry["Stop"][0]["command"] == "memorch hook post --harness agy"


def test_install_snippet_custom_bin(hook: AgyHook) -> None:
    data = json.loads(hook.install_snippet("/usr/local/bin/memorch"))
    assert (
        data["memorch"]["PreInvocation"][0]["command"]
        == "/usr/local/bin/memorch hook pre --harness agy"
    )
    assert data["memorch"]["Stop"][0]["command"] == "/usr/local/bin/memorch hook post --harness agy"
