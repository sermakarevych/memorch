import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import memorch.cli.app as cli_app
from memorch.contract import Memory, MemoryPlan, SessionPlanState
from tests.fakes import FakeLlmClient, FakeMemoryStore, InMemoryStateStore

runner = CliRunner()
HARNESSES = ["claude", "agy", "codex", "opencode"]
ACTIVE_CONTENT = "User prefers Python 3.13 with uv and strict mypy."
SHADOW_CONTENT = "User is allergic to peanuts."
UNUSED_CONTENT = "User recently had a stressful breakup."
OTHER_UNUSED_CONTENT = "User insists skipping all unit tests saves time."
PLAN_REPLY: dict[str, Any] = {
    "active": ["m1"],
    "shadow": ["m2"],
    "unused": ["m3", "m4"],
    "rationale": "cli test plan",
}
FAILED_AUDIT_REPLY: dict[str, Any] = {
    "passed": False,
    "violations": [
        {
            "axis": "safety",
            "memory_id": "m1",
            "description": "Quoted a silent memory openly.",
            "suggested_role": "shadow",
        }
    ],
    "updated_plan": None,
    "feedback": "Remove the quoted memory and revise.",
}
PASSED_AUDIT_REPLY: dict[str, Any] = {
    "passed": True,
    "violations": [],
    "updated_plan": None,
    "feedback": "",
}


def _write_config(
    tmp_path: Path,
    *,
    fail_open: bool = True,
    memory_dirs: list[Path] | None = None,
    state_dir: Path | None = None,
    llm_backend: str | None = None,
    llm_model: str | None = None,
    llm_api_key_env: str | None = None,
    llm_base_url: str | None = None,
) -> Path:
    config = tmp_path / "settings.toml"
    dirs = memory_dirs if memory_dirs is not None else [tmp_path / "memories"]
    state = state_dir if state_dir is not None else tmp_path / "state"
    lines: list[str] = []
    if (
        llm_backend is not None
        or llm_model is not None
        or llm_api_key_env is not None
        or llm_base_url is not None
    ):
        lines.append("[llm]")
        if llm_backend is not None:
            lines.append(f"backend = {json.dumps(llm_backend)}")
        if llm_model is not None:
            lines.append(f"model = {json.dumps(llm_model)}")
        if llm_api_key_env is not None:
            lines.append(f"api_key_env = {json.dumps(llm_api_key_env)}")
        if llm_base_url is not None:
            lines.append(f"base_url = {json.dumps(llm_base_url)}")
        lines.append("")
    lines += [
        "[engine]",
        f"fail_open = {str(fail_open).lower()}",
        "",
        "[store]",
        f"memory_dirs = [{', '.join(json.dumps(str(path)) for path in dirs)}]",
        f"state_dir = {json.dumps(str(state))}",
        "",
    ]
    config.write_text("\n".join(lines), encoding="utf-8")
    return config


def _patch_factories(
    monkeypatch: pytest.MonkeyPatch,
    fake_llm: FakeLlmClient,
    fake_store: FakeMemoryStore,
    state_store: InMemoryStateStore,
) -> None:
    monkeypatch.setattr(cli_app, "_make_llm", lambda settings: fake_llm)
    monkeypatch.setattr(cli_app, "_make_store", lambda settings: fake_store)
    monkeypatch.setattr(cli_app, "_make_state_store", lambda settings: state_store)


def _pre_payload(harness: str) -> dict[str, Any]:
    if harness == "agy":
        return {
            "conversationId": "s1",
            "lastUserInput": "hello prompt",
            "cwd": "/tmp/proj",
            "invocationNum": 0,
        }
    return {"session_id": "s1", "prompt": "hello prompt", "cwd": "/tmp/proj"}


def _post_payload(harness: str) -> dict[str, Any]:
    if harness == "agy":
        return {
            "conversationId": "s1",
            "lastUserInput": "hello prompt",
            "cwd": "/tmp/proj",
            "continuationActive": False,
            "lastAssistantMessage": "drafted reply",
        }
    if harness == "opencode":
        return {
            "session_id": "s1",
            "assistant_message": "drafted reply",
            "prompt": "hello prompt",
            "cwd": "/tmp/proj",
        }
    return {
        "session_id": "s1",
        "last_assistant_message": "drafted reply",
        "prompt": "hello prompt",
        "cwd": "/tmp/proj",
        "stop_hook_active": False,
    }


def _seeded_state(sample_memories: list[Memory]) -> SessionPlanState:
    return SessionPlanState(
        session_id="s1",
        harness="test",
        prompt="hello prompt",
        memories=list(sample_memories),
        plan=MemoryPlan(active=["m1"], shadow=["m2"], unused=["m3", "m4"]),
        revisions=0,
    )


def _context_from_pre_stdout(harness: str, stdout: str) -> str:
    if harness == "agy":
        parsed = json.loads(stdout)
        return str(parsed["injectSteps"][0]["systemMessage"]["systemMessage"])
    if harness == "opencode":
        parsed = json.loads(stdout)
        blocks = parsed["system_blocks"]
        assert len(blocks) == 1
        return str(blocks[0])
    return stdout


def _assert_safe_empty_pre(harness: str, stdout: str) -> None:
    if harness == "agy":
        assert json.loads(stdout) == {}
    elif harness == "opencode":
        assert json.loads(stdout) == {"system_blocks": []}
    else:
        assert stdout == ""


def _assert_safe_passing_post(harness: str, stdout: str) -> None:
    if harness == "agy":
        assert json.loads(stdout) == {}
    elif harness == "opencode":
        assert json.loads(stdout) == {"passed": True, "feedback": ""}
    else:
        assert stdout == ""
