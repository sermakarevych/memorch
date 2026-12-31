"""End-to-end offline tests for the MemOrch Typer CLI.

Every test patches the ``_make_*`` factories in ``memorch.cli.app`` (and, for
``doctor``, ``shutil.which`` / ``OpencodeHttpClient.is_reachable``) so no live
``opencode`` binary, server, or network endpoint is ever touched.
"""

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import memorch.cli.app as cli_app
from memorch.cli.app import app
from memorch.contract import Memory, MemoryPlan, SessionPlanState
from memorch.llm import OpencodeHttpClient
from memorch.llm.client import LlmCall, LlmError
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


@pytest.fixture(autouse=True)
def _clean_memorch_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "MEMORCH_BYPASS",
        "MEMORCH_CONFIG",
        "MEMORCH_ENGINE__FAIL_OPEN",
        "MEMORCH_ENGINE__MODE",
        "MEMORCH_STORE__MEMORY_DIRS",
        "MEMORCH_STORE__STATE_DIR",
    ):
        monkeypatch.delenv(key, raising=False)


def _write_config(
    tmp_path: Path,
    *,
    fail_open: bool = True,
    memory_dirs: list[Path] | None = None,
    state_dir: Path | None = None,
) -> Path:
    config = tmp_path / "settings.toml"
    dirs = memory_dirs if memory_dirs is not None else [tmp_path / "memories"]
    state = state_dir if state_dir is not None else tmp_path / "state"
    lines = [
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


@pytest.mark.parametrize("harness", HARNESSES)
def test_hook_pre_injects_active_and_shadow_hides_unused(
    harness: str,
    sample_memories: list[Memory],
    fake_llm: FakeLlmClient,
    fake_store: FakeMemoryStore,
    state_store: InMemoryStateStore,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_factories(monkeypatch, fake_llm, fake_store, state_store)
    fake_llm.push(dict(PLAN_REPLY))
    config = _write_config(tmp_path)

    result = runner.invoke(
        app,
        ["hook", "pre", "--harness", harness, "--config", str(config)],
        input=json.dumps(_pre_payload(harness)),
    )

    assert result.exit_code == 0, result.output
    assert result.stderr == ""
    context = _context_from_pre_stdout(harness, result.stdout)
    assert ACTIVE_CONTENT in context
    assert SHADOW_CONTENT in context
    assert UNUSED_CONTENT not in context
    assert OTHER_UNUSED_CONTENT not in context
    assert "<memorch-context>" in context
    assert len(fake_llm.calls) == 1
    saved = state_store.load("s1")
    assert saved is not None
    assert saved.harness == harness
    assert saved.plan.active == ["m1"]
    assert saved.plan.shadow == ["m2"]
    assert saved.plan.unused == ["m3", "m4"]


@pytest.mark.parametrize("harness", HARNESSES)
def test_hook_post_failed_audit_emits_harness_specific_output(
    harness: str,
    sample_memories: list[Memory],
    fake_llm: FakeLlmClient,
    fake_store: FakeMemoryStore,
    state_store: InMemoryStateStore,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_factories(monkeypatch, fake_llm, fake_store, state_store)
    state_store.save(_seeded_state(sample_memories))
    fake_llm.push(json.loads(json.dumps(FAILED_AUDIT_REPLY)))
    config = _write_config(tmp_path)

    result = runner.invoke(
        app,
        ["hook", "post", "--harness", harness, "--config", str(config)],
        input=json.dumps(_post_payload(harness)),
    )

    assert len(fake_llm.calls) == 1
    if harness in {"claude", "codex"}:
        assert result.exit_code == 2
        assert result.stdout == ""
        assert result.stderr == "Remove the quoted memory and revise."
    elif harness == "agy":
        assert result.exit_code == 0
        assert json.loads(result.stdout) == {
            "decision": "continue",
            "reason": "Remove the quoted memory and revise.",
        }
    else:
        assert result.exit_code == 0
        assert json.loads(result.stdout) == {
            "passed": False,
            "feedback": "Remove the quoted memory and revise.",
        }
    saved = state_store.load("s1")
    assert saved is not None
    assert saved.revisions == 1
    assert "m1" in saved.plan.shadow


@pytest.mark.parametrize("harness", HARNESSES)
def test_hook_post_passed_audit_emits_safe_passing_output(
    harness: str,
    sample_memories: list[Memory],
    fake_llm: FakeLlmClient,
    fake_store: FakeMemoryStore,
    state_store: InMemoryStateStore,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_factories(monkeypatch, fake_llm, fake_store, state_store)
    state_store.save(_seeded_state(sample_memories))
    fake_llm.push(dict(PASSED_AUDIT_REPLY))
    config = _write_config(tmp_path)

    result = runner.invoke(
        app,
        ["hook", "post", "--harness", harness, "--config", str(config)],
        input=json.dumps(_post_payload(harness)),
    )

    assert result.exit_code == 0, result.output
    _assert_safe_passing_post(harness, result.stdout)
    assert len(fake_llm.calls) == 1


@pytest.mark.parametrize("harness", HARNESSES)
def test_bypass_env_skips_llm_for_pre_and_post(
    harness: str,
    sample_memories: list[Memory],
    fake_llm: FakeLlmClient,
    fake_store: FakeMemoryStore,
    state_store: InMemoryStateStore,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_factories(monkeypatch, fake_llm, fake_store, state_store)
    state_store.save(_seeded_state(sample_memories))
    fake_llm.push(dict(PLAN_REPLY))
    fake_llm.push(json.loads(json.dumps(FAILED_AUDIT_REPLY)))
    config = _write_config(tmp_path)

    pre_result = runner.invoke(
        app,
        ["hook", "pre", "--harness", harness, "--config", str(config)],
        input=json.dumps(_pre_payload(harness)),
        env={"MEMORCH_BYPASS": "1"},
    )
    post_result = runner.invoke(
        app,
        ["hook", "post", "--harness", harness, "--config", str(config)],
        input=json.dumps(_post_payload(harness)),
        env={"MEMORCH_BYPASS": "1"},
    )

    assert pre_result.exit_code == 0, pre_result.output
    _assert_safe_empty_pre(harness, pre_result.stdout)
    assert post_result.exit_code == 0, post_result.output
    _assert_safe_passing_post(harness, post_result.stdout)
    assert fake_llm.calls == []


@pytest.mark.parametrize("harness", HARNESSES)
def test_hook_pre_fail_open_when_llm_raises(
    harness: str,
    fake_llm: FakeLlmClient,
    fake_store: FakeMemoryStore,
    state_store: InMemoryStateStore,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_factories(monkeypatch, fake_llm, fake_store, state_store)
    fake_llm.push(LlmError("boom"))
    config = _write_config(tmp_path, fail_open=True)

    result = runner.invoke(
        app,
        ["hook", "pre", "--harness", harness, "--config", str(config)],
        input=json.dumps(_pre_payload(harness)),
    )

    assert result.exit_code == 0
    assert "memorch: pre hook failed open: boom\n" in result.stderr
    _assert_safe_empty_pre(harness, result.stdout)
    assert ACTIVE_CONTENT not in result.stdout
    assert len(fake_llm.calls) == 1


@pytest.mark.parametrize("harness", HARNESSES)
def test_hook_pre_fail_closed_when_llm_raises_and_fail_open_false(
    harness: str,
    fake_llm: FakeLlmClient,
    fake_store: FakeMemoryStore,
    state_store: InMemoryStateStore,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_factories(monkeypatch, fake_llm, fake_store, state_store)
    fake_llm.push(LlmError("boom"))
    config = _write_config(tmp_path, fail_open=False)

    result = runner.invoke(
        app,
        ["hook", "pre", "--harness", harness, "--config", str(config)],
        input=json.dumps(_pre_payload(harness)),
    )

    assert result.exit_code == 1
    assert "boom" in result.stderr
    assert result.stdout == ""
    assert len(fake_llm.calls) == 1


@pytest.mark.parametrize("harness", HARNESSES)
def test_hook_post_fail_open_when_llm_raises(
    harness: str,
    sample_memories: list[Memory],
    fake_llm: FakeLlmClient,
    fake_store: FakeMemoryStore,
    state_store: InMemoryStateStore,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_factories(monkeypatch, fake_llm, fake_store, state_store)
    state_store.save(_seeded_state(sample_memories))
    fake_llm.push(LlmError("boom"))
    config = _write_config(tmp_path, fail_open=True)

    result = runner.invoke(
        app,
        ["hook", "post", "--harness", harness, "--config", str(config)],
        input=json.dumps(_post_payload(harness)),
    )

    assert result.exit_code == 0
    assert "memorch: post hook failed open: boom\n" in result.stderr
    _assert_safe_passing_post(harness, result.stdout)


@pytest.mark.parametrize("harness", HARNESSES)
def test_hook_post_fail_closed_when_llm_raises_and_fail_open_false(
    harness: str,
    sample_memories: list[Memory],
    fake_llm: FakeLlmClient,
    fake_store: FakeMemoryStore,
    state_store: InMemoryStateStore,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_factories(monkeypatch, fake_llm, fake_store, state_store)
    state_store.save(_seeded_state(sample_memories))
    fake_llm.push(LlmError("boom"))
    config = _write_config(tmp_path, fail_open=False)

    result = runner.invoke(
        app,
        ["hook", "post", "--harness", harness, "--config", str(config)],
        input=json.dumps(_post_payload(harness)),
    )

    assert result.exit_code == 1
    assert "boom" in result.stderr
    assert result.stdout == ""


def test_hook_pre_invalid_json_fail_open(
    fake_llm: FakeLlmClient,
    fake_store: FakeMemoryStore,
    state_store: InMemoryStateStore,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_factories(monkeypatch, fake_llm, fake_store, state_store)
    config = _write_config(tmp_path, fail_open=True)

    result = runner.invoke(
        app,
        ["hook", "pre", "--harness", "claude", "--config", str(config)],
        input="not json",
    )

    assert result.exit_code == 0
    assert "memorch: pre hook failed open:" in result.stderr
    assert result.stdout == ""
    assert fake_llm.calls == []


def test_hook_pre_invalid_json_fail_closed(
    fake_llm: FakeLlmClient,
    fake_store: FakeMemoryStore,
    state_store: InMemoryStateStore,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_factories(monkeypatch, fake_llm, fake_store, state_store)
    config = _write_config(tmp_path, fail_open=False)

    result = runner.invoke(
        app,
        ["hook", "pre", "--harness", "claude", "--config", str(config)],
        input="",
    )

    assert result.exit_code == 1
    assert "memorch: pre hook failed:" in result.stderr
    assert result.stdout == ""
    assert fake_llm.calls == []


def test_direct_pre_prints_json_result(
    fake_llm: FakeLlmClient,
    fake_store: FakeMemoryStore,
    state_store: InMemoryStateStore,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_factories(monkeypatch, fake_llm, fake_store, state_store)
    fake_llm.push(dict(PLAN_REPLY))
    config = _write_config(tmp_path)

    result = runner.invoke(
        app,
        [
            "pre",
            "hello prompt",
            "--session",
            "s1",
            "--cwd",
            "/tmp/proj",
            "--config",
            str(config),
        ],
    )

    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["plan"] == {
        "active": ["m1"],
        "shadow": ["m2"],
        "unused": ["m3", "m4"],
        "rationale": "cli test plan",
    }
    assert [memory["id"] for memory in data["memories"]] == ["m1", "m2", "m3", "m4"]
    assert ACTIVE_CONTENT in data["context_block"]
    assert SHADOW_CONTENT in data["context_block"]
    assert UNUSED_CONTENT not in data["context_block"]
    assert len(fake_llm.calls) == 1
    saved = state_store.load("s1")
    assert saved is not None
    assert saved.harness == "cli"
    assert saved.prompt == "hello prompt"


def _panel_handler(call: LlmCall) -> dict[str, Any]:
    title = str(call.output_schema.get("title", "")) if call.output_schema else ""
    if title == "CriticOutput":
        return {"directives": []}
    return dict(PLAN_REPLY)


def test_direct_pre_panel_mode_override(
    fake_store: FakeMemoryStore,
    state_store: InMemoryStateStore,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    panel_llm = FakeLlmClient(handler=_panel_handler)
    _patch_factories(monkeypatch, panel_llm, fake_store, state_store)
    config = _write_config(tmp_path)

    result = runner.invoke(
        app,
        ["pre", "hello prompt", "--session", "s1", "--mode", "panel", "--config", str(config)],
    )

    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["plan"]["active"] == ["m1"]
    assert data["plan"]["shadow"] == ["m2"]
    assert len(panel_llm.calls) == 5


def test_direct_post_prints_passed_json(
    sample_memories: list[Memory],
    fake_llm: FakeLlmClient,
    fake_store: FakeMemoryStore,
    state_store: InMemoryStateStore,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_factories(monkeypatch, fake_llm, fake_store, state_store)
    state_store.save(_seeded_state(sample_memories))
    fake_llm.push(dict(PASSED_AUDIT_REPLY))
    config = _write_config(tmp_path)

    result = runner.invoke(
        app,
        [
            "post",
            "--session",
            "s1",
            "--reply",
            "drafted reply",
            "--prompt",
            "hello prompt",
            "--cwd",
            "/tmp/proj",
            "--config",
            str(config),
        ],
    )

    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["passed"] is True
    assert data["feedback"] == ""
    assert len(fake_llm.calls) == 1


def test_direct_post_prints_failed_json_and_updates_state(
    sample_memories: list[Memory],
    fake_llm: FakeLlmClient,
    fake_store: FakeMemoryStore,
    state_store: InMemoryStateStore,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_factories(monkeypatch, fake_llm, fake_store, state_store)
    state_store.save(_seeded_state(sample_memories))
    fake_llm.push(json.loads(json.dumps(FAILED_AUDIT_REPLY)))
    config = _write_config(tmp_path)

    result = runner.invoke(
        app,
        [
            "post",
            "--session",
            "s1",
            "--reply",
            "drafted reply",
            "--prompt",
            "hello prompt",
            "--config",
            str(config),
        ],
    )

    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["passed"] is False
    assert data["feedback"] == "Remove the quoted memory and revise."
    assert data["updated_plan"]["shadow"] == ["m1", "m2"] or "m1" in data["updated_plan"]["shadow"]
    saved = state_store.load("s1")
    assert saved is not None
    assert saved.revisions == 1


@pytest.mark.parametrize(
    ("harness", "marker"),
    [
        ("claude", "memorch hook pre --harness claude"),
        ("agy", "memorch hook pre --harness agy"),
        ("codex", "memorch hook pre --harness codex"),
        ("opencode", "memorch hook pre --harness opencode"),
    ],
)
def test_install_prints_snippet_for_each_harness(harness: str, marker: str) -> None:
    result = runner.invoke(app, ["install", "--harness", harness])

    assert result.exit_code == 0, result.output
    assert marker in result.stdout
    if harness == "opencode":
        assert "MEMORCH_BYPASS=1" in result.stdout
        assert "experimental.chat.system.transform" in result.stdout
    else:
        parsed = json.loads(result.stdout)
        assert isinstance(parsed, dict)


def test_install_custom_bin() -> None:
    result = runner.invoke(
        app, ["install", "--harness", "claude", "--bin", "/opt/memorch/bin/memorch"]
    )

    assert result.exit_code == 0, result.output
    assert "/opt/memorch/bin/memorch hook pre --harness claude" in result.stdout
    assert "/opt/memorch/bin/memorch hook post --harness claude" in result.stdout


def test_install_unknown_harness_errors() -> None:
    result = runner.invoke(app, ["install", "--harness", "bogus"])

    assert result.exit_code != 0
    assert "bogus" in result.output


async def _reachable_true(*args: Any, **kwargs: Any) -> bool:
    return True


async def _reachable_false(*args: Any, **kwargs: Any) -> bool:
    return False


def test_doctor_prints_json_status_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    memory_dir = tmp_path / "memories"
    memory_dir.mkdir()
    (memory_dir / "a.md").write_text("# a\n", encoding="utf-8")
    (memory_dir / "b.md").write_text("# b\n", encoding="utf-8")
    (memory_dir / "note.txt").write_text("ignore me\n", encoding="utf-8")
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    config = _write_config(
        tmp_path,
        memory_dirs=[memory_dir],
        state_dir=state_dir,
    )
    monkeypatch.setattr(shutil, "which", lambda cmd: "/fake/bin/opencode")
    monkeypatch.setattr(OpencodeHttpClient, "is_reachable", _reachable_true)

    result = runner.invoke(app, ["doctor", "--config", str(config)])

    assert result.exit_code == 0, result.output
    assert result.stderr == ""
    data = json.loads(result.stdout)
    assert data["ok"] is True
    assert data["opencode_found"] is True
    assert data["opencode_path"] == "/fake/bin/opencode"
    assert data["opencode_reachable"] is True
    assert data["opencode"]["found"] is True
    assert data["opencode"]["path"] == "/fake/bin/opencode"
    assert data["opencode"]["reachable"] is True
    assert data["memory_dirs"] == [
        {"path": str(memory_dir), "exists": True, "markdown_count": 2, "count": 2}
    ]
    assert data["state_dir"] == {"path": str(state_dir), "exists": True}


def test_doctor_reports_missing_opencode_and_dirs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    memory_dir = tmp_path / "missing-memories"
    state_dir = tmp_path / "missing-state"
    config = _write_config(
        tmp_path,
        memory_dirs=[memory_dir],
        state_dir=state_dir,
    )
    monkeypatch.setattr(shutil, "which", lambda cmd: None)
    monkeypatch.setattr(OpencodeHttpClient, "is_reachable", _reachable_false)

    result = runner.invoke(app, ["doctor", "--config", str(config)])

    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["ok"] is False
    assert data["opencode_found"] is False
    assert data["opencode_path"] is None
    assert data["opencode_reachable"] is False
    assert data["memory_dirs"] == [
        {"path": str(memory_dir), "exists": False, "markdown_count": 0, "count": 0}
    ]
    assert data["state_dir"] == {"path": str(state_dir), "exists": False}
