import json
from pathlib import Path

import pytest

from memorch.cli.app import app
from memorch.contract import Memory
from memorch.llm.client import LlmError
from tests.cli.cli_fixtures import (
    ACTIVE_CONTENT,
    FAILED_AUDIT_REPLY,
    HARNESSES,
    OTHER_UNUSED_CONTENT,
    PASSED_AUDIT_REPLY,
    PLAN_REPLY,
    SHADOW_CONTENT,
    UNUSED_CONTENT,
    _assert_safe_empty_pre,
    _assert_safe_passing_post,
    _context_from_pre_stdout,
    _patch_factories,
    _post_payload,
    _pre_payload,
    _seeded_state,
    _write_config,
    runner,
)
from tests.fakes import FakeLlmClient, FakeMemoryStore, InMemoryStateStore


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
