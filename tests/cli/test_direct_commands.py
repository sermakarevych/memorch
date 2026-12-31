import json
from pathlib import Path
from typing import Any

import pytest

import memorch.cli.app as cli_app
from memorch.cli.app import app
from memorch.contract import Memory
from memorch.llm.client import LlmCall
from tests.cli.cli_fixtures import (
    ACTIVE_CONTENT,
    FAILED_AUDIT_REPLY,
    PASSED_AUDIT_REPLY,
    PLAN_REPLY,
    SHADOW_CONTENT,
    UNUSED_CONTENT,
    _patch_factories,
    _seeded_state,
    _write_config,
    runner,
)
from tests.fakes import FakeLlmClient, FakeMemoryStore, InMemoryStateStore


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


def test_direct_pre_backend_and_model_override(
    fake_llm: FakeLlmClient,
    fake_store: FakeMemoryStore,
    state_store: InMemoryStateStore,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_factories(monkeypatch, fake_llm, fake_store, state_store)
    captured: dict[str, Any] = {}

    def capturing_make_llm(settings: Any) -> FakeLlmClient:
        captured["make_llm_settings"] = settings
        return fake_llm

    original_run_pre = cli_app.run_pre

    async def capturing_run_pre(
        *,
        hook_input: Any,
        store: Any,
        llm: Any,
        state_store: Any,
        settings: Any,
    ) -> Any:
        captured["run_pre_settings"] = settings
        return await original_run_pre(
            hook_input=hook_input,
            store=store,
            llm=llm,
            state_store=state_store,
            settings=settings,
        )

    monkeypatch.setattr(cli_app, "_make_llm", capturing_make_llm)
    monkeypatch.setattr(cli_app, "run_pre", capturing_run_pre)
    fake_llm.push(dict(PLAN_REPLY))
    config = _write_config(tmp_path)

    result = runner.invoke(
        app,
        [
            "pre",
            "hello prompt",
            "--session",
            "s1",
            "--backend",
            "claude_cli",
            "--model",
            "haiku",
            "--config",
            str(config),
        ],
    )

    assert result.exit_code == 0, result.output
    assert captured["make_llm_settings"].llm.backend == "claude_cli"
    assert captured["make_llm_settings"].llm.model == "haiku"
    assert captured["run_pre_settings"].llm.backend == "claude_cli"
    assert captured["run_pre_settings"].llm.model == "haiku"


def test_direct_post_backend_and_model_override(
    sample_memories: list[Memory],
    fake_llm: FakeLlmClient,
    fake_store: FakeMemoryStore,
    state_store: InMemoryStateStore,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_factories(monkeypatch, fake_llm, fake_store, state_store)
    state_store.save(_seeded_state(sample_memories))
    captured: dict[str, Any] = {}

    def capturing_make_llm(settings: Any) -> FakeLlmClient:
        captured["make_llm_settings"] = settings
        return fake_llm

    original_run_post = cli_app.run_post

    async def capturing_run_post(
        *,
        post_input: Any,
        llm: Any,
        state_store: Any,
        settings: Any,
    ) -> Any:
        captured["run_post_settings"] = settings
        return await original_run_post(
            post_input=post_input,
            llm=llm,
            state_store=state_store,
            settings=settings,
        )

    monkeypatch.setattr(cli_app, "_make_llm", capturing_make_llm)
    monkeypatch.setattr(cli_app, "run_post", capturing_run_post)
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
            "--backend",
            "openai_compat",
            "--model",
            "gpt-4o-mini",
            "--config",
            str(config),
        ],
    )

    assert result.exit_code == 0, result.output
    assert captured["make_llm_settings"].llm.backend == "openai_compat"
    assert captured["make_llm_settings"].llm.model == "gpt-4o-mini"
    assert captured["run_post_settings"].llm.backend == "openai_compat"
    assert captured["run_post_settings"].llm.model == "gpt-4o-mini"
