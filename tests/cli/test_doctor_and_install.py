import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from memorch.cli.app import app
from memorch.llm.opencode_http import OpencodeHttpClient
from tests.cli.cli_fixtures import _write_config, runner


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
    (memory_dir / "a.md").write_text("a\n", encoding="utf-8")
    (memory_dir / "b.md").write_text("b\n", encoding="utf-8")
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


def test_doctor_auto_ok_when_opencode_found_but_not_reachable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = _write_config(tmp_path, llm_backend="auto")
    monkeypatch.setattr(shutil, "which", lambda cmd: "/fake/bin/opencode")
    monkeypatch.setattr(OpencodeHttpClient, "is_reachable", _reachable_false)

    result = runner.invoke(app, ["doctor", "--config", str(config)])

    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["ok"] is True
    assert data["opencode_found"] is True
    assert data["opencode_reachable"] is False
    assert data["backend_check"]["backend"] == "auto"
    assert data["backend_check"]["opencode_found"] is True
    assert data["backend_check"]["opencode_reachable"] is False
    for key in (
        "opencode_found",
        "opencode_path",
        "opencode_reachable",
        "opencode",
        "llm",
        "engine",
        "memory_dirs",
        "state_dir",
        "store",
    ):
        assert key in data


def test_doctor_opencode_http_not_ok_when_unreachable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = _write_config(tmp_path, llm_backend="opencode_http")
    monkeypatch.setattr(shutil, "which", lambda cmd: "/fake/bin/opencode")
    monkeypatch.setattr(OpencodeHttpClient, "is_reachable", _reachable_false)

    result = runner.invoke(app, ["doctor", "--config", str(config)])

    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["ok"] is False
    assert data["opencode_found"] is True
    assert data["opencode_reachable"] is False
    assert data["backend_check"]["backend"] == "opencode_http"


def test_doctor_opencode_cli_ok_when_found_but_not_reachable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = _write_config(tmp_path, llm_backend="opencode_cli")
    monkeypatch.setattr(shutil, "which", lambda cmd: "/fake/bin/opencode")
    monkeypatch.setattr(OpencodeHttpClient, "is_reachable", _reachable_false)

    result = runner.invoke(app, ["doctor", "--config", str(config)])

    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["ok"] is True
    assert data["backend_check"]["backend"] == "opencode_cli"
    assert data["backend_check"]["opencode_found"] is True


@pytest.mark.parametrize(
    ("claude_path", "expected_ok"),
    [("/fake/bin/claude", True), (None, False)],
)
def test_doctor_claude_cli_checks_claude_binary_and_skips_probe(
    claude_path: str | None,
    expected_ok: bool,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = _write_config(tmp_path, llm_backend="claude_cli")
    monkeypatch.setattr(
        shutil,
        "which",
        lambda cmd: claude_path if cmd == "claude" else "/fake/bin/opencode",
    )
    probe_calls: list[Any] = []

    async def recording_reachable(*args: Any, **kwargs: Any) -> bool:
        probe_calls.append(args)
        return True

    monkeypatch.setattr(OpencodeHttpClient, "is_reachable", recording_reachable)

    result = runner.invoke(app, ["doctor", "--config", str(config)])

    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["ok"] is expected_ok
    assert data["backend_check"] == {
        "backend": "claude_cli",
        "claude_found": claude_path is not None,
        "claude_path": claude_path,
    }
    assert probe_calls == []
    assert data["llm"]["backend"] == "claude_cli"
    assert data["opencode_found"] is True


def test_doctor_openai_compat_ok_with_key_and_never_prints_secret(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = _write_config(tmp_path, llm_backend="openai_compat")
    monkeypatch.setattr(shutil, "which", lambda cmd: "/fake/bin/opencode")
    probe_calls: list[Any] = []

    async def recording_reachable(*args: Any, **kwargs: Any) -> bool:
        probe_calls.append(args)
        return True

    monkeypatch.setattr(OpencodeHttpClient, "is_reachable", recording_reachable)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret-openai-value")

    result = runner.invoke(app, ["doctor", "--config", str(config)])

    assert result.exit_code == 0, result.output
    assert "sk-test-secret-openai-value" not in result.stdout
    data = json.loads(result.stdout)
    assert data["ok"] is True
    assert data["backend_check"] == {
        "backend": "openai_compat",
        "api_key_env": "OPENAI_API_KEY",
        "api_key_set": True,
        "base_url": "https://api.openai.com/v1",
    }
    assert probe_calls == []


def test_doctor_openai_compat_not_ok_without_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = _write_config(tmp_path, llm_backend="openai_compat")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(shutil, "which", lambda cmd: "/fake/bin/opencode")
    monkeypatch.setattr(OpencodeHttpClient, "is_reachable", _reachable_true)

    result = runner.invoke(app, ["doctor", "--config", str(config)])

    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["ok"] is False
    assert data["backend_check"]["backend"] == "openai_compat"
    assert data["backend_check"]["api_key_env"] == "OPENAI_API_KEY"
    assert data["backend_check"]["api_key_set"] is False
    assert data["backend_check"]["base_url"] == "https://api.openai.com/v1"


def test_doctor_openai_compat_custom_key_env_base_url_and_none_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    secret = "custom-secret-value-must-not-appear"
    config = _write_config(
        tmp_path,
        llm_backend="openai_compat",
        llm_api_key_env="MY_CUSTOM_KEY",
        llm_base_url="https://openrouter.example/v1",
    )
    monkeypatch.setattr(shutil, "which", lambda cmd: None)
    monkeypatch.setenv("MY_CUSTOM_KEY", secret)

    result = runner.invoke(app, ["doctor", "--config", str(config)])

    assert result.exit_code == 0, result.output
    assert secret not in result.stdout
    data = json.loads(result.stdout)
    assert data["ok"] is True
    assert data["backend_check"]["api_key_env"] == "MY_CUSTOM_KEY"
    assert data["backend_check"]["api_key_set"] is True
    assert data["backend_check"]["base_url"] == "https://openrouter.example/v1"

    config_none = _write_config(tmp_path, llm_backend="openai_compat", llm_api_key_env="NONE")
    result_none = runner.invoke(app, ["doctor", "--config", str(config_none)])
    assert result_none.exit_code == 0, result_none.output
    data_none = json.loads(result_none.stdout)
    assert data_none["ok"] is True
    assert data_none["backend_check"]["api_key_set"] is True


def test_doctor_anthropic_ok_with_key_and_never_prints_secret(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = _write_config(tmp_path, llm_backend="anthropic")
    monkeypatch.setattr(shutil, "which", lambda cmd: "/fake/bin/opencode")
    probe_calls: list[Any] = []

    async def recording_reachable(*args: Any, **kwargs: Any) -> bool:
        probe_calls.append(args)
        return True

    monkeypatch.setattr(OpencodeHttpClient, "is_reachable", recording_reachable)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-secret-value")

    result = runner.invoke(app, ["doctor", "--config", str(config)])

    assert result.exit_code == 0, result.output
    assert "sk-ant-test-secret-value" not in result.stdout
    data = json.loads(result.stdout)
    assert data["ok"] is True
    assert data["backend_check"] == {
        "backend": "anthropic",
        "api_key_env": "ANTHROPIC_API_KEY",
        "api_key_set": True,
        "base_url": "https://api.anthropic.com",
    }
    assert probe_calls == []


def test_doctor_anthropic_not_ok_without_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = _write_config(tmp_path, llm_backend="anthropic")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(shutil, "which", lambda cmd: None)
    monkeypatch.setattr(OpencodeHttpClient, "is_reachable", _reachable_true)

    result = runner.invoke(app, ["doctor", "--config", str(config)])

    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["ok"] is False
    assert data["backend_check"]["api_key_env"] == "ANTHROPIC_API_KEY"
    assert data["backend_check"]["api_key_set"] is False
    assert data["backend_check"]["base_url"] == "https://api.anthropic.com"
