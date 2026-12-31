"""Tests for typed TOML + env settings loading."""

from pathlib import Path

from memorch.settings.load import load_settings


def test_load_shipped_defaults(tmp_path: Path) -> None:
    cfg = load_settings(config_path=tmp_path / "missing.toml", env={})
    assert cfg.llm.backend == "auto"
    assert cfg.llm.model == "opencode-go/muse-ember-1.1"
    assert cfg.engine.mode == "fast"
    assert cfg.engine.max_revisions == 1
    assert cfg.engine.fail_open is True
    assert cfg.store.backend == "markdown"


def test_load_toml_and_env_overrides(tmp_path: Path) -> None:
    toml_file = tmp_path / "settings.toml"
    toml_file.write_text(
        '[engine]\nmode = "panel"\nmax_revisions = 2\n[store]\nmemory_dirs = ["/tmp/a"]\n',
        encoding="utf-8",
    )
    env = {
        "MEMORCH_LLM__BACKEND": "opencode_http",
        "MEMORCH_ENGINE__FAIL_OPEN": "false",
        "MEMORCH_STORE__MEMORY_DIRS": "/tmp/x, /tmp/y",
    }
    cfg = load_settings(config_path=toml_file, env=env)
    assert cfg.llm.backend == "opencode_http"
    assert cfg.engine.mode == "panel"
    assert cfg.engine.max_revisions == 2
    assert cfg.engine.fail_open is False
    assert cfg.store.memory_dirs == ["/tmp/x", "/tmp/y"]
