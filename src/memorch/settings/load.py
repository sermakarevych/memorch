"""Load MemOrch settings from shipped defaults, optional user TOML, and env vars."""

import os
import tomllib
from pathlib import Path
from typing import Any

from memorch.settings.model import Settings

SHIPPED_TOML = Path(__file__).with_name("settings.toml")
DEFAULT_USER_CONFIG = Path("~/.config/memorch/settings.toml")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _coerce_env(raw: str, current: Any) -> Any:
    if isinstance(current, bool):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(current, int):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    if isinstance(current, list):
        return [item.strip() for item in raw.split(",") if item.strip()]
    return raw


def _apply_env(data: dict[str, Any], env: dict[str, str]) -> dict[str, Any]:
    """Apply `MEMORCH_<SECTION>__<KEY>` overrides."""
    result = {k: (dict(v) if isinstance(v, dict) else v) for k, v in data.items()}
    prefix = "MEMORCH_"
    for name, raw_value in env.items():
        if not name.startswith(prefix) or "__" not in name[len(prefix) :]:
            continue
        section, key = name[len(prefix) :].lower().split("__", 1)
        if section in result and isinstance(result[section], dict) and key in result[section]:
            result[section][key] = _coerce_env(raw_value, result[section][key])
    return result


def load_settings(
    config_path: Path | None = None,
    env: dict[str, str] | None = None,
) -> Settings:
    """Load settings with precedence: env vars > user TOML > shipped defaults."""
    with SHIPPED_TOML.open("rb") as f:
        data: dict[str, Any] = tomllib.load(f)

    effective_env = os.environ if env is None else env
    user_path = config_path
    if user_path is None:
        env_config = effective_env.get("MEMORCH_CONFIG")
        user_path = (
            Path(env_config).expanduser() if env_config else DEFAULT_USER_CONFIG.expanduser()
        )

    if user_path.is_file():
        with user_path.open("rb") as f:
            data = _deep_merge(data, tomllib.load(f))

    merged = _apply_env(data, dict(effective_env))
    return Settings.model_validate(merged)
