import os
import tomllib
from pathlib import Path
from typing import Any

from memorch.settings.model import Settings

SHIPPED_TOML = Path(__file__).with_name("settings.toml")
DEFAULT_USER_CONFIG = Path("~/.config/memorch/settings.toml")
ENV_PREFIX = "MEMORCH_"
CONFIG_ENV_VAR = "MEMORCH_CONFIG"
TRUE_ENV_VALUES = frozenset({"1", "true", "yes", "on"})


def load_settings(
    *,
    config_path: Path | None = None,
    env: dict[str, str] | None = None,
) -> Settings:
    data = _read_toml(SHIPPED_TOML)
    effective_env = dict(os.environ) if env is None else env
    user_path = _resolve_user_config_path(config_path, effective_env)
    if user_path.is_file():
        data = _deep_merge(data, _read_toml(user_path))
    merged = _apply_env_overrides(data, effective_env)
    return Settings.model_validate(merged)


def _read_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        return tomllib.load(handle)


def _resolve_user_config_path(config_path: Path | None, env: dict[str, str]) -> Path:
    if config_path is not None:
        return config_path
    env_config = env.get(CONFIG_ENV_VAR)
    if env_config:
        return Path(env_config).expanduser()
    return DEFAULT_USER_CONFIG.expanduser()


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _apply_env_overrides(data: dict[str, Any], env: dict[str, str]) -> dict[str, Any]:
    result = {k: (dict(v) if isinstance(v, dict) else v) for k, v in data.items()}
    for name, raw_value in env.items():
        parsed = _parse_env_key(name)
        if parsed is None:
            continue
        section, key = parsed
        section_table = result.get(section)
        if isinstance(section_table, dict) and key in section_table:
            section_table[key] = _coerce_env_value(raw_value, section_table[key])
    return result


def _parse_env_key(name: str) -> tuple[str, str] | None:
    if not name.startswith(ENV_PREFIX):
        return None
    remainder = name[len(ENV_PREFIX) :]
    if "__" not in remainder:
        return None
    section, key = remainder.lower().split("__", 1)
    return section, key


def _coerce_env_value(raw: str, current: Any) -> Any:
    if isinstance(current, bool):
        return raw.strip().lower() in TRUE_ENV_VALUES
    if isinstance(current, int):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    if isinstance(current, list):
        return [item.strip() for item in raw.split(",") if item.strip()]
    return raw
