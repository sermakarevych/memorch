from typing import Any

_BYPASS_ENV_VAR = "MEMORCH_BYPASS"
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


def is_bypassed(env: dict[str, str]) -> bool:
    return env.get(_BYPASS_ENV_VAR, "").strip().lower() in _TRUE_VALUES


def as_str(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    return str(value)


def is_truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in _TRUE_VALUES
    return bool(value)


def first_non_empty(*values: Any) -> str:
    for value in values:
        if value:
            return as_str(value)
    return ""
