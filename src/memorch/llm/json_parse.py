import json
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

from memorch.llm.client import BadOutput, Schema


def parse_json_object(text: str, schema: Schema | None) -> dict[str, Any] | None:
    if schema is None:
        return None
    value = _json_object_from(text)
    _validate_against_schema(value, schema)
    return value


def _json_object_from(text: str) -> dict[str, Any]:
    try:
        value: Any = json.loads(unfenced(text))
    except json.JSONDecodeError as error:
        raise BadOutput(
            f"not JSON: judge output is not valid JSON ({error.msg}): {text.strip()[:200]}"
        ) from error
    if not isinstance(value, dict):
        raise BadOutput("judge output is not a JSON object")
    return value


def _validate_against_schema(value: dict[str, Any], schema: Schema) -> None:
    try:
        validator = Draft202012Validator(schema)
        validator.check_schema(schema)
        errors = sorted(validator.iter_errors(value), key=lambda e: [str(p) for p in e.path])
    except SchemaError as error:
        raise BadOutput(f"judge output schema is invalid: {error.message}") from error
    if errors:
        details = "; ".join(
            f"{'.'.join(str(p) for p in error.path) or '(top)'}: {error.message}"
            for error in errors
        )
        raise BadOutput(
            f"the output breaks the schema: judge output does not match "
            f"the requested schema: {details}"
        )


def unfenced(text: str) -> str:
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()
