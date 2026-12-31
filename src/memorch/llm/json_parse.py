"""Helpers for reading a JSON object out of a judge model's reply."""

import json
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

from memorch.llm.client import BadOutput, Schema


def unfenced(text: str) -> str:
    """The text without a ``` or ```json code fence around it, when present."""
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()[1:]  # the opening fence, with or without a language
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def parse_json_object(text: str, schema: Schema | None) -> dict[str, Any] | None:
    """The text as the object the schema asks for; None without a schema.

    A fence around the JSON is forgiven; anything else wrong (not JSON, not a
    JSON object, or a schema mismatch) is a BadOutput with a clear message.
    """
    if schema is None:
        return None
    try:
        value: Any = json.loads(unfenced(text))
    except json.JSONDecodeError as error:
        raise BadOutput(
            f"not JSON: judge output is not valid JSON ({error.msg}): {text.strip()[:200]}"
        ) from None
    if not isinstance(value, dict):
        raise BadOutput("judge output is not a JSON object")
    try:
        validator = Draft202012Validator(schema)
        validator.check_schema(schema)
        errors = sorted(validator.iter_errors(value), key=lambda e: [str(p) for p in e.path])
    except SchemaError as error:
        raise BadOutput(f"judge output schema is invalid: {error.message}") from None
    if errors:
        details = "; ".join(
            f"{'.'.join(str(p) for p in error.path) or '(top)'}: {error.message}"
            for error in errors
        )
        raise BadOutput(
            f"the output breaks the schema: judge output does not match "
            f"the requested schema: {details}"
        )
    return value
