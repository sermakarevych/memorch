"""Offline tests for unfenced / parse_json_object."""

import pytest

from memorch.llm.client import BadOutput
from memorch.llm.json_parse import parse_json_object, unfenced

SCHEMA = {
    "type": "object",
    "properties": {"language": {"type": "string"}},
    "required": ["language"],
    "additionalProperties": False,
}


def test_unfenced_without_a_fence_returns_the_text_stripped() -> None:
    assert unfenced("  hello  ") == "hello"
    assert unfenced('{"a": 1}') == '{"a": 1}'


def test_unfenced_strips_plain_and_json_fences() -> None:
    assert unfenced("```\n{}\n```") == "{}"
    assert unfenced("```json\n{}\n```") == "{}"
    assert unfenced("```json\n{}") == "{}"
    assert unfenced('  ```json\n{"a": 1}\n```  ') == '{"a": 1}'


def test_parse_json_object_returns_none_without_a_schema() -> None:
    assert parse_json_object("anything at all", None) is None
    assert parse_json_object("", None) is None


def test_parse_json_object_accepts_plain_and_fenced_objects() -> None:
    assert parse_json_object(' {"language": "German"} ', SCHEMA) == {"language": "German"}
    assert parse_json_object('```json\n{"language": "German"}\n```', SCHEMA) == {
        "language": "German"
    }
    assert parse_json_object('```\n{"language": "German"}\n```', SCHEMA) == {"language": "German"}


def test_parse_json_object_rejects_bad_json() -> None:
    with pytest.raises(BadOutput, match="not valid JSON"):
        parse_json_object("German", SCHEMA)
    with pytest.raises(BadOutput, match="not valid JSON"):
        parse_json_object('{"language": ', SCHEMA)


def test_parse_json_object_rejects_a_non_object() -> None:
    with pytest.raises(BadOutput, match="not a JSON object"):
        parse_json_object("[1, 2]", SCHEMA)
    with pytest.raises(BadOutput, match="not a JSON object"):
        parse_json_object('"German"', SCHEMA)


def test_parse_json_object_rejects_a_schema_mismatch() -> None:
    with pytest.raises(BadOutput, match="does not match the requested schema"):
        parse_json_object('{"tongue": "German"}', SCHEMA)
    with pytest.raises(BadOutput, match="does not match the requested schema"):
        parse_json_object('{"language": 3}', SCHEMA)
