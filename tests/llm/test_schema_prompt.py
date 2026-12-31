import json

from memorch.llm.client import LlmCall
from memorch.llm.schema_prompt import prompt_with_schema

SCHEMA = {
    "type": "object",
    "properties": {"language": {"type": "string"}},
    "required": ["language"],
}


def test_prompt_with_schema_returns_prompt_without_a_schema() -> None:
    assert prompt_with_schema(LlmCall(prompt="Which?")) == "Which?"


def test_prompt_with_schema_appends_schema_instructions_with_a_schema() -> None:
    text = prompt_with_schema(LlmCall(prompt="Which?", output_schema=SCHEMA))
    assert text.startswith("Which?\n\n")
    assert "single raw JSON object" in text
    assert text.endswith(json.dumps(SCHEMA))
