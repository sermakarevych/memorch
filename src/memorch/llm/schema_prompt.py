import json

from memorch.llm.client import LlmCall

SCHEMA_ASK = (
    "Reply with a single raw JSON object and nothing else: no words before or after it, "
    "no code fence. It must match this JSON schema:"
)


def prompt_with_schema(call: LlmCall) -> str:
    if call.output_schema is None:
        return call.prompt
    return f"{call.prompt}\n\n{SCHEMA_ASK}\n{json.dumps(call.output_schema)}"
