"""Pluggable LLM judge client contract (inspired by agentic_factory's step/llm)."""

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field, ValidationError

Schema = dict[str, Any]


class LlmError(RuntimeError):
    """Base error raised when an LLM judge call fails."""


class BadOutput(LlmError):
    """Raised when the model returned invalid JSON or broke the requested schema."""


class LlmCall(BaseModel):
    """One tool-less request to a judge model: prompt in, text or JSON object out."""

    prompt: str = Field(min_length=1)
    system_prompt: str = ""
    model: str = ""
    output_schema: Schema | None = None
    timeout_sec: int = 30
    cwd: str = ""

    @classmethod
    def for_output(cls, shape: type[BaseModel], **fields: Any) -> "LlmCall":
        """Build a call whose reply must match the given Pydantic model schema."""
        return cls(output_schema=shape.model_json_schema(), **fields)


class LlmReply(BaseModel):
    """Structured answer returned by an LlmClient."""

    text: str = ""
    output: dict[str, Any] | None = None
    model: str = ""

    def parsed[M: BaseModel](self, shape: type[M]) -> M:
        """Validate the structured output into `shape`, raising BadOutput on mismatch."""
        if self.output is None:
            raise BadOutput("judge returned no structured output")
        try:
            return shape.model_validate(self.output)
        except ValidationError as error:
            raise BadOutput(f"output does not match {shape.__name__}: {error}") from None


class LlmClient(ABC):
    """Abstract judge backend (e.g., OpenCode HTTP server or standalone CLI)."""

    @abstractmethod
    async def complete(self, call: LlmCall) -> LlmReply:
        """Run one tool-less completion and validate `output_schema` if provided."""
