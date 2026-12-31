from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field, ValidationError

Schema = dict[str, Any]


class LlmError(RuntimeError):
    pass


class BadOutput(LlmError):
    pass


class LlmCall(BaseModel):
    prompt: str = Field(min_length=1)
    system_prompt: str = ""
    model: str = ""
    output_schema: Schema | None = None
    timeout_sec: int = 30
    cwd: str = ""

    @classmethod
    def for_output(cls, shape: type[BaseModel], **fields: Any) -> "LlmCall":
        return cls(output_schema=shape.model_json_schema(), **fields)


class LlmReply(BaseModel):
    text: str = ""
    output: dict[str, Any] | None = None
    model: str = ""

    def parsed[M: BaseModel](self, shape: type[M]) -> M:
        if self.output is None:
            raise BadOutput("judge returned no structured output")
        try:
            return shape.model_validate(self.output)
        except ValidationError as error:
            raise BadOutput(f"output does not match {shape.__name__}: {error}") from error


class LlmClient(ABC):
    @abstractmethod
    async def complete(self, call: LlmCall) -> LlmReply: ...
