import os
from typing import Any

import httpx

from memorch.llm.client import LlmCall, LlmClient, LlmError, LlmReply
from memorch.llm.json_parse import parse_json_object
from memorch.llm.schema_prompt import prompt_with_schema
from memorch.settings.model import LlmSettings

ANTHROPIC_VERSION = "2023-06-01"
BYPASS_HEADER = "X-MemOrch-Bypass"
DEFAULT_API_KEY_ENV = "ANTHROPIC_API_KEY"


class AnthropicClient(LlmClient):
    def __init__(
        self,
        settings: LlmSettings,
        http_client: httpx.AsyncClient | None = None,
        api_key: str | None = None,
    ) -> None:
        self.settings = settings
        self.http_client = http_client
        self._api_key = api_key

    async def complete(self, call: LlmCall) -> LlmReply:
        model = self._model_for(call)
        timeout = float(call.timeout_sec or self.settings.timeout_sec)
        headers = self._headers_for()
        body = self._body_for(call, model=model)
        url = f"{self._base_url()}/v1/messages"
        response = await self._post(url, headers=headers, body=body, timeout=timeout)
        text = _extract_text_from_payload(_json_from_response(response))
        return LlmReply(
            text=text,
            output=parse_json_object(text, call.output_schema),
            model=model,
        )

    def _model_for(self, call: LlmCall) -> str:
        return call.model or self.settings.anthropic_default_model

    def _headers_for(self) -> dict[str, str]:
        return {
            "x-api-key": self._api_key_value(),
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
            BYPASS_HEADER: "1",
        }

    def _api_key_value(self) -> str:
        env_name = self.settings.api_key_env or DEFAULT_API_KEY_ENV
        key = self._api_key or os.environ.get(env_name, "")
        if not key:
            raise LlmError(
                f"missing API key: set the {env_name} environment variable "
                f"or pass api_key=... to AnthropicClient"
            )
        return key

    def _body_for(self, call: LlmCall, *, model: str) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "max_tokens": self.settings.max_tokens,
            "temperature": 0,
            "messages": [{"role": "user", "content": prompt_with_schema(call)}],
        }
        if call.system_prompt:
            body["system"] = call.system_prompt
        return body

    def _base_url(self) -> str:
        return (self.settings.base_url or self.settings.anthropic_base_url).rstrip("/")

    async def _post(
        self,
        url: str,
        *,
        headers: dict[str, str],
        body: dict[str, Any],
        timeout: float,
    ) -> httpx.Response:
        try:
            if self.http_client is not None:
                response = await self.http_client.post(
                    url, headers=headers, json=body, timeout=timeout
                )
            else:
                async with httpx.AsyncClient(timeout=timeout) as client:
                    response = await client.post(url, headers=headers, json=body, timeout=timeout)
        except httpx.HTTPError as error:
            raise LlmError(f"anthropic request to {url} failed: {error}") from error
        if not response.is_success:
            raise LlmError(
                f"anthropic HTTP {response.status_code}: "
                f"{response.text[: self.settings.error_clip_chars]}"
            )
        return response


def _json_from_response(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError as error:
        raise LlmError(f"anthropic response was not JSON: {error}") from error


def _extract_text_from_payload(payload: Any) -> str:
    if not isinstance(payload, dict):
        raise LlmError("anthropic response contained no content blocks")
    content = payload.get("content")
    if not isinstance(content, list):
        raise LlmError("anthropic response contained no content blocks")
    parts: list[str] = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            text_value = block.get("text")
            if isinstance(text_value, str):
                parts.append(text_value)
    return "".join(parts)
