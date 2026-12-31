import os
from typing import Any

import httpx

from memorch.llm.client import LlmCall, LlmClient, LlmError, LlmReply
from memorch.llm.json_parse import parse_json_object
from memorch.llm.schema_prompt import prompt_with_schema
from memorch.settings.model import LlmSettings

API_KEY_NONE = "NONE"
BYPASS_HEADER = "X-MemOrch-Bypass"
DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"


class OpenAICompatClient(LlmClient):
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
        url = f"{self._base_url()}/chat/completions"
        response = await self._post(url, headers=headers, body=body, timeout=timeout)
        text = _extract_text_from_payload(_json_from_response(response))
        return LlmReply(
            text=text,
            output=parse_json_object(text, call.output_schema),
            model=model,
        )

    def _model_for(self, call: LlmCall) -> str:
        return call.model or self.settings.openai_default_model

    def _headers_for(self) -> dict[str, str]:
        headers: dict[str, str] = {BYPASS_HEADER: "1"}
        key = self._api_key_value()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def _api_key_value(self) -> str:
        env_name = self.settings.api_key_env or DEFAULT_API_KEY_ENV
        if env_name.upper() == API_KEY_NONE:
            return self._api_key or ""
        key = self._api_key or os.environ.get(env_name, "")
        if not key:
            raise LlmError(
                f"missing API key: set the {env_name} environment variable "
                f"or pass api_key=... to OpenAICompatClient"
            )
        return key

    def _body_for(self, call: LlmCall, *, model: str) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "temperature": 0,
            "messages": self._messages_for(call),
        }
        if call.output_schema is not None:
            body["response_format"] = {"type": "json_object"}
        return body

    def _messages_for(self, call: LlmCall) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if call.system_prompt:
            messages.append({"role": "system", "content": call.system_prompt})
        messages.append({"role": "user", "content": prompt_with_schema(call)})
        return messages

    def _base_url(self) -> str:
        return (self.settings.base_url or self.settings.openai_base_url).rstrip("/")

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
            raise LlmError(f"openai_compat request to {url} failed: {error}") from error
        if not response.is_success:
            raise LlmError(
                f"openai_compat HTTP {response.status_code}: "
                f"{response.text[: self.settings.error_clip_chars]}"
            )
        return response


def _json_from_response(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError as error:
        raise LlmError(f"openai_compat response was not JSON: {error}") from error


def _extract_text_from_payload(payload: Any) -> str:
    if not isinstance(payload, dict):
        raise LlmError("openai_compat response contained no choices")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LlmError("openai_compat response contained no choices")
    first = choices[0]
    message = first.get("message") if isinstance(first, dict) else None
    if not isinstance(message, dict):
        raise LlmError("openai_compat response contained no message")
    return _content_text(message.get("content"))


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict):
            for key in ("text", "content"):
                value = block.get(key)
                if isinstance(value, str):
                    parts.append(value)
                    break
    return "".join(parts)
