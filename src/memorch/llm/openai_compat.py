"""OpenAI-compatible HTTP judge client (`/chat/completions`)."""

import os
from typing import Any

import httpx

from memorch.llm.client import LlmCall, LlmClient, LlmError, LlmReply
from memorch.llm.json_parse import parse_json_object
from memorch.llm.opencode_cli import prompt_of
from memorch.settings.model import LlmSettings

BYPASS_HEADER = "X-MemOrch-Bypass"
_DEFAULT_BASE_URL = "https://api.openai.com/v1"
_DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"
_DEFAULT_MODEL = "gpt-4o-mini"


def _content_text(content: Any) -> str:  # noqa: ANN401 - decoded JSON shape
    """The message content as text: a plain string or joined text blocks."""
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


class OpenAICompatClient(LlmClient):
    """Judge calls against any OpenAI-compatible `/chat/completions` API.

    The base URL and API-key env var come from settings (OpenAI by default;
    OpenRouter etc. by setting `base_url`). `api_key_env="NONE"` means a
    keyless endpoint: no Authorization header is sent. Every request
    carries X-MemOrch-Bypass: 1 so a plugin hosting this process never
    recurses into another judge call. An httpx client may be injected
    (for tests); otherwise a fresh client is used per call.
    """

    def __init__(
        self,
        settings: LlmSettings | None = None,
        client: httpx.AsyncClient | None = None,
        api_key: str | None = None,
    ) -> None:
        self.settings = settings if settings is not None else LlmSettings()
        self._client = client
        # Public alias so injected-client wiring is inspectable.
        self.client = self._client
        self._api_key = api_key
        self.api_key = api_key

    def _base_url(self) -> str:
        return (self.settings.base_url or _DEFAULT_BASE_URL).rstrip("/")

    def _api_key_env(self) -> str:
        return self.settings.api_key_env or _DEFAULT_API_KEY_ENV

    def _model(self, call: LlmCall) -> str:
        return call.model or self.settings.model or _DEFAULT_MODEL

    def _resolve_key(self) -> str:
        env_name = self._api_key_env()
        if env_name.upper() == "NONE":
            return self._api_key or ""
        key = self._api_key or os.environ.get(env_name, "")
        if not key:
            raise LlmError(
                f"missing API key: set the {env_name} environment variable "
                f"or pass api_key=... to OpenAICompatClient"
            )
        return key

    def _messages(self, call: LlmCall) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if call.system_prompt:
            messages.append({"role": "system", "content": call.system_prompt})
        messages.append({"role": "user", "content": prompt_of(call)})
        return messages

    async def complete(self, call: LlmCall) -> LlmReply:
        model = self._model(call)
        timeout = float(call.timeout_sec or self.settings.timeout_sec)
        key = self._resolve_key()
        headers: dict[str, str] = {BYPASS_HEADER: "1"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        body: dict[str, Any] = {
            "model": model,
            "temperature": 0,
            "messages": self._messages(call),
        }
        if call.output_schema is not None:
            body["response_format"] = {"type": "json_object"}
        url = f"{self._base_url()}/chat/completions"
        try:
            if self._client is not None:
                response = await self._client.post(url, headers=headers, json=body, timeout=timeout)
            else:
                async with httpx.AsyncClient(timeout=timeout) as client:
                    response = await client.post(url, headers=headers, json=body, timeout=timeout)
        except httpx.HTTPError as error:
            raise LlmError(f"openai_compat request to {url} failed: {error}") from None
        if not response.is_success:
            raise LlmError(f"openai_compat HTTP {response.status_code}: {response.text[:500]}")
        text = self._extract_text(self._json(response))
        return LlmReply(
            text=text,
            output=parse_json_object(text, call.output_schema),
            model=model,
        )

    @staticmethod
    def _json(response: httpx.Response) -> Any:  # noqa: ANN401 - decoded JSON shape
        try:
            return response.json()
        except ValueError as error:
            raise LlmError(f"openai_compat response was not JSON: {error}") from None

    @staticmethod
    def _extract_text(payload: Any) -> str:  # noqa: ANN401 - decoded JSON shape
        if not isinstance(payload, dict):
            raise LlmError("openai_compat response contained no choices")
        choices: Any = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LlmError("openai_compat response contained no choices")
        first = choices[0]
        message: Any = first.get("message") if isinstance(first, dict) else None
        if not isinstance(message, dict):
            raise LlmError("openai_compat response contained no message")
        return _content_text(message.get("content"))
