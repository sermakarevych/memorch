"""Anthropic Messages API judge client (`/v1/messages`)."""

import os
from typing import Any

import httpx

from memorch.llm.client import LlmCall, LlmClient, LlmError, LlmReply
from memorch.llm.json_parse import parse_json_object
from memorch.llm.opencode_cli import prompt_of
from memorch.settings.model import LlmSettings

BYPASS_HEADER = "X-MemOrch-Bypass"
_DEFAULT_BASE_URL = "https://api.anthropic.com"
_DEFAULT_API_KEY_ENV = "ANTHROPIC_API_KEY"
_DEFAULT_MODEL = "claude-haiku-4-5"


class AnthropicClient(LlmClient):
    """Judge calls against the Anthropic Messages API.

    The base URL and API-key env var come from settings (Anthropic by
    default). Every request carries X-MemOrch-Bypass: 1 so a plugin
    hosting this process never recurses into another judge call. An httpx
    client may be injected (for tests); otherwise a fresh client is used
    per call.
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
        key = self._api_key or os.environ.get(env_name, "")
        if not key:
            raise LlmError(
                f"missing API key: set the {env_name} environment variable "
                f"or pass api_key=... to AnthropicClient"
            )
        return key

    async def complete(self, call: LlmCall) -> LlmReply:
        model = self._model(call)
        timeout = float(call.timeout_sec or self.settings.timeout_sec)
        key = self._resolve_key()
        headers = {
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
            BYPASS_HEADER: "1",
        }
        body: dict[str, Any] = {
            "model": model,
            "max_tokens": 2048,
            "temperature": 0,
            "messages": [{"role": "user", "content": prompt_of(call)}],
        }
        if call.system_prompt:
            body["system"] = call.system_prompt
        url = f"{self._base_url()}/v1/messages"
        try:
            if self._client is not None:
                response = await self._client.post(url, headers=headers, json=body, timeout=timeout)
            else:
                async with httpx.AsyncClient(timeout=timeout) as client:
                    response = await client.post(url, headers=headers, json=body, timeout=timeout)
        except httpx.HTTPError as error:
            raise LlmError(f"anthropic request to {url} failed: {error}") from None
        if not response.is_success:
            raise LlmError(f"anthropic HTTP {response.status_code}: {response.text[:500]}")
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
            raise LlmError(f"anthropic response was not JSON: {error}") from None

    @staticmethod
    def _extract_text(payload: Any) -> str:  # noqa: ANN401 - decoded JSON shape
        if not isinstance(payload, dict):
            raise LlmError("anthropic response contained no content blocks")
        content: Any = payload.get("content")
        if not isinstance(content, list):
            raise LlmError("anthropic response contained no content blocks")
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text_value = block.get("text")
                if isinstance(text_value, str):
                    parts.append(text_value)
        return "".join(parts)
