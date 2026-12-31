"""OpenCode HTTP server judge client (`opencode serve`)."""

from typing import Any

import httpx

from memorch.llm.client import LlmCall, LlmClient, LlmError, LlmReply
from memorch.llm.json_parse import parse_json_object
from memorch.llm.opencode_cli import prompt_of
from memorch.settings.model import LlmSettings

BYPASS_HEADER = "X-MemOrch-Bypass"
_HTTP_OK_MIN = 200
_HTTP_OK_MAX_EXCLUSIVE = 300


def split_model(model: str) -> tuple[str, str]:
    """Split "opencode-go/muse-ember-1.1" into provider and model id."""
    provider, sep, model_id = model.partition("/")
    if not sep:
        return "", model
    return provider, model_id


def _extract_session_id(payload: Any) -> str:
    if isinstance(payload, dict):
        for key in ("id", "sessionID", "session_id"):
            value = payload.get(key)
            if isinstance(value, str) and value:
                return value
        data = payload.get("data")
        if isinstance(data, dict):
            return _extract_session_id(data)
        if isinstance(data, str) and data:
            return data
    raise LlmError("opencode session response contained no session id")


def _extract_text(payload: Any) -> str:
    """Join the text of every text part in a message response."""
    parts: Any = None
    if isinstance(payload, dict):
        if isinstance(payload.get("parts"), list):
            parts = payload["parts"]
        elif isinstance(payload.get("data"), dict) and isinstance(
            payload["data"].get("parts"), list
        ):
            parts = payload["data"]["parts"]
        elif isinstance(payload.get("data"), list):
            parts = payload["data"]
        elif isinstance(payload.get("text"), str):
            return str(payload["text"])
        elif isinstance(payload.get("content"), str):
            return str(payload["content"])
    elif isinstance(payload, list):
        parts = payload
    if not isinstance(parts, list):
        return ""
    texts: list[str] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        if part.get("type") in (None, "text"):
            text_value = part.get("text")
            if not isinstance(text_value, str):
                text_value = part.get("content")
            if isinstance(text_value, str):
                texts.append(text_value)
    return "".join(texts)


def _response_ok(response: httpx.Response) -> bool:
    status = getattr(response, "status_code", None)
    if isinstance(status, int):
        return _HTTP_OK_MIN <= status < _HTTP_OK_MAX_EXCLUSIVE
    return bool(getattr(response, "is_success", True))


def _response_text(response: httpx.Response) -> str:
    text = getattr(response, "text", "")
    return text[:500] if isinstance(text, str) else ""


class OpencodeHttpClient(LlmClient):
    """Judge calls against a running `opencode serve` HTTP server.

    Every request carries X-MemOrch-Bypass: 1 so an OpenCode plugin hosting
    this process never recurses into another judge call. An httpx client may
    be injected (for tests); otherwise a fresh client is used per call.
    """

    def __init__(
        self,
        settings: LlmSettings | httpx.AsyncClient | None = None,
        client: httpx.AsyncClient | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
        httpx_client: httpx.AsyncClient | None = None,
    ) -> None:
        if isinstance(settings, httpx.AsyncClient):
            client = client or settings
            settings = None
        self.settings = settings if isinstance(settings, LlmSettings) else LlmSettings()
        self._client = client or http_client or httpx_client
        # Public alias so injected-client wiring is inspectable.
        self.client = self._client
        self.http_client = self._client

    def _url(self, path: str) -> str:
        return f"{self.settings.server_url.rstrip('/')}{path}"

    async def _request(
        self,
        method: str,
        url: str,
        *,
        timeout: float,
        json_body: dict[str, Any] | None = None,
    ) -> httpx.Response:
        headers = {BYPASS_HEADER: "1"}
        try:
            if self._client is not None:
                if method == "GET":
                    response = await self._client.get(url, headers=headers, timeout=timeout)
                else:
                    response = await self._client.post(
                        url, headers=headers, timeout=timeout, json=json_body or {}
                    )
            else:
                async with httpx.AsyncClient(timeout=timeout) as client:
                    if method == "GET":
                        response = await client.get(url, headers=headers, timeout=timeout)
                    else:
                        response = await client.post(
                            url, headers=headers, timeout=timeout, json=json_body or {}
                        )
        except httpx.HTTPError as error:
            raise LlmError(f"opencode HTTP {method} {url} failed: {error}") from None
        if not _response_ok(response):
            raise LlmError(
                f"opencode HTTP {method} {url} returned "
                f"{getattr(response, 'status_code', '?')}: {_response_text(response)}"
            )
        return response

    async def is_reachable(self, timeout_sec: float | None = None) -> bool:
        """True when the server answers /doc with a 2xx; never raises."""
        timeout = float(timeout_sec if timeout_sec is not None else self.settings.http_probe_sec)
        try:
            response = await self._raw_get(timeout)
        except Exception:  # noqa: BLE001 - a probe must never raise
            return False
        return _response_ok(response)

    async def _raw_get(self, timeout: float) -> httpx.Response:
        url = self._url("/doc")
        headers = {BYPASS_HEADER: "1"}
        if self._client is not None:
            return await self._client.get(url, headers=headers, timeout=timeout)
        async with httpx.AsyncClient(timeout=timeout) as client:
            return await client.get(url, headers=headers, timeout=timeout)

    async def complete(self, call: LlmCall) -> LlmReply:
        model = call.model or self.settings.model
        timeout = float(call.timeout_sec or self.settings.timeout_sec)
        session_response = await self._request(
            "POST", self._url("/session"), timeout=timeout, json_body={}
        )
        session_id = _extract_session_id(self._json(session_response))
        provider_id, model_id = split_model(model)
        body: dict[str, Any] = {
            "parts": [{"type": "text", "text": prompt_of(call)}],
            "tools": {},
        }
        if model:
            body["model"] = {"providerID": provider_id, "modelID": model_id}
        if call.system_prompt:
            body["system"] = call.system_prompt
        message_response = await self._request(
            "POST",
            self._url(f"/session/{session_id}/message"),
            timeout=timeout,
            json_body=body,
        )
        text = _extract_text(self._json(message_response))
        return LlmReply(
            text=text,
            output=parse_json_object(text, call.output_schema),
            model=model,
        )

    @staticmethod
    def _json(response: httpx.Response) -> Any:
        try:
            return response.json()
        except ValueError as error:
            raise LlmError(f"opencode HTTP response was not JSON: {error}") from None
