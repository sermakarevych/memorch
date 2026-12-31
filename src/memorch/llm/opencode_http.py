from typing import Any

import httpx

from memorch.llm.client import LlmCall, LlmClient, LlmError, LlmReply
from memorch.llm.json_parse import parse_json_object
from memorch.llm.schema_prompt import prompt_with_schema
from memorch.settings.model import LlmSettings

BYPASS_HEADER = "X-MemOrch-Bypass"


class OpencodeHttpClient(LlmClient):
    def __init__(self, settings: LlmSettings, http_client: httpx.AsyncClient | None = None) -> None:
        self.settings = settings
        self.http_client = http_client

    async def complete(self, call: LlmCall) -> LlmReply:
        model = call.model or self.settings.model
        timeout = float(call.timeout_sec or self.settings.timeout_sec)
        session_response = await self._request(
            "POST", self._url_for("/session"), timeout=timeout, json_body={}
        )
        session_id = _extract_session_id(_response_json(session_response))
        message_response = await self._request(
            "POST",
            self._url_for(f"/session/{session_id}/message"),
            timeout=timeout,
            json_body=self._message_body_for(call, model),
        )
        text = _extract_text(_response_json(message_response))
        return LlmReply(
            text=text,
            output=parse_json_object(text, call.output_schema),
            model=model,
        )

    async def is_reachable(self, timeout_sec: float | None = None) -> bool:
        timeout = float(timeout_sec if timeout_sec is not None else self.settings.http_probe_sec)
        try:
            response = await self._raw_get(timeout)
        except httpx.HTTPError:
            return False
        return response.is_success

    def _message_body_for(self, call: LlmCall, model: str) -> dict[str, Any]:
        provider_id, model_id = split_model(model)
        body: dict[str, Any] = {
            "parts": [{"type": "text", "text": prompt_with_schema(call)}],
            "tools": {},
        }
        if model:
            body["model"] = {"providerID": provider_id, "modelID": model_id}
        if call.system_prompt:
            body["system"] = call.system_prompt
        return body

    def _url_for(self, path: str) -> str:
        return f"{self.settings.server_url.rstrip('/')}{path}"

    async def _request(
        self,
        method: str,
        url: str,
        *,
        timeout: float,
        json_body: dict[str, Any] | None = None,
    ) -> httpx.Response:
        try:
            response = await self._send(
                method,
                url,
                headers={BYPASS_HEADER: "1"},
                timeout=timeout,
                json_body=json_body,
            )
        except httpx.HTTPError as error:
            raise LlmError(f"opencode HTTP {method} {url} failed: {error}") from error
        if not response.is_success:
            raise LlmError(
                f"opencode HTTP {method} {url} returned "
                f"{response.status_code}: {response.text[: self.settings.error_clip_chars]}"
            )
        return response

    async def _raw_get(self, timeout: float) -> httpx.Response:
        return await self._send(
            "GET",
            self._url_for("/doc"),
            headers={BYPASS_HEADER: "1"},
            timeout=timeout,
            json_body=None,
        )

    async def _send(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str],
        timeout: float,
        json_body: dict[str, Any] | None,
    ) -> httpx.Response:
        if self.http_client is not None:
            return await self._send_with(
                self.http_client,
                method,
                url,
                headers=headers,
                timeout=timeout,
                json_body=json_body,
            )
        async with httpx.AsyncClient(timeout=timeout) as client:
            return await self._send_with(
                client,
                method,
                url,
                headers=headers,
                timeout=timeout,
                json_body=json_body,
            )

    @staticmethod
    async def _send_with(
        client: httpx.AsyncClient,
        method: str,
        url: str,
        *,
        headers: dict[str, str],
        timeout: float,
        json_body: dict[str, Any] | None,
    ) -> httpx.Response:
        if method == "GET":
            return await client.get(url, headers=headers, timeout=timeout)
        return await client.post(url, headers=headers, timeout=timeout, json=json_body or {})


def split_model(model: str) -> tuple[str, str]:
    provider, sep, model_id = model.partition("/")
    if not sep:
        return "", model
    return provider, model_id


def _extract_session_id(payload: Any) -> str:
    if not isinstance(payload, dict):
        raise LlmError("opencode session response contained no session id")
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
    parts = _parts_from_payload(payload)
    if parts is None:
        return _direct_text_from_payload(payload)
    return "".join(_text_from_part(part) for part in parts)


def _parts_from_payload(payload: Any) -> list[Any] | None:
    if isinstance(payload, list):
        return payload
    if not isinstance(payload, dict):
        return None
    parts = payload.get("parts")
    if isinstance(parts, list):
        return parts
    data = payload.get("data")
    if isinstance(data, dict):
        data_parts = data.get("parts")
        if isinstance(data_parts, list):
            return data_parts
    if isinstance(data, list):
        return data
    return None


def _direct_text_from_payload(payload: Any) -> str:
    if not isinstance(payload, dict):
        return ""
    for key in ("text", "content"):
        value = payload.get(key)
        if isinstance(value, str):
            return value
    return ""


def _text_from_part(part: Any) -> str:
    if not isinstance(part, dict):
        return ""
    if part.get("type") not in (None, "text"):
        return ""
    text_value = part.get("text")
    if not isinstance(text_value, str):
        text_value = part.get("content")
    return text_value if isinstance(text_value, str) else ""


def _response_json(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError as error:
        raise LlmError(f"opencode HTTP response was not JSON: {error}") from error
