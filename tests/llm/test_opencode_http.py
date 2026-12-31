import asyncio
import json
from typing import Any

import httpx
import pytest
import respx

from memorch.llm.catalog import AutoOpencodeClient, client_for
from memorch.llm.client import LlmCall, LlmError
from memorch.llm.opencode_cli import OpencodeCliClient
from memorch.llm.opencode_http import OpencodeHttpClient, split_model
from memorch.settings.model import LlmSettings

BASE = "http://opencode.test:4096"
SCHEMA = {
    "type": "object",
    "properties": {"language": {"type": "string"}},
    "required": ["language"],
}


def make_settings(**overrides: Any) -> LlmSettings:
    fields: dict[str, Any] = {
        "backend": "auto",
        "model": "opencode-go/muse-ember-1.1",
        "agent": "memorch-judge",
        "server_url": BASE,
        "timeout_sec": 5,
        "http_probe_sec": 0.5,
    }
    fields.update(overrides)
    return LlmSettings(**fields)


def make_auto_client(settings: LlmSettings) -> AutoOpencodeClient:
    return AutoOpencodeClient(
        settings,
        http_client=OpencodeHttpClient(settings),
        cli_client=OpencodeCliClient(settings),
    )


def test_split_model_splits_provider_and_model() -> None:
    assert split_model("opencode-go/muse-ember-1.1") == ("opencode-go", "muse-ember-1.1")
    assert split_model("openai/gpt-x") == ("openai", "gpt-x")
    assert split_model("muse-ember-1.1") == ("", "muse-ember-1.1")
    assert split_model("") == ("", "")


def test_client_for_returns_the_configured_backend() -> None:
    assert isinstance(client_for(make_settings(backend="opencode_http")), OpencodeHttpClient)
    assert isinstance(client_for(make_settings(backend="opencode_cli")), OpencodeCliClient)
    assert isinstance(client_for(make_settings(backend="auto")), AutoOpencodeClient)


@respx.mock
async def test_is_reachable_true_on_2xx() -> None:
    respx.get(f"{BASE}/doc").mock(return_value=httpx.Response(200, text="{}"))
    client = OpencodeHttpClient(make_settings())
    assert await client.is_reachable(0.5) is True
    assert await client.is_reachable() is True


@respx.mock
async def test_is_reachable_false_on_non_2xx_and_on_errors() -> None:
    respx.get(f"{BASE}/doc").mock(return_value=httpx.Response(503, text="down"))
    client = OpencodeHttpClient(make_settings())
    assert await client.is_reachable(0.5) is False


@respx.mock
async def test_is_reachable_false_never_raises_on_connect_error() -> None:
    request = httpx.Request("GET", f"{BASE}/doc")
    respx.get(f"{BASE}/doc").mock(side_effect=httpx.ConnectError("refused", request=request))
    client = OpencodeHttpClient(make_settings())
    assert await client.is_reachable(0.5) is False


@respx.mock
async def test_complete_creates_a_session_posts_the_message_and_sends_the_bypass_header() -> None:
    session_route = respx.post(f"{BASE}/session").mock(
        return_value=httpx.Response(200, json={"id": "ses_1"})
    )
    message_route = respx.post(f"{BASE}/session/ses_1/message").mock(
        return_value=httpx.Response(
            200,
            json={"parts": [{"type": "text", "text": '{"language": "German"}'}]},
        )
    )
    client = OpencodeHttpClient(make_settings())

    reply = await client.complete(
        LlmCall(
            prompt="Which language?",
            system_prompt="Be brief.",
            model="opencode-go/muse-ember-1.1",
            output_schema=SCHEMA,
            timeout_sec=5,
        )
    )

    assert reply.text == '{"language": "German"}'
    assert reply.output == {"language": "German"}
    assert reply.model == "opencode-go/muse-ember-1.1"
    assert json.loads(session_route.calls.last.request.content) == {}
    for route in (session_route, message_route):
        headers = route.calls.last.request.headers
        assert headers.get("x-memorch-bypass") == "1"
    body = json.loads(message_route.calls.last.request.content)
    prompt_text = body["parts"][0]["text"]
    assert body["parts"][0]["type"] == "text"
    assert prompt_text.startswith("Which language?")
    assert json.dumps(SCHEMA) in prompt_text
    assert body["model"] == {"providerID": "opencode-go", "modelID": "muse-ember-1.1"}
    assert body["system"] == "Be brief."
    assert body["tools"] == {}


@respx.mock
async def test_complete_handles_data_wrapped_session_and_parts() -> None:
    respx.post(f"{BASE}/session").mock(
        return_value=httpx.Response(200, json={"data": {"id": "ses_2"}})
    )
    message_route = respx.post(f"{BASE}/session/ses_2/message").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": {
                    "parts": [{"type": "text", "text": "Ger"}, {"type": "text", "text": "man"}]
                }
            },
        )
    )
    client = OpencodeHttpClient(make_settings())

    reply = await client.complete(LlmCall(prompt="Which language?", timeout_sec=5))

    assert reply.text == "German"
    assert reply.output is None
    body = json.loads(message_route.calls.last.request.content)
    assert body["parts"] == [{"type": "text", "text": "Which language?"}]
    assert "system" not in body


@respx.mock
async def test_complete_with_an_injected_httpx_client() -> None:
    respx.post(f"{BASE}/session").mock(return_value=httpx.Response(200, json={"id": "ses_3"}))
    respx.post(f"{BASE}/session/ses_3/message").mock(
        return_value=httpx.Response(200, json={"parts": [{"type": "text", "text": "hello"}]})
    )
    async with httpx.AsyncClient() as http_client:
        client = OpencodeHttpClient(make_settings(), http_client=http_client)
        reply = await client.complete(LlmCall(prompt="Hi?", timeout_sec=5))
    assert reply.text == "hello"


@respx.mock
async def test_complete_wraps_a_non_2xx_session_response_in_llm_error() -> None:
    respx.post(f"{BASE}/session").mock(return_value=httpx.Response(500, text="boom"))
    client = OpencodeHttpClient(make_settings())

    with pytest.raises(LlmError, match="500"):
        await client.complete(LlmCall(prompt="?", timeout_sec=5))


@respx.mock
async def test_complete_wraps_a_connect_error_in_llm_error() -> None:
    request = httpx.Request("POST", f"{BASE}/session")
    respx.post(f"{BASE}/session").mock(side_effect=httpx.ConnectError("refused", request=request))
    client = OpencodeHttpClient(make_settings())

    with pytest.raises(LlmError):
        await client.complete(LlmCall(prompt="?", timeout_sec=5))


@respx.mock
async def test_auto_uses_http_when_the_server_is_reachable() -> None:
    respx.get(f"{BASE}/doc").mock(return_value=httpx.Response(200, text="{}"))
    respx.post(f"{BASE}/session").mock(return_value=httpx.Response(200, json={"id": "ses_1"}))
    respx.post(f"{BASE}/session/ses_1/message").mock(
        return_value=httpx.Response(200, json={"parts": [{"type": "text", "text": "German"}]})
    )
    client = make_auto_client(make_settings())

    reply = await client.complete(LlmCall(prompt="?", timeout_sec=5))
    assert reply.text == "German"


class _FakeProcess:
    def __init__(self, stdout: bytes) -> None:
        self._stdout = stdout
        self.returncode = 0

    async def communicate(self) -> tuple[bytes, bytes]:
        return self._stdout, b""

    def kill(self) -> None:
        self.returncode = -9

    async def wait(self) -> int:
        return self.returncode


@respx.mock
async def test_auto_falls_back_to_the_cli_when_the_server_is_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    respx.get(f"{BASE}/doc").mock(return_value=httpx.Response(503, text="down"))
    captured: dict[str, Any] = {}

    async def fake_exec(*args: Any, **kwargs: Any) -> _FakeProcess:
        captured["argv"] = list(args)
        captured["kwargs"] = kwargs
        stream = json.dumps(
            {"type": "text", "sessionID": "ses_1", "part": {"type": "text", "text": "German"}}
        )
        return _FakeProcess(stream.encode())

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    client = make_auto_client(make_settings())

    reply = await client.complete(LlmCall(prompt="Which language?", timeout_sec=5))

    assert reply.text == "German"
    assert captured["argv"][:3] == ["opencode", "run", "--standalone"]
    assert captured["kwargs"]["env"]["MEMORCH_BYPASS"] == "1"
