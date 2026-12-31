"""Offline tests for AnthropicClient (respx)."""

import json
from typing import Any

import httpx
import pytest
import respx

from memorch.llm.anthropic import AnthropicClient
from memorch.llm.client import BadOutput, LlmCall, LlmError
from memorch.settings.model import LlmSettings

SCHEMA = {
    "type": "object",
    "properties": {"language": {"type": "string"}},
    "required": ["language"],
}
BASE = "https://api.anthropic.com"


def make_settings(**overrides: Any) -> LlmSettings:
    fields: dict[str, Any] = {
        "backend": "anthropic",
        "model": "claude-haiku-4-5",
        "base_url": "",
        "api_key_env": "",
        "timeout_sec": 5,
    }
    fields.update(overrides)
    return LlmSettings(**fields)


def messages_payload(*texts: str) -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": text} for text in texts],
    }


@respx.mock
async def test_complete_posts_with_anthropic_headers_and_system_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    route = respx.post(f"{BASE}/v1/messages").mock(
        return_value=httpx.Response(200, json=messages_payload("German"))
    )
    client = AnthropicClient(make_settings())

    reply = await client.complete(
        LlmCall(
            prompt="Which language?",
            system_prompt="Be brief.",
            timeout_sec=5,
        )
    )

    assert reply.text == "German"
    assert reply.output is None
    assert reply.model == "claude-haiku-4-5"
    request = route.calls.last.request
    assert request.headers.get("x-api-key") == "sk-ant-test"
    assert request.headers.get("anthropic-version") == "2023-06-01"
    assert request.headers.get("content-type") == "application/json"
    assert request.headers.get("x-memorch-bypass") == "1"
    body = json.loads(request.content)
    assert body["model"] == "claude-haiku-4-5"
    assert body["max_tokens"] == 2048
    assert body["temperature"] == 0
    assert body["messages"] == [{"role": "user", "content": "Which language?"}]
    assert body["system"] == "Be brief."


@respx.mock
async def test_system_prompt_is_omitted_when_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    route = respx.post(f"{BASE}/v1/messages").mock(
        return_value=httpx.Response(200, json=messages_payload("hi"))
    )
    client = AnthropicClient(make_settings())

    await client.complete(LlmCall(prompt="?", timeout_sec=5))

    body = json.loads(route.calls.last.request.content)
    assert "system" not in body


@respx.mock
async def test_content_blocks_are_joined_and_non_text_ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    payload = {
        "content": [
            {"type": "text", "text": "Ger"},
            {"type": "thinking", "thinking": "ignored"},
            {"type": "text", "text": "man"},
        ]
    }
    respx.post(f"{BASE}/v1/messages").mock(return_value=httpx.Response(200, json=payload))
    client = AnthropicClient(make_settings())

    reply = await client.complete(LlmCall(prompt="?", timeout_sec=5))
    assert reply.text == "German"


async def test_missing_api_key_env_raises_naming_the_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    client = AnthropicClient(make_settings())

    with pytest.raises(LlmError, match="ANTHROPIC_API_KEY"):
        await client.complete(LlmCall(prompt="?", timeout_sec=5))


async def test_missing_custom_api_key_env_raises_naming_the_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MY_ANTHROPIC_KEY", raising=False)
    client = AnthropicClient(make_settings(api_key_env="MY_ANTHROPIC_KEY"))

    with pytest.raises(LlmError, match="MY_ANTHROPIC_KEY"):
        await client.complete(LlmCall(prompt="?", timeout_sec=5))


@respx.mock
async def test_explicit_api_key_and_custom_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    route = respx.post("https://proxy.test/v1/messages").mock(
        return_value=httpx.Response(200, json=messages_payload("hi"))
    )
    client = AnthropicClient(
        make_settings(base_url="https://proxy.test/"),
        api_key="sk-explicit",
    )

    reply = await client.complete(LlmCall(prompt="?", timeout_sec=5))

    assert reply.text == "hi"
    request = route.calls.last.request
    assert request.headers.get("x-api-key") == "sk-explicit"


@respx.mock
async def test_schema_is_appended_to_the_prompt_and_validated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    route = respx.post(f"{BASE}/v1/messages").mock(
        return_value=httpx.Response(200, json=messages_payload('{"language": "German"}'))
    )
    client = AnthropicClient(make_settings())

    reply = await client.complete(LlmCall(prompt="Which?", output_schema=SCHEMA, timeout_sec=5))

    assert reply.output == {"language": "German"}
    body = json.loads(route.calls.last.request.content)
    content = body["messages"][0]["content"]
    assert content.startswith("Which?")
    assert json.dumps(SCHEMA) in content


@respx.mock
async def test_schema_mismatch_raises_bad_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    respx.post(f"{BASE}/v1/messages").mock(
        return_value=httpx.Response(200, json=messages_payload('{"other": 1}'))
    )
    client = AnthropicClient(make_settings())

    with pytest.raises(BadOutput):
        await client.complete(LlmCall(prompt="Which?", output_schema=SCHEMA, timeout_sec=5))


@respx.mock
async def test_model_falls_back_to_claude_haiku(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    route = respx.post(f"{BASE}/v1/messages").mock(
        return_value=httpx.Response(200, json=messages_payload("hi"))
    )
    client = AnthropicClient(make_settings(model=""))

    reply = await client.complete(LlmCall(prompt="?", timeout_sec=5))

    assert reply.model == "claude-haiku-4-5"
    assert json.loads(route.calls.last.request.content)["model"] == "claude-haiku-4-5"


@pytest.mark.parametrize("status", [401, 500])
@respx.mock
async def test_http_errors_are_wrapped_in_llm_error(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    respx.post(f"{BASE}/v1/messages").mock(return_value=httpx.Response(status, text="boom"))
    client = AnthropicClient(make_settings())

    with pytest.raises(LlmError, match=str(status)):
        await client.complete(LlmCall(prompt="?", timeout_sec=5))


@respx.mock
async def test_connect_error_is_wrapped_in_llm_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    request = httpx.Request("POST", f"{BASE}/v1/messages")
    respx.post(f"{BASE}/v1/messages").mock(
        side_effect=httpx.ConnectError("refused", request=request)
    )
    client = AnthropicClient(make_settings())

    with pytest.raises(LlmError):
        await client.complete(LlmCall(prompt="?", timeout_sec=5))


@respx.mock
async def test_complete_with_an_injected_httpx_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    respx.post(f"{BASE}/v1/messages").mock(
        return_value=httpx.Response(200, json=messages_payload("hello"))
    )
    async with httpx.AsyncClient() as http_client:
        client = AnthropicClient(make_settings(), http_client)
        reply = await client.complete(LlmCall(prompt="Hi?", timeout_sec=5))
    assert reply.text == "hello"
