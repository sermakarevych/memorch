"""Offline tests for OpenAICompatClient (respx)."""

import json
from typing import Any

import httpx
import pytest
import respx

from memorch.llm.client import BadOutput, LlmCall, LlmError
from memorch.llm.openai_compat import OpenAICompatClient
from memorch.settings.model import LlmSettings

SCHEMA = {
    "type": "object",
    "properties": {"language": {"type": "string"}},
    "required": ["language"],
}
OPENAI_BASE = "https://api.openai.com/v1"
OPENROUTER_BASE = "https://openrouter.ai/api/v1"


def make_settings(**overrides: Any) -> LlmSettings:
    fields: dict[str, Any] = {
        "backend": "openai_compat",
        "model": "gpt-4o-mini",
        "base_url": "",
        "api_key_env": "",
        "timeout_sec": 5,
    }
    fields.update(overrides)
    return LlmSettings(**fields)


def chat_payload(content: Any) -> dict[str, Any]:
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


@respx.mock
async def test_complete_posts_to_openai_with_auth_and_bypass_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    route = respx.post(f"{OPENAI_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=chat_payload("German"))
    )
    client = OpenAICompatClient(make_settings())

    reply = await client.complete(
        LlmCall(
            prompt="Which language?",
            system_prompt="Be brief.",
            timeout_sec=5,
        )
    )

    assert reply.text == "German"
    assert reply.output is None
    assert reply.model == "gpt-4o-mini"
    request = route.calls.last.request
    assert request.headers.get("authorization") == "Bearer sk-test"
    assert request.headers.get("x-memorch-bypass") == "1"
    body = json.loads(request.content)
    assert body["model"] == "gpt-4o-mini"
    assert body["temperature"] == 0
    assert body["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Which language?"},
    ]
    assert "response_format" not in body


@respx.mock
async def test_complete_posts_to_a_custom_openrouter_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or")
    route = respx.post(f"{OPENROUTER_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=chat_payload("hello"))
    )
    client = OpenAICompatClient(
        make_settings(
            base_url=f"{OPENROUTER_BASE}/",
            api_key_env="OPENROUTER_API_KEY",
            model="openai/gpt-4o-mini",
        )
    )

    reply = await client.complete(LlmCall(prompt="Hi?", timeout_sec=5))

    assert reply.text == "hello"
    assert reply.model == "openai/gpt-4o-mini"
    request = route.calls.last.request
    assert request.url == httpx.URL(f"{OPENROUTER_BASE}/chat/completions")
    assert request.headers.get("authorization") == "Bearer sk-or"


@respx.mock
async def test_explicit_api_key_wins_over_the_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    route = respx.post(f"{OPENAI_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=chat_payload("hi"))
    )
    client = OpenAICompatClient(make_settings(), api_key="sk-explicit")

    await client.complete(LlmCall(prompt="?", timeout_sec=5))
    assert route.calls.last.request.headers.get("authorization") == "Bearer sk-explicit"


async def test_missing_api_key_env_raises_naming_the_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = OpenAICompatClient(make_settings())

    with pytest.raises(LlmError, match="OPENAI_API_KEY"):
        await client.complete(LlmCall(prompt="?", timeout_sec=5))


async def test_missing_custom_api_key_env_raises_naming_the_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MY_OPENAI_KEY", raising=False)
    client = OpenAICompatClient(make_settings(api_key_env="MY_OPENAI_KEY"))

    with pytest.raises(LlmError, match="MY_OPENAI_KEY"):
        await client.complete(LlmCall(prompt="?", timeout_sec=5))


@respx.mock
async def test_keyless_endpoint_with_api_key_env_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("NONE", raising=False)
    route = respx.post("https://local.test/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=chat_payload("hello"))
    )
    client = OpenAICompatClient(make_settings(base_url="https://local.test/v1", api_key_env="NONE"))

    reply = await client.complete(LlmCall(prompt="Hi?", timeout_sec=5))

    assert reply.text == "hello"
    headers = route.calls.last.request.headers
    assert "authorization" not in headers
    assert headers.get("x-memorch-bypass") == "1"


@respx.mock
async def test_schema_requests_json_object_and_validates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    route = respx.post(f"{OPENAI_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=chat_payload('{"language": "German"}'))
    )
    client = OpenAICompatClient(make_settings())

    reply = await client.complete(LlmCall(prompt="Which?", output_schema=SCHEMA, timeout_sec=5))

    assert reply.output == {"language": "German"}
    body = json.loads(route.calls.last.request.content)
    assert body["response_format"] == {"type": "json_object"}
    user_content = body["messages"][-1]["content"]
    assert user_content.startswith("Which?")
    assert json.dumps(SCHEMA) in user_content


@respx.mock
async def test_schema_mismatch_raises_bad_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    respx.post(f"{OPENAI_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=chat_payload('{"other": 1}'))
    )
    client = OpenAICompatClient(make_settings())

    with pytest.raises(BadOutput):
        await client.complete(LlmCall(prompt="Which?", output_schema=SCHEMA, timeout_sec=5))


@respx.mock
async def test_list_content_blocks_are_joined(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    respx.post(f"{OPENAI_BASE}/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json=chat_payload(
                [
                    {"type": "text", "text": "Ger"},
                    {"type": "text", "text": "man"},
                ]
            ),
        )
    )
    client = OpenAICompatClient(make_settings())

    reply = await client.complete(LlmCall(prompt="?", timeout_sec=5))
    assert reply.text == "German"


@respx.mock
async def test_model_falls_back_to_gpt_4o_mini(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    route = respx.post(f"{OPENAI_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=chat_payload("hi"))
    )
    client = OpenAICompatClient(make_settings(model=""))

    reply = await client.complete(LlmCall(prompt="?", timeout_sec=5))

    assert reply.model == "gpt-4o-mini"
    assert json.loads(route.calls.last.request.content)["model"] == "gpt-4o-mini"


@pytest.mark.parametrize("status", [401, 500])
@respx.mock
async def test_http_errors_are_wrapped_in_llm_error(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    respx.post(f"{OPENAI_BASE}/chat/completions").mock(
        return_value=httpx.Response(status, text="boom")
    )
    client = OpenAICompatClient(make_settings())

    with pytest.raises(LlmError, match=str(status)):
        await client.complete(LlmCall(prompt="?", timeout_sec=5))


@respx.mock
async def test_connect_error_is_wrapped_in_llm_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    request = httpx.Request("POST", f"{OPENAI_BASE}/chat/completions")
    respx.post(f"{OPENAI_BASE}/chat/completions").mock(
        side_effect=httpx.ConnectError("refused", request=request)
    )
    client = OpenAICompatClient(make_settings())

    with pytest.raises(LlmError):
        await client.complete(LlmCall(prompt="?", timeout_sec=5))


@respx.mock
async def test_complete_with_an_injected_httpx_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    respx.post(f"{OPENAI_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=chat_payload("hello"))
    )
    async with httpx.AsyncClient() as http_client:
        client = OpenAICompatClient(make_settings(), http_client)
        reply = await client.complete(LlmCall(prompt="Hi?", timeout_sec=5))
    assert reply.text == "hello"
