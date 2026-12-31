"""Offline tests for the LLM backend registry (catalog)."""

from typing import Any

import pytest

from memorch.llm import (
    LLM_BACKENDS,
    AnthropicClient,
    AutoOpencodeClient,
    ClaudeCliClient,
    OpenAICompatClient,
    client_for,
    register_backend,
)
from memorch.llm.catalog import BackendFactory
from memorch.llm.client import LlmCall, LlmClient, LlmReply
from memorch.llm.opencode_cli import OpencodeCliClient
from memorch.llm.opencode_http import OpencodeHttpClient
from memorch.settings.model import LlmSettings

EXPECTED = {
    "auto": AutoOpencodeClient,
    "opencode_http": OpencodeHttpClient,
    "opencode_cli": OpencodeCliClient,
    "claude_cli": ClaudeCliClient,
    "openai_compat": OpenAICompatClient,
    "anthropic": AnthropicClient,
}


class DummyClient(LlmClient):
    """Custom judge backend plugged in via register_backend in tests."""

    def __init__(self, settings: LlmSettings | None = None) -> None:
        self.settings = settings

    async def complete(self, call: LlmCall) -> LlmReply:
        return LlmReply(text="dummy", model="dummy-model")


def make_settings(backend: str = "auto", **overrides: Any) -> LlmSettings:
    fields: dict[str, Any] = {"backend": backend, "timeout_sec": 5}
    fields.update(overrides)
    return LlmSettings(**fields)


def test_registry_contains_all_six_backends() -> None:
    for name, cls in EXPECTED.items():
        assert LLM_BACKENDS[name] is cls


@pytest.mark.parametrize(
    ("backend", "cls"),
    [
        ("auto", AutoOpencodeClient),
        ("opencode_http", OpencodeHttpClient),
        ("opencode_cli", OpencodeCliClient),
        ("claude_cli", ClaudeCliClient),
        ("openai_compat", OpenAICompatClient),
        ("anthropic", AnthropicClient),
    ],
)
def test_client_for_returns_the_right_class_for_each_backend(
    backend: str, cls: type[LlmClient]
) -> None:
    client = client_for(make_settings(backend))
    assert isinstance(client, cls)


def test_client_for_defaults_to_auto() -> None:
    assert isinstance(client_for(), AutoOpencodeClient)
    assert isinstance(client_for(None), AutoOpencodeClient)


def test_client_for_unknown_backend_raises_listing_known_backends() -> None:
    settings = make_settings("auto")
    # Bypass the Literal on backend to exercise the runtime guard.
    settings.backend = "nope"  # type: ignore[assignment]

    with pytest.raises(ValueError) as excinfo:
        client_for(settings)

    message = str(excinfo.value)
    assert "nope" in message
    for name in sorted(EXPECTED):
        assert name in message
    # The names are listed in sorted order.
    positions = [message.index(name) for name in sorted(EXPECTED)]
    assert positions == sorted(positions)


async def test_register_backend_allows_a_custom_client_plugin() -> None:
    original = LLM_BACKENDS["anthropic"]
    factory: BackendFactory = DummyClient
    try:
        register_backend("anthropic", factory)
        client = client_for(make_settings("anthropic"))
        assert isinstance(client, DummyClient)
        reply = await client.complete(LlmCall(prompt="?"))
        assert reply.text == "dummy"
    finally:
        register_backend("anthropic", original)
    assert LLM_BACKENDS["anthropic"] is original
    assert isinstance(client_for(make_settings("anthropic")), AnthropicClient)


def test_register_backend_adds_a_new_name_and_restores() -> None:
    name = "custom_test_backend"
    assert name not in LLM_BACKENDS
    factory: BackendFactory = DummyClient
    try:
        register_backend(name, factory)
        assert LLM_BACKENDS[name] is factory
        client = LLM_BACKENDS[name](make_settings())
        assert isinstance(client, DummyClient)
    finally:
        LLM_BACKENDS.pop(name, None)
    assert name not in LLM_BACKENDS
