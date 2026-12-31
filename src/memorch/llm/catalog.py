from collections.abc import Callable

import httpx

from memorch.llm.anthropic import AnthropicClient
from memorch.llm.claude_cli import ClaudeCliClient
from memorch.llm.client import LlmCall, LlmClient, LlmReply
from memorch.llm.openai_compat import OpenAICompatClient
from memorch.llm.opencode_cli import OpencodeCliClient
from memorch.llm.opencode_http import OpencodeHttpClient
from memorch.settings.model import LlmSettings

BackendFactory = Callable[[LlmSettings], LlmClient]


def client_for(settings: LlmSettings) -> LlmClient:
    factory = LLM_BACKENDS.get(settings.backend)
    if factory is None:
        known = ", ".join(sorted(LLM_BACKENDS))
        raise ValueError(f"unknown LLM backend {settings.backend!r}; known backends: {known}")
    return factory(settings)


class AutoOpencodeClient(LlmClient):
    def __init__(
        self, settings: LlmSettings, *, http_client: LlmClient, cli_client: LlmClient
    ) -> None:
        self.settings = settings
        self.http_client = http_client
        self.cli_client = cli_client

    async def complete(self, call: LlmCall) -> LlmReply:
        if await self._is_http_reachable():
            return await self.http_client.complete(call)
        return await self.cli_client.complete(call)

    async def _is_http_reachable(self) -> bool:
        is_reachable = getattr(self.http_client, "is_reachable", None)
        if not callable(is_reachable):
            return False
        try:
            return bool(await is_reachable(self.settings.http_probe_sec))
        except httpx.HTTPError:
            return False


def _make_auto_opencode_client(settings: LlmSettings) -> LlmClient:
    return AutoOpencodeClient(
        settings,
        http_client=OpencodeHttpClient(settings),
        cli_client=OpencodeCliClient(settings),
    )


LLM_BACKENDS: dict[str, BackendFactory] = {
    "auto": _make_auto_opencode_client,
    "opencode_http": OpencodeHttpClient,
    "opencode_cli": OpencodeCliClient,
    "claude_cli": ClaudeCliClient,
    "openai_compat": OpenAICompatClient,
    "anthropic": AnthropicClient,
}


def register_backend(name: str, factory: BackendFactory) -> None:
    LLM_BACKENDS[name] = factory
