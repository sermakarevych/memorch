"""Backend selection for the LLM judge clients."""

from collections.abc import Callable
from typing import Any

from memorch.llm.anthropic import AnthropicClient
from memorch.llm.claude_cli import ClaudeCliClient
from memorch.llm.client import LlmCall, LlmClient, LlmReply
from memorch.llm.openai_compat import OpenAICompatClient
from memorch.llm.opencode_cli import OpencodeCliClient
from memorch.llm.opencode_http import OpencodeHttpClient
from memorch.settings.model import LlmSettings

BackendFactory = Callable[[LlmSettings], LlmClient]


class AutoOpencodeClient(LlmClient):
    """HTTP when the opencode server answers, otherwise the standalone CLI."""

    def __init__(
        self,
        settings: LlmSettings | LlmClient | None = None,
        http_client: LlmClient | None = None,
        cli_client: LlmClient | None = None,
        *,
        http: LlmClient | None = None,
        cli: LlmClient | None = None,
    ) -> None:
        # Tolerate AutoOpencodeClient(http_client, cli_client) positional wiring.
        resolved_http = http_client or http
        resolved_cli = cli_client or cli
        resolved_settings: LlmSettings | None = None
        if isinstance(settings, LlmSettings):
            resolved_settings = settings
        elif settings is not None:
            # The first positional argument is a client, not settings.
            if resolved_cli is None and resolved_http is not None:
                resolved_cli = resolved_http
                resolved_http = settings
            elif resolved_http is None:
                resolved_http = settings
        if resolved_settings is None:
            for candidate in (resolved_http, resolved_cli):
                candidate_settings: Any = getattr(candidate, "settings", None)
                if isinstance(candidate_settings, LlmSettings):
                    resolved_settings = candidate_settings
                    break
        self.settings = resolved_settings or LlmSettings()
        self._http_client: LlmClient = resolved_http or OpencodeHttpClient(self.settings)
        self._cli_client: LlmClient = resolved_cli or OpencodeCliClient(self.settings)
        self.http_client = self._http_client
        self.cli_client = self._cli_client

    async def complete(self, call: LlmCall) -> LlmReply:
        reachable = False
        is_reachable = getattr(self._http_client, "is_reachable", None)
        if callable(is_reachable):
            try:
                reachable = bool(await is_reachable(self.settings.http_probe_sec))
            except Exception:  # noqa: BLE001 - fall back to the CLI on any probe failure
                reachable = False
        client = self._http_client if reachable else self._cli_client
        return await client.complete(call)


LLM_BACKENDS: dict[str, BackendFactory] = {
    "auto": AutoOpencodeClient,
    "opencode_http": OpencodeHttpClient,
    "opencode_cli": OpencodeCliClient,
    "claude_cli": ClaudeCliClient,
    "openai_compat": OpenAICompatClient,
    "anthropic": AnthropicClient,
}


def register_backend(name: str, factory: BackendFactory) -> None:
    """Plug in a custom judge backend without modifying memorch."""
    LLM_BACKENDS[name] = factory


def client_for(settings: LlmSettings | None = None) -> LlmClient:
    """The judge client for the configured backend."""
    if settings is None:
        settings = LlmSettings()
    factory = LLM_BACKENDS.get(settings.backend)
    if factory is None:
        known = ", ".join(sorted(LLM_BACKENDS))
        raise ValueError(f"unknown LLM backend {settings.backend!r}; known backends: {known}")
    return factory(settings)
