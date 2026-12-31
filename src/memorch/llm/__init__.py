"""LLM judge layer: pluggable judge clients behind one contract."""

from memorch.llm.anthropic import AnthropicClient
from memorch.llm.catalog import (
    LLM_BACKENDS,
    AutoOpencodeClient,
    BackendFactory,
    client_for,
    register_backend,
)
from memorch.llm.claude_cli import ClaudeCliClient
from memorch.llm.client import BadOutput, LlmCall, LlmClient, LlmError, LlmReply
from memorch.llm.openai_compat import OpenAICompatClient
from memorch.llm.opencode_cli import OpencodeCliClient
from memorch.llm.opencode_http import OpencodeHttpClient

__all__ = [
    "LLM_BACKENDS",
    "AnthropicClient",
    "AutoOpencodeClient",
    "BackendFactory",
    "BadOutput",
    "ClaudeCliClient",
    "LlmCall",
    "LlmClient",
    "LlmError",
    "LlmReply",
    "OpenAICompatClient",
    "OpencodeCliClient",
    "OpencodeHttpClient",
    "client_for",
    "register_backend",
]
