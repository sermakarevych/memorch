"""LLM judge layer: OpenCode HTTP/CLI clients behind one contract."""

from memorch.llm.catalog import AutoOpencodeClient, client_for
from memorch.llm.client import BadOutput, LlmCall, LlmClient, LlmError, LlmReply
from memorch.llm.opencode_cli import OpencodeCliClient
from memorch.llm.opencode_http import OpencodeHttpClient

__all__ = [
    "AutoOpencodeClient",
    "BadOutput",
    "LlmCall",
    "LlmClient",
    "LlmError",
    "LlmReply",
    "OpencodeCliClient",
    "OpencodeHttpClient",
    "client_for",
]
