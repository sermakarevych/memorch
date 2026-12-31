"""Offline test doubles for LLM judge, memory store, and session state store."""

from collections.abc import Callable
from typing import Any

from memorch.contract import Memory, SessionPlanState
from memorch.llm.client import LlmCall, LlmClient, LlmError, LlmReply
from memorch.store.base import MemoryStore


class FakeLlmClient(LlmClient):
    """Scripted or callback-driven offline LLM double."""

    def __init__(
        self,
        replies: list[dict[str, Any] | LlmReply | Exception] | None = None,
        handler: Callable[[LlmCall], dict[str, Any] | LlmReply] | None = None,
    ) -> None:
        self._replies: list[dict[str, Any] | LlmReply | Exception] = list(replies or [])
        self._handler = handler
        self.calls: list[LlmCall] = []

    def push(self, item: dict[str, Any] | LlmReply | Exception) -> None:
        self._replies.append(item)

    async def complete(self, call: LlmCall) -> LlmReply:
        self.calls.append(call)
        if self._handler is not None:
            result = self._handler(call)
            if isinstance(result, LlmReply):
                return result
            return LlmReply(output=result, model=call.model or "fake-muse")
        if not self._replies:
            raise LlmError("FakeLlmClient has no scripted replies left")
        nxt = self._replies.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        if isinstance(nxt, LlmReply):
            return nxt
        return LlmReply(output=nxt, model=call.model or "fake-muse")


class FakeMemoryStore(MemoryStore):
    """In-memory store returning fixed candidate memories."""

    def __init__(self, memories: list[Memory] | None = None) -> None:
        self.memories = list(memories or [])
        self.queries: list[str] = []

    def retrieve(self, query: str, *, cwd: str = "", limit: int = 20) -> list[Memory]:
        self.queries.append(query)
        return self.memories[:limit]


class InMemoryStateStore:
    """In-memory StateStore double."""

    def __init__(self) -> None:
        self.states: dict[str, SessionPlanState] = {}

    def save(self, state: SessionPlanState) -> None:
        self.states[state.session_id] = state

    def load(self, session_id: str) -> SessionPlanState | None:
        return self.states.get(session_id)

    def delete(self, session_id: str) -> None:
        self.states.pop(session_id, None)
