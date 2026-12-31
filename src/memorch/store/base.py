"""Abstract memory retrieval and per-session state persistence contracts."""

from abc import ABC, abstractmethod
from typing import Protocol

from memorch.contract import Memory, SessionPlanState


class MemoryStore(ABC):
    """Retrieves candidate long-term memories for a user prompt."""

    @abstractmethod
    def retrieve(self, query: str, *, cwd: str = "", limit: int = 20) -> list[Memory]:
        """Return up to `limit` candidate memories relevant to `query`."""


class StateStore(Protocol):
    """Persists per-session MemOrch plans between pre and post hooks."""

    def save(self, state: SessionPlanState) -> None:
        """Persist `state` keyed by `state.session_id`."""
        ...

    def load(self, session_id: str) -> SessionPlanState | None:
        """Load the latest persisted state for `session_id`, or None if missing."""
        ...

    def delete(self, session_id: str) -> None:
        """Remove persisted state for `session_id` if present."""
        ...
