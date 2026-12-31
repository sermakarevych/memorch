from abc import ABC, abstractmethod
from typing import Protocol

from memorch.contract import Memory, SessionPlanState


class MemoryStore(ABC):
    @abstractmethod
    def retrieve(self, query: str, *, cwd: str = "", limit: int = 20) -> list[Memory]: ...


class StateStore(Protocol):
    def save(self, state: SessionPlanState) -> None: ...

    def load(self, session_id: str) -> SessionPlanState | None: ...

    def delete(self, session_id: str) -> None: ...
