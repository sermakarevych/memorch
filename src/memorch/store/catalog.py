"""Composite memory store and settings-driven store factories."""

from collections.abc import Sequence

from memorch.contract import Memory
from memorch.settings.model import StoreSettings
from memorch.store.base import MemoryStore
from memorch.store.markdown import MarkdownMemoryStore
from memorch.store.rag import RagMemoryStore
from memorch.store.state import FileStateStore


class CompositeMemoryStore(MemoryStore):
    """Runs child stores in order, deduplicating by ``Memory.id``."""

    def __init__(
        self,
        stores: Sequence[MemoryStore] | MemoryStore = (),
        *extra_stores: MemoryStore,
        children: Sequence[MemoryStore] | MemoryStore | None = None,
    ) -> None:
        combined: list[MemoryStore] = []
        if isinstance(stores, MemoryStore):
            combined.append(stores)
        else:
            combined.extend(stores)
        combined.extend(extra_stores)
        if children is not None:
            if isinstance(children, MemoryStore):
                combined.append(children)
            else:
                combined.extend(children)
        self.stores: list[MemoryStore] = combined
        self.children: list[MemoryStore] = combined

    def retrieve(self, query: str, *, cwd: str = "", limit: int = 20) -> list[Memory]:
        if limit <= 0:
            return []
        results: list[Memory] = []
        seen_ids: set[str] = set()
        for store in self.stores:
            try:
                memories = store.retrieve(query, cwd=cwd, limit=limit)
            except Exception:
                continue
            for memory in memories:
                if memory.id in seen_ids:
                    continue
                seen_ids.add(memory.id)
                results.append(memory)
        return results[:limit]


def store_for(settings: StoreSettings) -> MemoryStore:
    """Build the memory store selected by ``settings.backend``."""
    if settings.backend == "markdown":
        return MarkdownMemoryStore(settings.resolved_memory_dirs())
    if settings.backend == "rag":
        return RagMemoryStore(list(settings.rag_collections))
    return CompositeMemoryStore(
        [
            MarkdownMemoryStore(settings.resolved_memory_dirs()),
            RagMemoryStore(list(settings.rag_collections)),
        ]
    )


def state_store_for(settings: StoreSettings) -> FileStateStore:
    """Build the file-backed session state store for ``settings``."""
    return FileStateStore(settings.resolved_state_dir())
