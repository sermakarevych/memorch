from collections.abc import Sequence

from memorch.contract import Memory
from memorch.settings.model import StoreSettings
from memorch.store.base import MemoryStore
from memorch.store.markdown import MarkdownMemoryStore
from memorch.store.rag import RagMemoryStore
from memorch.store.state import FileStateStore


class CompositeMemoryStore(MemoryStore):
    def __init__(self, stores: Sequence[MemoryStore] = ()) -> None:
        self.stores: list[MemoryStore] = list(stores)

    def retrieve(self, query: str, *, cwd: str = "", limit: int = 20) -> list[Memory]:
        if limit <= 0:
            return []
        memories = _memories_from_child_stores(
            stores=self.stores,
            query=query,
            cwd=cwd,
            limit=limit,
        )
        return _memories_with_unique_ids(memories, limit=limit)


def store_for(settings: StoreSettings) -> MemoryStore:
    if settings.backend == "rag":
        return _rag_store_for(settings)
    if settings.backend == "composite":
        return CompositeMemoryStore(
            [
                _markdown_store_for(settings),
                _rag_store_for(settings),
            ]
        )
    return _markdown_store_for(settings)


def state_store_for(settings: StoreSettings) -> FileStateStore:
    return FileStateStore(settings.resolved_state_dir())


def _memories_from_child_stores(
    *,
    stores: Sequence[MemoryStore],
    query: str,
    cwd: str,
    limit: int,
) -> list[Memory]:
    memories: list[Memory] = []
    for store in stores:
        memories.extend(store.retrieve(query, cwd=cwd, limit=limit))
    return memories


def _memories_with_unique_ids(memories: list[Memory], *, limit: int) -> list[Memory]:
    seen_ids: set[str] = set()
    unique_memories: list[Memory] = []
    for memory in memories:
        if memory.id in seen_ids:
            continue
        seen_ids.add(memory.id)
        unique_memories.append(memory)
    return unique_memories[:limit]


def _markdown_store_for(settings: StoreSettings) -> MarkdownMemoryStore:
    return MarkdownMemoryStore(settings.resolved_memory_dirs())


def _rag_store_for(settings: StoreSettings) -> RagMemoryStore:
    return RagMemoryStore(
        list(settings.rag_collections),
        timeout_sec=settings.rag_timeout_sec,
    )
