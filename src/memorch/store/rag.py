import hashlib
import json
import subprocess

from memorch.contract import Memory
from memorch.store.base import MemoryStore


class RagMemoryStore(MemoryStore):
    def __init__(
        self,
        collections: list[str],
        timeout_sec: int,
        rag_bin: str = "rag",
    ) -> None:
        self.collections = list(collections)
        self.timeout_sec = timeout_sec
        self.rag_bin = rag_bin

    def retrieve(self, query: str, *, cwd: str = "", limit: int = 20) -> list[Memory]:
        if limit <= 0:
            return []
        memories = _memories_from_all_collections(
            collections=self.collections,
            query=query,
            rag_bin=self.rag_bin,
            timeout_sec=self.timeout_sec,
            limit=limit,
        )
        return _memories_with_unique_ids(memories, limit=limit)


def _memories_from_all_collections(
    *,
    collections: list[str],
    query: str,
    rag_bin: str,
    timeout_sec: int,
    limit: int,
) -> list[Memory]:
    memories: list[Memory] = []
    for collection in collections:
        memories.extend(
            _memories_from_collection(
                collection=collection,
                query=query,
                rag_bin=rag_bin,
                timeout_sec=timeout_sec,
                limit=limit,
            )
        )
    return memories


def _memories_from_collection(
    *,
    collection: str,
    query: str,
    rag_bin: str,
    timeout_sec: int,
    limit: int,
) -> list[Memory]:
    payload = _search_rag_payload(
        collection=collection,
        query=query,
        rag_bin=rag_bin,
        timeout_sec=timeout_sec,
        limit=limit,
    )
    if payload is None:
        return []
    return _memories_from_payload(payload, collection=collection)


def _search_rag_payload(
    *,
    collection: str,
    query: str,
    rag_bin: str,
    timeout_sec: int,
    limit: int,
) -> object | None:
    command = _rag_search_command(
        collection=collection,
        query=query,
        rag_bin=rag_bin,
        limit=limit,
    )
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            check=False,
            text=True,
            timeout=timeout_sec,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return _parse_rag_json_payload(completed.stdout)


def _rag_search_command(
    *,
    collection: str,
    query: str,
    rag_bin: str,
    limit: int,
) -> list[str]:
    return [
        rag_bin,
        "search",
        collection,
        query,
        "--format",
        "json",
        "--limit",
        str(limit),
    ]


def _parse_rag_json_payload(stdout: str) -> object | None:
    try:
        payload: object = json.loads(stdout)
    except json.JSONDecodeError:
        return None
    return payload


def _memories_from_payload(payload: object, *, collection: str) -> list[Memory]:
    memories: list[Memory] = []
    for item in _extract_items(payload):
        memory = _memory_from_item(item, collection=collection)
        if memory is not None:
            memories.append(memory)
    return memories


def _extract_items(payload: object) -> list[object]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("results", "items"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
    return []


def _memory_from_item(item: object, *, collection: str) -> Memory | None:
    content = _extract_content(item)
    if content is None:
        return None
    return Memory(
        id=_stable_id(collection, content=content),
        content=content,
        source=f"rag:{collection}",
        tags=_extract_tags(item),
    )


def _extract_content(item: object) -> str | None:
    if not isinstance(item, dict):
        return None
    for key in ("content", "text", "snippet"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _stable_id(collection: str, *, content: str) -> str:
    digest = hashlib.sha256(f"{collection}:{content}".encode()).hexdigest()
    return f"rag_{digest[:8]}"


def _extract_tags(item: object) -> list[str]:
    if not isinstance(item, dict):
        return []
    raw_tags = item.get("tags")
    if not isinstance(raw_tags, list):
        return []
    tags = [tag for tag in raw_tags if isinstance(tag, str) and tag]
    return list(dict.fromkeys(tags))


def _memories_with_unique_ids(memories: list[Memory], *, limit: int) -> list[Memory]:
    seen_ids: set[str] = set()
    unique_memories: list[Memory] = []
    for memory in memories:
        if memory.id in seen_ids:
            continue
        seen_ids.add(memory.id)
        unique_memories.append(memory)
    return unique_memories[:limit]
