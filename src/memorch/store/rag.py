"""RAG CLI memory store: retrieves memories via the ``rag`` subprocess."""

import hashlib
import json
import subprocess
from typing import Any

from memorch.contract import Memory
from memorch.store.base import MemoryStore


def _stable_id(collection: str, content: str) -> str:
    digest = hashlib.sha256(f"{collection}:{content}".encode()).hexdigest()
    return f"rag_{digest[:8]}"


def _extract_items(payload: Any) -> list[Any]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("results", "items"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
    return []


def _extract_content(item: Any) -> str | None:
    if not isinstance(item, dict):
        return None
    for key in ("content", "text", "snippet"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _extract_tags(item: dict[str, Any]) -> list[str]:
    raw = item.get("tags")
    if not isinstance(raw, list):
        return []
    tags = [tag for tag in raw if isinstance(tag, str) and tag]
    return list(dict.fromkeys(tags))


class RagMemoryStore(MemoryStore):
    """Retrieves memories by shelling out to the ``rag`` CLI per collection.

    Any failure for a collection -- missing binary, timeout, non-zero
    exit code, or invalid JSON output -- skips that collection silently
    so retrieval never crashes.
    """

    def __init__(self, collections: list[str], rag_bin: str = "rag", timeout_sec: int = 10) -> None:
        if isinstance(collections, str):
            self.collections: list[str] = [collections]
        else:
            self.collections = list(collections)
        self.rag_bin = rag_bin
        self.timeout_sec = timeout_sec

    def retrieve(self, query: str, *, cwd: str = "", limit: int = 20) -> list[Memory]:
        if limit <= 0:
            return []
        results: list[Memory] = []
        seen_ids: set[str] = set()
        for collection in self.collections:
            try:
                completed = subprocess.run(  # noqa: PLW1510 -- non-zero handled below
                    [
                        self.rag_bin,
                        "search",
                        collection,
                        query,
                        "--format",
                        "json",
                        "--limit",
                        str(limit),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_sec,
                )
            except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
                continue
            if getattr(completed, "returncode", 0) != 0:
                continue
            stdout: Any = getattr(completed, "stdout", "")
            if isinstance(stdout, bytes):
                stdout = stdout.decode("utf-8", errors="replace")
            if isinstance(stdout, (list, dict)):
                payload: Any = stdout
            else:
                try:
                    payload = json.loads(stdout or "")
                except (TypeError, ValueError):
                    continue
            for item in _extract_items(payload):
                content = _extract_content(item)
                if content is None:
                    continue
                memory_id = _stable_id(collection, content)
                if memory_id in seen_ids:
                    continue
                seen_ids.add(memory_id)
                tags = _extract_tags(item) if isinstance(item, dict) else []
                results.append(
                    Memory(
                        id=memory_id,
                        content=content,
                        source=f"rag:{collection}",
                        tags=tags,
                    )
                )
        return results[:limit]
