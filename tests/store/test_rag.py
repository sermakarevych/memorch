import hashlib
import json
import subprocess
from typing import Any

import pytest

from memorch.store.rag import RagMemoryStore


def _completed(stdout: str, returncode: int = 0) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        args=["rag"],
        returncode=returncode,
        stdout=stdout,
        stderr="",
    )


def _expected_id(collection: str, *, content: str) -> str:
    digest = hashlib.sha256(f"{collection}:{content}".encode()).hexdigest()
    return f"rag_{digest[:8]}"


def test_valid_json_list_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append((cmd, kwargs))
        payload = [
            {"content": "User prefers uv."},
            {"text": "Second memory."},
            {"snippet": "Third memory."},
            {"content": "", "text": "Fallback text wins."},
            {"unrelated": "no content fields"},
            "not-a-dict",
            {"content": "User prefers uv."},
        ]
        return _completed(json.dumps(payload))

    monkeypatch.setattr("memorch.store.rag.subprocess.run", fake_run)
    store = RagMemoryStore(["col1"], timeout_sec=7, rag_bin="rag")
    memories = store.retrieve("uv", limit=20)

    assert [m.content for m in memories] == [
        "User prefers uv.",
        "Second memory.",
        "Third memory.",
        "Fallback text wins.",
    ]
    assert all(m.source == "rag:col1" for m in memories)
    assert memories[0].id == _expected_id("col1", content="User prefers uv.")
    assert all(m.id.startswith("rag_") and len(m.id) == 12 for m in memories)
    assert calls == [
        (
            ["rag", "search", "col1", "uv", "--format", "json", "--limit", "20"],
            {"capture_output": True, "check": False, "text": True, "timeout": 7},
        )
    ]


def test_dict_results_and_items_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        collection = cmd[2]
        if collection == "a":
            return _completed(json.dumps({"results": [{"content": "from results"}]}))
        return _completed(json.dumps({"items": [{"content": "from items"}]}))

    monkeypatch.setattr("memorch.store.rag.subprocess.run", fake_run)
    store = RagMemoryStore(["a", "b"], timeout_sec=10)
    memories = store.retrieve("q")

    assert [(m.content, m.source) for m in memories] == [
        ("from results", "rag:a"),
        ("from items", "rag:b"),
    ]


def test_deterministic_ids_across_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return _completed(json.dumps([{"content": "stable content"}]))

    monkeypatch.setattr("memorch.store.rag.subprocess.run", fake_run)
    store = RagMemoryStore(["col"], timeout_sec=10)
    first = store.retrieve("q")
    second = store.retrieve("q")
    assert [m.id for m in first] == [m.id for m in second]


def test_missing_binary_graceful_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("rag not found")

    monkeypatch.setattr("memorch.store.rag.subprocess.run", fake_run)
    store = RagMemoryStore(
        ["col"],
        timeout_sec=10,
        rag_bin="definitely-missing-rag-bin",
    )
    assert store.retrieve("q") == []


def test_timeout_graceful_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd, timeout=kwargs.get("timeout", 10))

    monkeypatch.setattr("memorch.store.rag.subprocess.run", fake_run)
    store = RagMemoryStore(["col"], timeout_sec=10)
    assert store.retrieve("q") == []


def test_non_zero_exit_graceful_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return _completed("boom", returncode=3)

    monkeypatch.setattr("memorch.store.rag.subprocess.run", fake_run)
    store = RagMemoryStore(["col"], timeout_sec=10)
    assert store.retrieve("q") == []


def test_invalid_json_graceful_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return _completed("this is not json {")

    monkeypatch.setattr("memorch.store.rag.subprocess.run", fake_run)
    store = RagMemoryStore(["col"], timeout_sec=10)
    assert store.retrieve("q") == []


def test_unexpected_json_shape_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return _completed(json.dumps({"unexpected": 123}))

    monkeypatch.setattr("memorch.store.rag.subprocess.run", fake_run)
    store = RagMemoryStore(["col"], timeout_sec=10)
    assert store.retrieve("q") == []


def test_failing_collection_skipped_others_returned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[2] == "bad":
            return _completed("err", returncode=1)
        return _completed(json.dumps([{"content": "good memory"}]))

    monkeypatch.setattr("memorch.store.rag.subprocess.run", fake_run)
    store = RagMemoryStore(["bad", "good"], timeout_sec=10)
    memories = store.retrieve("q")
    assert [m.content for m in memories] == ["good memory"]
    assert memories[0].source == "rag:good"


def test_limit_applied_across_collections(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return _completed(json.dumps([{"content": f"{cmd[2]} one"}, {"content": f"{cmd[2]} two"}]))

    monkeypatch.setattr("memorch.store.rag.subprocess.run", fake_run)
    store = RagMemoryStore(["a", "b"], timeout_sec=10)
    memories = store.retrieve("q", limit=3)
    assert [m.content for m in memories] == ["a one", "a two", "b one"]


def test_tags_preserved_from_item(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return _completed(json.dumps([{"content": "tagged", "tags": ["python", "safety"]}]))

    monkeypatch.setattr("memorch.store.rag.subprocess.run", fake_run)
    store = RagMemoryStore(["col"], timeout_sec=10)
    memories = store.retrieve("q")
    assert memories[0].tags == ["python", "safety"]


def test_no_collections_returns_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise AssertionError("subprocess.run must not be called")

    monkeypatch.setattr("memorch.store.rag.subprocess.run", fake_run)
    store = RagMemoryStore([], timeout_sec=10)
    assert store.retrieve("q") == []
