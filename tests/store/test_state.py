from pathlib import Path

from memorch.contract import Memory, MemoryPlan, SessionPlanState
from memorch.settings.model import StoreSettings
from memorch.store.catalog import CompositeMemoryStore, state_store_for, store_for
from memorch.store.markdown import MarkdownMemoryStore
from memorch.store.rag import RagMemoryStore
from memorch.store.state import FileStateStore, sanitize_session_id
from tests.fakes import FakeMemoryStore


def _state(session_id: str = "sess-1") -> SessionPlanState:
    return SessionPlanState(
        session_id=session_id,
        harness="test-harness",
        prompt="hello memorch",
        memories=[Memory(id="m1", content="a memory", source="a.md", tags=["python"])],
        plan=MemoryPlan(active=["m1"], rationale="relevant"),
        revisions=2,
    )


def test_save_load_delete_round_trip(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    store = FileStateStore(state_dir)
    original = _state()

    store.save(original)
    loaded = store.load("sess-1")

    assert loaded == original
    assert (state_dir / "sess-1.json").is_file()

    store.delete("sess-1")
    assert store.load("sess-1") is None
    assert not (state_dir / "sess-1.json").exists()


def test_save_creates_state_dir_and_overwrites(tmp_path: Path) -> None:
    state_dir = tmp_path / "nested" / "state"
    store = FileStateStore(state_dir)

    store.save(_state())
    updated = _state()
    updated.revisions = 5
    store.save(updated)

    loaded = store.load("sess-1")
    assert loaded is not None
    assert loaded.revisions == 5


def test_save_is_atomic_no_temp_files_left(tmp_path: Path) -> None:
    store = FileStateStore(tmp_path / "state")
    store.save(_state())

    leftovers = [p for p in (tmp_path / "state").iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []
    assert [p.name for p in (tmp_path / "state").iterdir()] == ["sess-1.json"]


def test_load_missing_returns_none(tmp_path: Path) -> None:
    store = FileStateStore(tmp_path / "state")
    assert store.load("nope") is None


def test_delete_missing_is_no_op(tmp_path: Path) -> None:
    store = FileStateStore(tmp_path / "state")
    store.delete("nope")
    assert store.load("nope") is None


def test_corrupt_json_returns_none(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    store = FileStateStore(state_dir)
    store.save(_state())
    (state_dir / "sess-1.json").write_text("{ not valid json", encoding="utf-8")

    assert store.load("sess-1") is None


def test_sanitize_session_id() -> None:
    assert sanitize_session_id("abc XYZ-1_2.3") == "abc_XYZ-1_2.3"
    assert sanitize_session_id("../../evil") == ".._.._evil"
    assert sanitize_session_id("a/b\\c:d*e") == "a_b_c_d_e"
    assert sanitize_session_id("plain-session.1_2") == "plain-session.1_2"


def test_unsafe_session_id_sanitized_on_disk(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    store = FileStateStore(state_dir)
    unsafe = "../evil session/x"

    store.save(_state(session_id=unsafe))

    expected = state_dir / ".._evil_session_x.json"
    assert expected.is_file()
    assert not (tmp_path / "evil session").exists()
    loaded = store.load(unsafe)
    assert loaded is not None
    assert loaded.session_id == unsafe

    store.delete(unsafe)
    assert not expected.exists()
    assert store.load(unsafe) is None


def test_store_for_markdown_backend(tmp_path: Path) -> None:
    mem_dir = tmp_path / "memories"
    mem_dir.mkdir()
    (mem_dir / "n.md").write_text("## N\nmarkdown memory\n", encoding="utf-8")
    settings = StoreSettings(
        backend="markdown",
        memory_dirs=[str(mem_dir)],
        state_dir=str(tmp_path / "state"),
    )

    store = store_for(settings)

    assert isinstance(store, MarkdownMemoryStore)
    assert [m.content for m in store.retrieve("markdown")] == ["markdown memory"]


def test_store_for_rag_backend() -> None:
    settings = StoreSettings(
        backend="rag",
        rag_collections=["col-a", "col-b"],
        rag_timeout_sec=3,
    )

    store = store_for(settings)

    assert isinstance(store, RagMemoryStore)
    assert store.collections == ["col-a", "col-b"]
    assert store.timeout_sec == settings.rag_timeout_sec


def test_store_for_composite_backend(tmp_path: Path) -> None:
    settings = StoreSettings(
        backend="composite",
        memory_dirs=[str(tmp_path / "memories")],
        rag_collections=["col"],
        rag_timeout_sec=4,
        state_dir=str(tmp_path / "state"),
    )

    store = store_for(settings)

    assert isinstance(store, CompositeMemoryStore)
    assert isinstance(store.stores[0], MarkdownMemoryStore)
    rag_store = store.stores[1]
    assert isinstance(rag_store, RagMemoryStore)
    assert rag_store.timeout_sec == settings.rag_timeout_sec


def test_state_store_for(tmp_path: Path) -> None:
    settings = StoreSettings(state_dir=str(tmp_path / "sessions"))

    store = state_store_for(settings)

    assert isinstance(store, FileStateStore)
    assert store.state_dir == settings.resolved_state_dir()
    store.save(_state())
    assert store.load("sess-1") == _state()


def test_composite_deduplicates_by_id_first_wins() -> None:
    first = Memory(id="dup", content="first version", source="a")
    second = Memory(id="other", content="other memory", source="b")
    shadowed = Memory(id="dup", content="shadowed duplicate", source="c")
    store_a = FakeMemoryStore([first, second])
    store_b = FakeMemoryStore([shadowed])
    composite = CompositeMemoryStore([store_a, store_b])

    memories = composite.retrieve("q", cwd="/somewhere", limit=20)

    assert [m.content for m in memories] == ["first version", "other memory"]
    assert store_a.queries == ["q"]
    assert store_b.queries == ["q"]


def test_composite_respects_limit_and_order() -> None:
    store_a = FakeMemoryStore([Memory(id="1", content="one"), Memory(id="2", content="two")])
    store_b = FakeMemoryStore([Memory(id="3", content="three")])
    composite = CompositeMemoryStore([store_a, store_b])

    memories = composite.retrieve("q", limit=2)

    assert [m.id for m in memories] == ["1", "2"]


def test_composite_empty_children() -> None:
    composite = CompositeMemoryStore([])
    assert composite.retrieve("q") == []
