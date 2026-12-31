"""Offline tests for MarkdownMemoryStore."""

import hashlib
from pathlib import Path

from memorch.store.markdown import MarkdownMemoryStore


def _expected_id(file_path: Path, heading_or_index: str) -> str:
    digest = hashlib.sha256(f"{file_path}:{heading_or_index}".encode()).hexdigest()
    return f"m_{digest[:8]}"


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_section_splitting_by_level2_headings(tmp_path: Path) -> None:
    mem_dir = tmp_path / "memories"
    file_path = _write(
        mem_dir / "prefs.md",
        "# Title\n"
        "Intro preamble that should be discarded.\n\n"
        "## Python\n"
        "User prefers Python 3.13 with uv.\n\n"
        "## Safety\n"
        "Never commit secrets.\n",
    )
    store = MarkdownMemoryStore([mem_dir])
    memories = store.retrieve("anything")

    assert len(memories) == 2
    assert memories[0].content == "User prefers Python 3.13 with uv."
    assert memories[1].content == "Never commit secrets."
    assert memories[0].source == str(file_path)
    assert memories[1].source == str(file_path)
    assert memories[0].id == _expected_id(file_path, "Python")
    assert memories[1].id == _expected_id(file_path, "Safety")


def test_whole_file_fallback_without_headings(tmp_path: Path) -> None:
    mem_dir = tmp_path / "memories"
    file_path = _write(mem_dir / "note.md", "\n  Just one memory about cats.  \n\n")
    store = MarkdownMemoryStore([mem_dir])
    memories = store.retrieve("cats")

    assert len(memories) == 1
    assert memories[0].content == "Just one memory about cats."
    assert memories[0].id == _expected_id(file_path, "0")


def test_empty_sections_are_ignored(tmp_path: Path) -> None:
    mem_dir = tmp_path / "memories"
    _write(
        mem_dir / "notes.md",
        "## Empty\n\n\n## Full\nSome real content.\n\n## AlsoEmpty\n",
    )
    store = MarkdownMemoryStore([mem_dir])
    memories = store.retrieve("content")

    assert [m.content for m in memories] == ["Some real content."]


def test_empty_file_yields_no_memories(tmp_path: Path) -> None:
    mem_dir = tmp_path / "memories"
    _write(mem_dir / "blank.md", "   \n\n")
    store = MarkdownMemoryStore([mem_dir])
    assert store.retrieve("anything") == []


def test_deterministic_ids_across_calls(tmp_path: Path) -> None:
    mem_dir = tmp_path / "memories"
    _write(mem_dir / "a.md", "## One\nfirst\n\n## Two\nsecond\n")
    store = MarkdownMemoryStore([mem_dir])

    first = store.retrieve("first")
    second = store.retrieve("first")

    assert [m.id for m in first] == [m.id for m in second]
    assert all(m.id.startswith("m_") and len(m.id) == 10 for m in first)


def test_tag_extraction_deduplicated_and_sorted(tmp_path: Path) -> None:
    mem_dir = tmp_path / "memories"
    _write(
        mem_dir / "tagged.md",
        "## Tagged\nLoves #python and #safety, repeats #python, also #uv-tools.\n",
    )
    store = MarkdownMemoryStore([mem_dir])
    memories = store.retrieve("python")

    assert len(memories) == 1
    assert memories[0].tags == ["python", "safety", "uv-tools"]


def test_no_tags_yields_empty_list(tmp_path: Path) -> None:
    mem_dir = tmp_path / "memories"
    _write(mem_dir / "plain.md", "## Plain\nNothing tagged here.\n")
    store = MarkdownMemoryStore([mem_dir])
    memories = store.retrieve("plain")
    assert memories[0].tags == []


def test_query_token_ranking_and_limit(tmp_path: Path) -> None:
    mem_dir = tmp_path / "memories"
    _write(mem_dir / "b.md", "## Cats\nUser likes cats and dogs.\n")
    _write(mem_dir / "a.md", "## Python\nUser uses python with uv for packaging.\n")
    _write(mem_dir / "c.md", "## Cooking\nUser enjoys cooking pasta.\n")
    store = MarkdownMemoryStore([mem_dir])

    memories = store.retrieve("python uv")

    assert memories[0].content == "User uses python with uv for packaging."
    # Zero-overlap memories keep deterministic path/section order after it.
    assert memories[1].content == "User likes cats and dogs."

    limited = store.retrieve("python uv", limit=1)
    assert len(limited) == 1
    assert limited[0].content == memories[0].content


def test_ranking_is_case_insensitive(tmp_path: Path) -> None:
    mem_dir = tmp_path / "memories"
    _write(mem_dir / "a.md", "## Misc\nNothing relevant here.\n")
    _write(mem_dir / "b.md", "## Misc\nPYTHON and UV everywhere.\n")
    store = MarkdownMemoryStore([mem_dir])

    memories = store.retrieve("Python UV")

    assert memories[0].content == "PYTHON and UV everywhere."


def test_cwd_memorch_memories_pickup(tmp_path: Path) -> None:
    project = tmp_path / "project"
    _write(project / ".memorch" / "memories" / "cwd.md", "## Local\nLocal cwd memory.\n")
    store = MarkdownMemoryStore([tmp_path / "missing"])

    memories = store.retrieve("local", cwd=str(project))

    assert [m.content for m in memories] == ["Local cwd memory."]


def test_cwd_dir_excluded_when_include_cwd_dir_false(tmp_path: Path) -> None:
    project = tmp_path / "project"
    _write(project / ".memorch" / "memories" / "cwd.md", "## Local\nLocal cwd memory.\n")
    store = MarkdownMemoryStore([], include_cwd_dir=False)

    assert store.retrieve("local", cwd=str(project)) == []


def test_cwd_dir_not_scanned_when_cwd_empty(tmp_path: Path) -> None:
    project = tmp_path / "project"
    _write(project / ".memorch" / "memories" / "cwd.md", "## Local\nLocal cwd memory.\n")
    store = MarkdownMemoryStore([])

    assert store.retrieve("local") == []
    assert store.retrieve("local", cwd="") == []


def test_missing_directories_handled_gracefully(tmp_path: Path) -> None:
    store = MarkdownMemoryStore([tmp_path / "does-not-exist", tmp_path / "also-missing"])
    assert store.retrieve("anything", cwd=str(tmp_path / "nope")) == []


def test_recursive_scan_sorted_order(tmp_path: Path) -> None:
    mem_dir = tmp_path / "memories"
    _write(mem_dir / "sub" / "deep.md", "## Deep\ndeep content\n")
    _write(mem_dir / "top.md", "## Top\ntop content\n")
    store = MarkdownMemoryStore([mem_dir])

    memories = store.retrieve("")

    contents = {m.content for m in memories}
    assert contents == {"deep content", "top content"}
    # Empty query: deterministic scan order (sorted paths) is preserved.
    assert [m.content for m in memories] == ["deep content", "top content"]


def test_non_markdown_files_ignored(tmp_path: Path) -> None:
    mem_dir = tmp_path / "memories"
    _write(mem_dir / "note.txt", "## Text\nshould not appear\n")
    _write(mem_dir / "note.md", "## Real\nreal content\n")
    store = MarkdownMemoryStore([mem_dir])

    memories = store.retrieve("content")
    assert [m.content for m in memories] == ["real content"]


def test_non_positive_limit_returns_empty(tmp_path: Path) -> None:
    mem_dir = tmp_path / "memories"
    _write(mem_dir / "a.md", "## One\ncontent\n")
    store = MarkdownMemoryStore([mem_dir])
    assert store.retrieve("content", limit=0) == []
