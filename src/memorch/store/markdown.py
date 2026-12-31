"""Markdown-file memory store: scans ``*.md`` files split by ``##`` headings."""

import hashlib
import re
from pathlib import Path

from memorch.contract import Memory
from memorch.store.base import MemoryStore

_HASHTAG_RE = re.compile(r"#([\w-]+)")
_TOKEN_RE = re.compile(r"\w+")


def _stable_id(file_path: Path, heading_or_index: str) -> str:
    digest = hashlib.sha256(f"{file_path}:{heading_or_index}".encode()).hexdigest()
    return f"m_{digest[:8]}"


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def _extract_tags(content: str) -> list[str]:
    return sorted(set(_HASHTAG_RE.findall(content)))


def _split_sections(text: str) -> list[tuple[str, str, str]]:
    """Split markdown into ``(heading_or_index, heading, content)`` sections.

    Sections are delimited by level-2 headings (lines starting with
    ``"## "``). The heading line itself is not part of the content.
    Text before the first heading is discarded when headings exist.
    When there are no level-2 headings the whole (stripped) file is a
    single section keyed by index ``"0"``. Empty sections are ignored.
    """
    lines = text.splitlines()
    if not any(line.startswith("## ") for line in lines):
        content = text.strip()
        return [("0", "", content)] if content else []

    raw_sections: list[tuple[str, list[str]]] = []
    heading: str | None = None
    body: list[str] = []
    for line in lines:
        if line.startswith("## "):
            if heading is not None:
                raw_sections.append((heading, body))
            heading = line[3:].strip()
            body = []
        elif heading is not None:
            body.append(line)
        # Lines before the first heading (preamble/title) are discarded.
    if heading is not None:
        raw_sections.append((heading, body))

    sections: list[tuple[str, str, str]] = []
    for heading_text, body_lines in raw_sections:
        content = "\n".join(body_lines).strip()
        if content:
            sections.append((heading_text, heading_text, content))
    return sections


class MarkdownMemoryStore(MemoryStore):
    """Retrieves memories from markdown files on disk.

    Scans each configured directory recursively for ``*.md`` files in
    sorted order, splitting each file into sections by level-2 headings.
    When ``include_cwd_dir`` is true and a non-empty ``cwd`` is passed to
    :meth:`retrieve`, the ``<cwd>/.memorch/memories`` directory is also
    scanned. Missing directories are silently ignored.
    """

    def __init__(self, memory_dirs: list[Path], include_cwd_dir: bool = True) -> None:
        if isinstance(memory_dirs, (str, Path)):
            self.memory_dirs: list[Path] = [Path(memory_dirs)]
        else:
            self.memory_dirs = [Path(d) for d in memory_dirs]
        self.include_cwd_dir = include_cwd_dir

    def retrieve(self, query: str, *, cwd: str = "", limit: int = 20) -> list[Memory]:
        if limit <= 0:
            return []
        dirs = list(self.memory_dirs)
        if self.include_cwd_dir and cwd:
            dirs.append(Path(cwd) / ".memorch" / "memories")

        query_tokens = _tokens(query)
        scored: list[tuple[int, int, Memory]] = []
        seen_files: set[Path] = set()
        order = 0
        for directory in dirs:
            if directory.is_file():
                file_paths = [directory] if directory.suffix == ".md" else []
            elif directory.is_dir():
                file_paths = sorted(directory.rglob("*.md"))
            else:
                continue
            for file_path in file_paths:
                try:
                    resolved = file_path.resolve()
                except OSError:
                    continue
                if resolved in seen_files or not file_path.is_file():
                    continue
                seen_files.add(resolved)
                try:
                    text = file_path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                for heading_or_index, heading_text, content in _split_sections(text):
                    scoring_text = f"{heading_text} {content}" if heading_text else content
                    memory = Memory(
                        id=_stable_id(file_path, heading_or_index),
                        content=content,
                        source=str(file_path),
                        tags=_extract_tags(scoring_text),
                    )
                    score = len(query_tokens & _tokens(scoring_text)) if query_tokens else 0
                    scored.append((-score, order, memory))
                    order += 1

        scored.sort(key=lambda item: (item[0], item[1]))
        return [memory for _, _, memory in scored[:limit]]
