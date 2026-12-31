import hashlib
import re
from pathlib import Path

from memorch.contract import Memory
from memorch.store.base import MemoryStore

_HASHTAG_RE = re.compile(r"#([\w-]+)")
_TOKEN_RE = re.compile(r"\w+")


class MarkdownMemoryStore(MemoryStore):
    def __init__(self, memory_dirs: list[Path], *, include_cwd_dir: bool = True) -> None:
        self.memory_dirs = list(memory_dirs)
        self.include_cwd_dir = include_cwd_dir

    def retrieve(self, query: str, *, cwd: str = "", limit: int = 20) -> list[Memory]:
        if limit <= 0:
            return []
        directories = _candidate_directories(
            self.memory_dirs,
            include_cwd_dir=self.include_cwd_dir,
            cwd=cwd,
        )
        file_paths = _markdown_files(directories)
        parsed_memories = _parse_file_memories(file_paths)
        return _rank_memories(parsed_memories, query=query, limit=limit)


def _candidate_directories(
    memory_dirs: list[Path],
    *,
    include_cwd_dir: bool,
    cwd: str,
) -> list[Path]:
    directories = list(memory_dirs)
    if include_cwd_dir and cwd:
        directories.append(Path(cwd) / ".memorch" / "memories")
    return directories


def _markdown_files(directories: list[Path]) -> list[Path]:
    seen_files: set[Path] = set()
    file_paths: list[Path] = []
    for directory in directories:
        for file_path in _files_in_directory(directory):
            if not file_path.is_file():
                continue
            resolved = _resolved_path_or_none(file_path)
            if resolved is None or resolved in seen_files:
                continue
            seen_files.add(resolved)
            file_paths.append(file_path)
    return file_paths


def _files_in_directory(directory: Path) -> list[Path]:
    if directory.is_file():
        return [directory] if directory.suffix == ".md" else []
    if directory.is_dir():
        return sorted(directory.rglob("*.md"))
    return []


def _resolved_path_or_none(file_path: Path) -> Path | None:
    try:
        return file_path.resolve()
    except OSError:
        return None


def _parse_file_memories(file_paths: list[Path]) -> list[tuple[Memory, str]]:
    parsed_memories: list[tuple[Memory, str]] = []
    for file_path in file_paths:
        text = _read_markdown_text(file_path)
        if text is None:
            continue
        parsed_memories.extend(_memories_from_markdown_text(file_path, text))
    return parsed_memories


def _read_markdown_text(file_path: Path) -> str | None:
    try:
        return file_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _memories_from_markdown_text(
    file_path: Path,
    text: str,
) -> list[tuple[Memory, str]]:
    memories: list[tuple[Memory, str]] = []
    for heading_or_index, heading_text, content in _split_sections(text):
        memories.append(
            _memory_from_section(
                file_path=file_path,
                heading_or_index=heading_or_index,
                heading_text=heading_text,
                content=content,
            )
        )
    return memories


def _memory_from_section(
    *,
    file_path: Path,
    heading_or_index: str,
    heading_text: str,
    content: str,
) -> tuple[Memory, str]:
    scoring_text = f"{heading_text} {content}" if heading_text else content
    memory = Memory(
        id=_stable_id(file_path, heading_or_index=heading_or_index),
        content=content,
        source=str(file_path),
        tags=_extract_tags(scoring_text),
    )
    return memory, scoring_text


def _split_sections(text: str) -> list[tuple[str, str, str]]:
    lines = text.splitlines()
    if not _has_level2_heading(lines):
        content = text.strip()
        return [("0", "", content)] if content else []
    sections: list[tuple[str, str, str]] = []
    for heading_text, body_lines in _raw_level2_sections(lines):
        content = "\n".join(body_lines).strip()
        if content:
            sections.append((heading_text, heading_text, content))
    return sections


def _raw_level2_sections(lines: list[str]) -> list[tuple[str, list[str]]]:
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
    if heading is not None:
        raw_sections.append((heading, body))
    return raw_sections


def _has_level2_heading(lines: list[str]) -> bool:
    return any(line.startswith("## ") for line in lines)


def _stable_id(file_path: Path, *, heading_or_index: str) -> str:
    digest = hashlib.sha256(f"{file_path}:{heading_or_index}".encode()).hexdigest()
    return f"m_{digest[:8]}"


def _extract_tags(text: str) -> list[str]:
    return sorted(set(_HASHTAG_RE.findall(text)))


def _rank_memories(
    parsed_memories: list[tuple[Memory, str]],
    *,
    query: str,
    limit: int,
) -> list[Memory]:
    query_tokens = _tokens(query)
    scored: list[tuple[int, int, Memory]] = []
    for order, (memory, scoring_text) in enumerate(parsed_memories):
        score = _overlap_score(query_tokens, scoring_text)
        scored.append((-score, order, memory))
    scored.sort(key=lambda item: (item[0], item[1]))
    return [memory for _, _, memory in scored[:limit]]


def _overlap_score(query_tokens: set[str], scoring_text: str) -> int:
    return len(query_tokens & _tokens(scoring_text))


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))
