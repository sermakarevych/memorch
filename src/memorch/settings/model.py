"""Typed Pydantic settings models for MemOrch."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class LlmSettings(BaseModel):
    """Settings for the pluggable LLM judge client."""

    backend: Literal[
        "auto",
        "opencode_http",
        "opencode_cli",
        "claude_cli",
        "openai_compat",
        "anthropic",
    ] = "auto"
    model: str = "opencode-go/muse-ember-1.1"
    agent: str = "memorch-judge"
    server_url: str = "http://127.0.0.1:4096"
    base_url: str = ""
    api_key_env: str = ""
    schema_turns: int = Field(default=2, ge=1)
    timeout_sec: int = Field(default=30, ge=1)
    http_probe_sec: float = Field(default=0.5, gt=0.0)


class EngineSettings(BaseModel):
    """Settings for MemOrch_pre and MemOrch_post orchestration."""

    mode: Literal["fast", "panel"] = "fast"
    max_memories: int = Field(default=20, ge=1)
    max_revisions: int = Field(default=1, ge=0)
    fail_open: bool = True


class StoreSettings(BaseModel):
    """Settings for memory retrieval and session state storage."""

    backend: Literal["markdown", "rag", "composite"] = "markdown"
    memory_dirs: list[str] = Field(default_factory=lambda: ["~/.memorch/memories"])
    rag_collections: list[str] = Field(default_factory=list)
    state_dir: str = "~/.local/share/memorch/sessions"

    def resolved_memory_dirs(self) -> list[Path]:
        return [Path(p).expanduser() for p in self.memory_dirs]

    def resolved_state_dir(self) -> Path:
        return Path(self.state_dir).expanduser()


class Settings(BaseModel):
    """Root settings tree."""

    llm: LlmSettings = Field(default_factory=LlmSettings)
    engine: EngineSettings = Field(default_factory=EngineSettings)
    store: StoreSettings = Field(default_factory=StoreSettings)
