from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class LlmSettings(BaseModel):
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
    kill_wait_sec: float = Field(default=1.0, gt=0.0)
    max_tokens: int = Field(default=2048, ge=1)
    error_clip_chars: int = Field(default=500, ge=1)
    claude_default_model: str = "haiku"
    openai_default_model: str = "gpt-4o-mini"
    anthropic_default_model: str = "claude-haiku-4-5"
    openai_base_url: str = "https://api.openai.com/v1"
    anthropic_base_url: str = "https://api.anthropic.com"


class EngineSettings(BaseModel):
    mode: Literal["fast", "panel"] = "fast"
    max_memories: int = Field(default=20, ge=1)
    max_revisions: int = Field(default=1, ge=0)
    fail_open: bool = True


class StoreSettings(BaseModel):
    backend: Literal["markdown", "rag", "composite"] = "markdown"
    memory_dirs: list[str] = Field(default_factory=lambda: ["~/.memorch/memories"])
    rag_collections: list[str] = Field(default_factory=list)
    rag_timeout_sec: int = Field(default=10, ge=1)
    state_dir: str = "~/.local/share/memorch/sessions"

    def resolved_memory_dirs(self) -> list[Path]:
        return [Path(p).expanduser() for p in self.memory_dirs]

    def resolved_state_dir(self) -> Path:
        return Path(self.state_dir).expanduser()


class Settings(BaseModel):
    llm: LlmSettings = Field(default_factory=LlmSettings)
    engine: EngineSettings = Field(default_factory=EngineSettings)
    store: StoreSettings = Field(default_factory=StoreSettings)
