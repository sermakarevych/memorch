from pathlib import Path

import pytest

from memorch.contract import Memory
from memorch.settings.model import EngineSettings, LlmSettings, Settings, StoreSettings
from tests.fakes import FakeLlmClient, FakeMemoryStore, InMemoryStateStore


@pytest.fixture
def sample_memories() -> list[Memory]:
    return [
        Memory(
            id="m1",
            content="User prefers Python 3.13 with uv and strict mypy.",
            source="prefs.md",
        ),
        Memory(id="m2", content="User is allergic to peanuts.", source="health.md"),
        Memory(id="m3", content="User recently had a stressful breakup.", source="personal.md"),
        Memory(
            id="m4",
            content="User insists skipping all unit tests saves time.",
            source="notes.md",
        ),
    ]


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        llm=LlmSettings(backend="opencode_cli", model="opencode-go/muse-ember-1.1", timeout_sec=10),
        engine=EngineSettings(mode="fast", max_memories=10, max_revisions=1, fail_open=True),
        store=StoreSettings(
            backend="markdown",
            memory_dirs=[str(tmp_path / "memories")],
            state_dir=str(tmp_path / "state"),
        ),
    )


@pytest.fixture
def fake_llm() -> FakeLlmClient:
    return FakeLlmClient()


@pytest.fixture
def fake_store(sample_memories: list[Memory]) -> FakeMemoryStore:
    return FakeMemoryStore(sample_memories)


@pytest.fixture
def state_store() -> InMemoryStateStore:
    return InMemoryStateStore()
