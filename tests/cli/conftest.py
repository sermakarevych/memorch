import pytest


@pytest.fixture(autouse=True)
def clean_memorch_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "MEMORCH_BYPASS",
        "MEMORCH_CONFIG",
        "MEMORCH_ENGINE__FAIL_OPEN",
        "MEMORCH_ENGINE__MODE",
        "MEMORCH_LLM__API_KEY_ENV",
        "MEMORCH_LLM__BACKEND",
        "MEMORCH_LLM__BASE_URL",
        "MEMORCH_LLM__MODEL",
        "MEMORCH_STORE__MEMORY_DIRS",
        "MEMORCH_STORE__STATE_DIR",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
