# Working in this repo (`memorch`)

- Python 3.13+, managed with `uv`.
- Run `just check` (`ruff check`, `ruff format --check`, `mypy src` in strict mode, `pytest -q`) before finishing.
- Architecture mirrors `agentic_factory`:
  - `src/memorch/contract.py` owns all domain models (engine- & harness-agnostic).
  - `src/memorch/harnesses/` is a pure sync translation layer (`HarnessHook` ABC + `catalog.py`). Zero LLM calls or I/O in harness adapters except reading an optional transcript file when a harness omits the final reply from stdin (e.g. `agy`).
  - `src/memorch/llm/` wraps OpenCode (`opencode serve` HTTP API + `opencode run --standalone` CLI fallback) behind `LlmClient`. Default model is strictly `opencode-go/muse-ember-1.1`. Always pass `MEMORCH_BYPASS=1` in judge subprocesses/headers so OpenCode plugins never recurse.
  - `src/memorch/store/` wraps memory sources (`MemoryStore` ABC: markdown files, optional `rag` CLI) and per-session state persistence (`SessionStateStore`).
  - `src/memorch/engine/` implements `MemOrch_pre` (fast 1-call mode and 4-critic panel mode) and `MemOrch_post` (audit + bucket rollback/promotion) using only domain contracts.
  - `src/memorch/prompts/` holds flat `.md` templates behind `render.py`.
- Tests MUST stay 100% offline — never invoke live `opencode`, `rag`, or network endpoints. Use `FakeLlmClient`, `FakeMemoryStore`, `respx`, or monkeypatched subprocesses.
- Hooks MUST fail open by default so a judge timeout or malformed output never blocks a user's coding session.
