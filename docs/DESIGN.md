# memorch engineering design

Concise design notes for how `memorch` is built. The user-facing story is
in [`../README.md`](../README.md); this document explains the engineering
choices and where they live in `src/memorch/`.

`memorch` implements the multi-axis memory approach of Google DeepMind and
Saarland University's "Memory Is Not Enough: Multi-Axis Utilization of
Long-Term Memory in LLMs" (MemOrch). Its code deliberately borrows
`agentic_factory` idioms: a pure synchronous translation layer for
heterogeneous harness protocols, engine- and harness-agnostic domain
contracts, a pluggable tool-less LLM judge behind an ABC, settings-driven
catalogs/factories, flat Markdown prompt templates behind a renderer, and
fail-open hooks. Repo rules are in `../AGENTS.md`.

## 1. Layout

| Path | Role |
|---|---|
| `src/memorch/contract.py` | All domain models (engine- and harness-agnostic). |
| `src/memorch/harnesses/` | Pure sync translation layer: `HarnessHook` ABC + `catalog.py`. |
| `src/memorch/llm/` | Pluggable LLM judge clients (OpenCode, Claude CLI, OpenAI-compatible, Anthropic, custom) behind `LlmClient`, selected by `catalog.py`. |
| `src/memorch/store/` | Memory retrieval (`MemoryStore`) and per-session state (`StateStore`). |
| `src/memorch/engine/` | `MemOrch_pre` (`pre.py`) and `MemOrch_post` (`post.py`) orchestration. |
| `src/memorch/prompts/` | Flat `.md` prompt templates rendered by `render.py` (`$variable` substitution via `string.Template.safe_substitute`). |
| `src/memorch/settings/` | Typed settings (`model.py`), shipped defaults (`settings.toml`), and loading (`load.py`). |
| `plugins/opencode/memorch.ts` | OpenCode plugin that calls back into `memorch hook pre --harness opencode`. |

The engine depends only on domain contracts. Translation to any one
harness happens exclusively in `src/memorch/harnesses/`; judging and
retrieval are replaceable behind their ABCs (`LlmClient`, `MemoryStore`).

## 2. Harness adapters: one sync ABC, four native protocols

`HarnessHook` (`src/memorch/harnesses/base.py`) is a pure synchronous ABC
with five methods: `parse_pre`, `format_pre`, `parse_post`, `format_post`,
and `install_snippet`. Adapters make **zero LLM calls and no network I/O**;
they only translate dictionaries in and out. The single permitted exception
is `agy`, which may read a transcript file (below).

`catalog.py` maps harness names to adapter classes
(`HARNESSES = {"agy", "claude", "codex", "opencode"}`), and
`harness_for(name)` (strip/lowercase, `ValueError` on unknown names) is the
only way the CLI obtains an adapter. Each adapter maps its native protocol
onto the unified contracts in `contract.py` — `HookInput` (harness,
session_id, prompt, cwd, raw), `PostHookInput` (plus `assistant_message`,
`prompt`, `continuation_active`), and `HookOutput` (stdout, stderr,
exit_code). Returning `None` from a `parse_*` method means "no-op this
turn" (see §6).

| Harness (`name`) | Native hooks | Pre input → output | Post input → output |
|---|---|---|---|
| Claude Code (`claude`, `harnesses/claude.py`) | `UserPromptSubmit` / `Stop` | `prompt`, `session_id`, `cwd` → plain-text context on stdout, exit 0 | `last_assistant_message`, skipped while `stop_hook_active` → pass exit 0; fail `stderr` = feedback, exit 2 |
| Codex (`codex`, `harnesses/codex.py`) | `UserPromptSubmit` / `Stop` | `prompt`, session from `session_id`/`turn_id`/`thread_id` → plain-text context | `last_assistant_message`/`assistant_message`/`output`, skipped while `stop_hook_active`/`continuation_active` → pass exit 0; fail `stderr` = feedback, exit 2 |
| Antigravity (`agy`, `harnesses/agy.py`) | `PreInvocation` / `Stop` | Strict camelCase `lastUserInput`, `conversationId`, **`invocationNum`** → `{"injectSteps": [{"systemMessage": ...}]}`, or `{}` when empty | `lastAssistantMessage` with transcript fallback, skipped while `continuationActive` → `{}` on pass, `{"decision": "continue", "reason": ...}` (exit 0) on fail |
| OpenCode (`opencode`, `harnesses/opencode.py`) | Plugin `experimental.chat.system.transform` (`plugins/opencode/memorch.ts`) | `session_id`/`sessionID`, `prompt`, `cwd` → `{"system_blocks": [...]}` pushed into `output.system` | `assistant_message` variants, skipped while continuation active → `{"passed": ..., "feedback": ...}`, exit 0 |

Harness-specific details worth knowing:

- **Claude** — `install_snippet()` emits `"autoMemoryEnabled": false`
  alongside the hooks, so Claude Code's built-in memory does not compete
  with memorch (§7).
- **agy gating and transcript** — `parse_pre` returns `None` unless
  `invocationNum == 0`, so only the first invocation per prompt injects
  context. Antigravity's `Stop` payload may omit the final reply, so
  `parse_post` falls back to scanning `transcriptPath` backwards for a
  `PLANNER_RESPONSE`/`assistant` JSONL record with non-empty `content`.
  This file read is the one I/O exception to the pure-translation rule.
- **OpenCode** — the `memorch.ts` plugin invokes
  `memorch hook pre --harness opencode` with a 10 s timeout via
  `execFileSync`, pushes any returned `system_blocks` into the system
  prompt, and returns immediately when `MEMORCH_BYPASS` is `"1"`.
  `install_snippet()` prints manual steps (copy the plugin to
  `~/.config/opencode/plugins/memorch.ts` or `.opencode/plugins/memorch.ts`)
  rather than a JSON config block.

## 3. Judge clients: `LlmClient`, pluggable backends, and `AutoOpencodeClient`

`LlmClient` (`src/memorch/llm/client.py`) is an async ABC with one method,
`complete(LlmCall) -> LlmReply`. `LlmCall.for_output(Model, ...)` attaches a
Pydantic model's JSON schema; `LlmReply.parsed(Model)` validates the reply
and raises `BadOutput` on mismatch. The default model is strictly
`opencode-go/muse-ember-1.1` (`[llm] model`, agent profile `memorch-judge`),
and that default only applies to the OpenCode backends: each backend
interprets `[llm] model` in its own terms (for example `haiku` for
`claude_cli`, `gpt-4o-mini` for `openai_compat`).

In plain words, the judge backend decides *which account/credits pay for
the sorting and auditing*. Users switch providers — without touching
memory storage or the engine — via `[llm] backend` / `[llm] model` in
`~/.config/memorch/settings.toml`, via the `MEMORCH_LLM__BACKEND` /
`MEMORCH_LLM__MODEL` environment variables, or for one-off manual runs
via `memorch pre/post --backend/--model` (applied in
`src/memorch/cli/app.py` with `settings.model_copy(...)` before
`_make_llm` / `run_pre` / `run_post`, so the override reaches the judge
exactly like a settings-file choice would).

`client_for(settings)` (`src/memorch/llm/catalog.py`) selects by
`[llm] backend` (typed as a `Literal` in `settings/model.py`):

- `opencode_http` → `OpencodeHttpClient` (`opencode_http.py`): talks to a
  running `opencode serve` (`server_url`, default `http://127.0.0.1:4096`).
  `is_reachable()` probes `GET /doc` with `http_probe_sec` (default 0.5 s)
  and never raises. A call creates a session (`POST /session`) then posts
  to `/session/{id}/message` with `tools: {}` — tool-less by construction.
- `opencode_cli` → `OpencodeCliClient` (`opencode_cli.py`): runs
  `opencode run --standalone --format json --agent memorch-judge --model <model> <prompt>`.
  Because OpenCode has no flag to drop tools or set a system prompt, the
  client defines the agent per-process in `OPENCODE_CONFIG_CONTENT` with
  `{"mode": "primary", "tools": {"*": False}, "prompt": <system prompt>}` —
  **tools disabled**, judge-only. It parses `text` parts from the JSONL
  stream and kills the process on timeout.
- `auto` (default) → `AutoOpencodeClient`: a fast `opencode serve` HTTP
  probe (`is_reachable(http_probe_sec)`, any probe failure counts as
  unreachable) with transparent fallback to the standalone CLI client.
- `claude_cli` → runs the judge through the installed `claude` binary as
  `claude -p --tools ""` (no tools, no API key), spending the user's
  Claude Code subscription instead of OpenCode/API credits; `[llm] model`
  is passed through (for example `haiku`) and `[llm] schema_turns` bounds
  `-json-schema` turns.
- `openai_compat` → any OpenAI-compatible HTTP API (OpenAI, OpenRouter,
  DeepSeek, Groq, a local server, …) via `[llm] base_url` (default
  `https://api.openai.com/v1`) and the key named by `[llm] api_key_env`
  (default `OPENAI_API_KEY`; `"NONE"` means a keyless local server needs
  no key). The secret lives only in that environment variable, never in
  the settings file.
- `anthropic` → the direct Anthropic API via `[llm] base_url` (default
  `https://api.anthropic.com`) and `ANTHROPIC_API_KEY` (or the variable
  named by `[llm] api_key_env`).
- Custom backends → developers register a factory with
  `register_backend(name, factory)` in `memorch.llm.catalog` and then
  select it by that name, without editing the engine — this registry is
  the extension point that keeps `client_for` closed for modification
  but open for new judge providers.

The OpenCode clients append the expected JSON schema to the prompt
(`prompt_of()`, shared via `opencode_cli.py`), enforce `timeout_sec`
(default 30), and parse a single JSON object out of the reply
(`llm/json_parse.py`). Every judge call carries the recursion guard:
`MEMORCH_BYPASS: "1"` in the CLI subprocess environment, and the
`X-MemOrch-Bypass: 1` header on HTTP requests (§6).

`memorch doctor` is backend-aware but keeps its backwards-compatible
keys (`opencode_found`, `opencode_path`, `opencode_reachable`,
`opencode`, `llm`, `engine`, `memory_dirs`, `state_dir`, `store`) and
adds a uniform `backend_check`: `auto` is `ok` when OpenCode is found
*or* reachable, `opencode_http` needs reachable, `opencode_cli` needs
the binary, `claude_cli` needs `claude` on `PATH`, and
`openai_compat`/`anthropic` need their key variable set (`or`
`api_key_env = "NONE"` for a keyless `openai_compat` server). It only
probes `OpencodeHttpClient.is_reachable()` for the OpenCode backends,
and for API backends it reports only `api_key_env`/`api_key_set`/
resolved `base_url` — never the secret value.

## 4. `MemOrch_pre`: retrieval, planning modes, safety reconciliation

`run_pre()` (`src/memorch/engine/pre.py`) retrieves up to
`[engine] max_memories` (default 20) candidates from the configured
`MemoryStore`, then partitions their IDs into the three disjoint buckets
(`active` / `shadow` / `unused`, `MemoryRole` in `contract.py`). With no
candidates it returns an empty plan **without calling the LLM**. Two modes
(`[engine] mode`):

- **`fast` (1 call, default)** — one combined call using
  `prompts/pre_plan.md` judges all memories across all four axes
  (`under_personalization`, `over_personalization`, `safety`,
  `core_quality`) at once and returns a `MemoryPlan`.
- **`panel` (4 critics + controller)** — four critics run in parallel via
  `asyncio.gather`, one per `CriticAxis`, each using `prompts/critic_pre.md`
  with axis-specific guidance (`AXIS_GUIDANCE`) and returning
  `CriticOutput` directives (`memory_id`, `recommended_role`, `reason`).
  Directives citing unknown IDs are dropped, then a controller call
  (`prompts/controller.md`) merges them into a single `MemoryPlan`.
  Panel costs 5 calls and more latency; it buys per-axis specialisation.

### Safety-first reconciliation

Whatever the model returns is untrusted. `MemoryPlan.reconcile()` —
called as `plan.reconcile(known_ids)` in `pre.py`/`post.py`, defined in
`contract.py` — enforces the contract deterministically in code:

- Hallucinated IDs (not among the retrieved memories) are dropped.
- Safety precedence on overlap: **`unused > shadow > active`** — an ID the
  model placed in several buckets ends up in the safest one.
- Omission defaults to `unused` — any known ID the model forgot is parked
  in `unused`, so nothing leaks into the reply unintentionally.
- Output lists preserve retrieved order; the model's `rationale` is kept.

The reconciled plan is persisted as `SessionPlanState` (session, prompt,
memories, plan, `revisions=0`) via the `StateStore`, and
`format_memory_context()` (`engine/format.py`) renders only Active and
Shadow memories into the `<memorch-context>` block handed to the harness —
`unused` memories never reach the assistant.

## 5. `MemOrch_post`: reactive audit, rollback/promotion, revision cap

`run_post()` (`src/memorch/engine/post.py`) audits a drafted reply once,
using `prompts/post_audit.md` against the saved plan, in one
`AuditDecision` call (`passed`, `violations`, `updated_plan`, `feedback`).
It skips the audit (returns `passed=True`) when the turn is a continuation,
when there is no saved session state or memories, or once
`state.revisions >= [engine] max_revisions` (default 1) — a hard cap on
revision loops per turn.

On failure it adjusts buckets and persists the new plan with `revisions`
incremented:

- If the decision carries an `updated_plan`, that plan is reconciled
  against known IDs directly.
- Otherwise each violation's `suggested_role` is applied as a move
  (`_apply_suggested_roles`), then reconciled.

This is **bucket rollback/promotion**: an `active` memory that caused
over-personalization, a safety leak, or core-quality damage rolls back to
`shadow` or `unused`; a `shadow` memory whose absence made the reply
generic (under-personalization) is promoted to `active`. Feedback is the
model's note if present, else built from the violations plus the updated
plan (`_build_feedback`), and is what the harness's `format_post` turns
into a revision request.

### Stores and session state

`store_for(settings)` (`src/memorch/store/catalog.py`) builds the
`MemoryStore` for `[store] backend`: `markdown` (`MarkdownMemoryStore`
scans `memory_dirs`, default `~/.memorch/memories`, plus
`<cwd>/.memorch/memories`; files split into memories at `## ` headings,
scored by query-token overlap; missing dirs ignored), `rag`
(`RagMemoryStore` shells out to `rag search <collection> <query> --format
json` per collection in `rag_collections`, silently skipping any failing
collection), or `composite` (`CompositeMemoryStore` runs markdown then
rag, dedupes by `Memory.id`, skips failing children). Session plans live
in `[store] state_dir` (default `~/.local/share/memorch/sessions`) via
`FileStateStore`: one JSON file per sanitised `session_id`, written
atomically through a temp file + rename, so `pre`→`post` state survives
across separate hook processes.

## 6. Fail-open hooks and the `MEMORCH_BYPASS=1` recursion guard

Hooks **fail open by default** (`[engine] fail_open = true`): a judge
timeout, malformed JSON, an unreachable server, or a store error must never
block a user's coding session. Concretely, adapters no-op (return `None` →
exit 0, no injection) on bypass, empty prompt/message, or active
continuations; the OpenCode plugin wraps its subprocess call in
try/catch and returns on any error; the HTTP probe never raises; rag and
composite retrieval skip failures instead of crashing. The failure cost is
a turn without memory guidance — acceptable, and visible in `memorch doctor`
/ logs rather than as a broken session.

Recursion is prevented with **`MEMORCH_BYPASS=1`** at three layers:
(1) every adapter's `_is_bypassed(env)` treats `1`/`true`/`yes`/`on` as
bypassed in both `parse_pre` and `parse_post`; (2) the OpenCode plugin
returns immediately when `process.env.MEMORCH_BYPASS === "1"`;
(3) the judge clients always set it — CLI subprocess env
(`opencode_cli.py`) and the `X-MemOrch-Bypass: 1` HTTP header
(`opencode_http.py`) — so memorch's own judge calls, which run *inside*
OpenCode, never re-enter the plugin and spawn judge calls recursively.

## 7. Real-world harness trade-offs

- **Live streaming drafts meet `Stop` hooks.** `MemOrch_post` only sees a
  reply at `Stop` time — for Claude/Codex the `last_assistant_message`
  after the turn has effectively finished (and, in a streaming UI, may
  already be visible). The audit cannot un-stream text; it can only ask
  for a revision or record a corrected plan. Agy stops mid-work are gated
  out (`continuationActive`, plugin-less transcript fallback) for the same
  reason: audit only settled drafts, once.
- **Soft vs hard rollback.** Claude and Codex adapters hard-block a failed
  stop (exit 2 + feedback on stderr), forcing a revision turn — strong,
  but it spends a turn and can annoy. AgY (`{"decision": "continue", ...}`,
  exit 0) and OpenCode (`{"passed": false, "feedback": ...}`, exit 0) only
  *request* continuation softly; whether the harness actually revises is
  up to it. Note the persisted plan is corrected in all cases, so even a
  soft rollback fixes behaviour for the next turn in the session.
  `max_revisions` caps how hard any of this can push (§5).
- **Keeping `CLAUDE.md` / `AGENTS.md` minimal.** Static instruction files
  are always loaded, grow stale, and mix durable rules with per-task
  facts. Memorch instead keeps facts in `~/.memorch/memories/*.md` (or a
  rag collection), retrieves only candidates relevant to the current
  prompt, and injects just the Active/Shadow slice for that one turn.
  Instruction files shrink to durable, task-independent guidance, memory
  stays editable in one small place, and unused/sensitive memories are
  never in context at all — which is also what makes the four-axis
  sorting (§4) possible.

## 8. Verification posture

Tests stay 100% offline (per `../AGENTS.md`): no live `opencode`, `rag`, or
network. Judge behaviour is faked (`FakeLlmClient`/`FakeMemoryStore` in
tests, `respx`/monkeypatched subprocesses for clients), so the
reconciliation, panel-merge, rollback/promotion, gating, and bypass rules
above are covered deterministically — including the CLI judge-backend
overrides (`memorch pre/post --backend/--model` reaching
`_make_llm`/`run_pre`/`run_post`) and the backend-aware `memorch doctor`
(`backend_check`, no secret values in stdout, no OpenCode HTTP probe for
non-OpenCode backends), all with monkeypatched `shutil.which` /
`is_reachable` / environment. Run `just check` (ruff check, ruff
format --check, strict `mypy src`, `pytest -q`) before finishing changes.
