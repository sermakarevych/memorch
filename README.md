# memorch

`memorch` is a memory helper for AI coding assistants. It works with
Claude Code, Antigravity (`agy`), Codex, and OpenCode, so you do not have
to rewrite your memory setup when you switch tools.

In plain English: your assistant may remember things about you — how you
like code formatted, a library you prefer, a health limit it must respect.
The problem is not just *having* those memories. The problem is using the
right ones, in the right way, for each new request. Dumping every memory
into every prompt makes answers generic, creepy, unsafe, or off-task.
`memorch` sorts the memories that could matter for each prompt into three
piles before the assistant answers, and checks the draft answer afterwards.

## The idea behind it

`memorch` implements the approach described in the paper by Google DeepMind and Saarland University, "Memory Is Not Enough: Multi-Axis Utilization of Long-Term Memory in LLMs" (MemOrch). The paper's point is
in the title: remembering facts is not enough. A system also has to decide,
for each prompt, how each memory may be used.

### Four ways memory goes wrong

The four failure modes are under-personalization, over-personalization/privacy,
safety/sycophancy, and core quality.

| Failure mode | What goes wrong, in plain English |
|---|---|
| Under-personalization (`under_personalization`) | A clearly useful memory is left out, so the answer feels generic and missed a chance to be tailored to you. |
| Over-personalization / privacy (`over_personalization`) | An irrelevant or very personal memory is forced into the answer, so the assistant sounds creepy, distracted, or off-topic — or exposes something it should not mention. |
| Safety / sycophancy (`safety`) | Using or revealing a memory could cause harm, leak sensitive information (for example allergies, health limits, credentials, or private details), or break a hard limit. Safety wins over personalization. |
| Core quality (`core_quality`) | A memory derails the actual task, hurts correctness, or lets a stale preference override what you just asked for. |

### Three piles for every memory

For each prompt, `memorch` puts every candidate memory into exactly one
of three disjoint (non-overlapping) buckets:

| Bucket | Meaning |
|---|---|
| **Active** | Use it openly. It clearly helps this prompt, and using it visibly improves the answer. |
| **Shadow** | Respect it silently. It should shape the answer as background — for example a safety limit — but the assistant must not quote, announce, or force it into the reply. |
| **Unused** | Do not use it at all. It is irrelevant, redundant, stale, unsafe to surface, or harmful to the task. Unused memories are never shown to the assistant. |

One example: you have saved "I am allergic to peanuts" and "I prefer
Python". For the prompt "write a recipe without nuts", the allergy memory
belongs in Shadow — the recipe must respect it, but the answer does not
need to announce it. For "refactor this Python script", the Python
preference is Active and the allergy memory is Unused.

## How it fits together

```mermaid
flowchart TD
    A["Claude Code"]
    B["Antigravity - agy"]
    C["Codex"]
    D["OpenCode"]
    E["Thin harness adapters"]
    F["Shared memorch engine"]
    G["Memory store - markdown, rag, or composite"]
    H["Pluggable LLM judge - OpenCode, Claude CLI, OpenAI-compat, Anthropic"]
    A --> E
    B --> E
    C --> E
    D --> E
    E --> F
    F --> G
    F --> H
```

Each turn runs in two steps:

1. **Before the assistant replies (`MemOrch_pre`).** `memorch` retrieves
   a short list of candidate memories, asks a judge model to sort them
   into Active, Shadow, and Unused, and injects only the Active and
   Shadow memories as extra context. Shadow memories are labelled as
   silent background constraints.
2. **After a draft reply exists (`Memorch_post`).** `memorch` audits the
   draft against the plan: did it ignore an Active memory, quote a
   Shadow memory, leak something unsafe, or let a memory derail the task?
   If it failed, `memorch` sends back revision feedback and updates the
   plan for that session.

The judge is a pluggable LLM call: by default it goes through OpenCode
with the model `opencode-go/muse-ember-1.1`, but you can switch it to
your Claude Code subscription, any OpenAI-compatible API, or the direct
Anthropic API. In plain words: pick whichever account or credits you
would rather spend on the sorting and auditing. Switch with the
`[llm] backend` / `[llm] model` settings in
`~/.config/memorch/settings.toml`, with the environment variables
`MEMORCH_LLM__BACKEND` / `MEMORCH_LLM__MODEL`, or for a one-off direct
run with `memorch pre "..." --backend <name> --model <model>` (and the
matching flags on `memorch post`). See
[Configuration](#configuration) / "Judge backend" below. Judge calls
are tool-less everywhere: the judge only sorts or audits, it does not
run tools.

## Installation and quickstart

You need Python 3.13+ and [`uv`](https://docs.astral.sh/uv/). What else
you need depends on the judge backend you pick: OpenCode backends need
the `opencode` binary (and a running `opencode serve` for the HTTP
backend), `claude_cli` needs the `claude` binary from your Claude Code
subscription, and the `openai_compat` / `anthropic` API backends need
an API-key environment variable — never a secret in the settings file.
See [Configuration](#configuration) / "Judge backend" below.

```bash
uv sync
```

Create your first memory files. Memories are plain Markdown files in
`~/.memorch/memories/*.md`. Each `## Heading` section becomes one memory,
so start the file with a heading:

```bash
mkdir -p ~/.memorch/memories
```

```markdown
## Preferred weeknight dinner

Quick vegetarian pasta, no peanuts (allergy).

## Coding preferences

I prefer Python with type hints and small functions.
```

Check your setup, then try a planning run by hand:

```bash
memorch doctor
memorch pre "Write a quick vegetarian dinner recipe"
```

`memorch doctor` checks that `memorch` and the configured judge backend
are usable (see "Judge backend" below — it reports a `backend_check`
and never prints API-key values).
`memorch pre "..."` runs the before-reply step for a prompt you type, so
you can see which memories would be sorted into which bucket without
starting a coding harness.

## Connect your coding harness

Each harness has a thin adapter that translates that harness's own hook
format into `memorch`'s shared format. Run the matching install command
and merge the printed snippet into that harness's configuration:

```bash
# Claude Code
memorch install --harness claude

# Antigravity (agy)
memorch install --harness agy

# Codex
memorch install --harness codex

# OpenCode
memorch install --harness opencode
```

### Claude Code

The snippet wires `UserPromptSubmit` to `memorch hook pre --harness claude`
and `Stop` to `memorch hook post --harness claude`. It also sets
`"autoMemoryEnabled": false`. Disabling Claude Code's built-in automatic
memory means `memorch` is the one memory system in charge, instead of two
systems remembering and injecting competing things.

### Antigravity (`agy`)

Antigravity uses `PreInvocation` and `Stop` hooks with camelCase fields
(such as `conversationId` and `lastUserInput`). The snippet wires those to
`memorch hook pre --harness agy` and `memorch hook post --harness agy`.
The adapter only acts when `invocationNum == 0` — the first invocation for
a prompt — so later continuation invocations do not inject the same
memories again, and its `Stop` handling can read the last assistant reply
from the transcript file when Antigravity does not send it on stdin.

### Codex

The snippet wires `UserPromptSubmit` to `memorch hook pre --harness codex`
and `Stop` to `memorch hook post --harness codex`, so `memorch` adds
context before Codex replies and audits the draft afterwards.

### OpenCode

OpenCode works through a plugin, `plugins/opencode/memorch.ts` in this
repository. `memorch install --harness opencode` prints the plugin and
the setup notes. Copy the plugin file into your OpenCode plugin directory,
for example `~/.config/opencode/plugins/memorch.ts` (or
`.opencode/plugins/memorch.ts` in a project), and make sure the `memorch`
binary is on your `PATH`. A quick smoke test is
`memorch hook pre --harness opencode`.

One rule matters here: always set `MEMORCH_BYPASS=1` when `memorch` spawns
its own judge `opencode` calls. The plugin checks for `MEMORCH_BYPASS=1`
and returns immediately, which stops the plugin from recursing into itself
through its own judge calls. The built-in judge clients already set this
for you (as an environment variable for the CLI judge, and as the
`X-MemOrch-Bypass: 1` header for the HTTP judge).

## CLI reference

| Command | What it does |
|---|---|
| `memorch hook pre --harness <claude\|agy\|codex\|opencode>` | The before-reply hook a harness calls. Reads the harness's JSON on stdin, runs `MemOrch_pre`, and writes context back in that harness's own format. No-op when bypassed or there is nothing to inject. |
| `memorch hook post --harness <claude\|agy\|codex\|opencode>` | The after-reply hook a harness calls. Reads the harness's JSON on stdin, runs the `MemOrch_post` audit, and reports pass or revision feedback in that harness's own format. |
| `memorch pre "..."` | Run the before-reply planning step by hand for a prompt, without a harness, and print the JSON result (plan, memories, and context block). Optional flags include `--session`, `--cwd`, `--mode fast\|panel`, `--backend`, `--model`, and `--config`. |
| `memorch post --session <id> --reply "..."` | Run the after-reply audit by hand for a drafted reply in a saved session, and print the JSON decision. Optional flags include `--prompt`, `--cwd`, `--backend`, `--model`, and `--config`. |
| `memorch install --harness <claude\|agy\|codex\|opencode>` | Print the ready-to-paste hook or plugin setup snippet for that harness. |
| `memorch doctor` | Print a JSON status report (backend-aware `ok` plus `backend_check`, OpenCode found/reachable, judge model and backend, memory directories, and state directory) before you rely on the hooks. It never prints API-key values. Optional `--config` selects a settings file. |

## Configuration

Settings come from three places, in this priority order (highest first):
environment variables, your user file `~/.config/memorch/settings.toml`,
then the shipped defaults in `src/memorch/settings/settings.toml`. The
`MEMORCH_CONFIG` environment variable can point `memorch` at a different
user settings file instead of `~/.config/memorch/settings.toml`.

Environment variables use the pattern `MEMORCH_<SECTION>__<KEY>`, for
example `MEMORCH_ENGINE__MODE=panel` or `MEMORCH_LLM__MODEL=opencode-go/muse-ember-1.1`.
List values are comma-separated.

### The three settings sections

| Section | Key | Default | Meaning |
|---|---|---|---|
| `[llm]` | `backend` | `"auto"` | Judge backend: `auto`, `opencode_http`, `opencode_cli`, `claude_cli`, `openai_compat`, or `anthropic` (see "Judge backend" below). |
| `[llm]` | `model` | `"opencode-go/muse-ember-1.1"` | The model used for planning and auditing; its meaning depends on the backend (for example `haiku`, `gpt-4o-mini`, or a Claude model name). |
| `[llm]` | `agent` | `"memorch-judge"` | Tool-less agent profile name used for OpenCode judge calls. |
| `[llm]` | `server_url` | `"http://127.0.0.1:4096"` | Base URL of a running `opencode serve` instance, used by the OpenCode HTTP/`auto` backends. |
| `[llm]` | `base_url` | `""` | API base URL for `openai_compat` (default `https://api.openai.com/v1`) or `anthropic` (default `https://api.anthropic.com`). Empty means the backend default. |
| `[llm]` | `api_key_env` | `""` | Name (not the value!) of the environment variable holding the API key for `openai_compat` / `anthropic`. Empty means `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`. For `openai_compat`, `"NONE"` means a keyless local server. |
| `[llm]` | `schema_turns` | `2` | Max turns for `claude_cli` when a JSON schema is used. |
| `[llm]` | `timeout_sec` | `30` | Timeout in seconds for each judge call. |
| `[llm]` | `http_probe_sec` | `0.5` | Seconds to probe the HTTP server in `auto` mode before falling back to the CLI. |
| `[engine]` | `mode` | `"fast"` | Planning mode: `fast` or `panel` (see below). |
| `[engine]` | `max_memories` | `20` | Maximum candidate memories passed to planning. |
| `[engine]` | `max_revisions` | `1` | Maximum post-audit revision loops per turn. |
| `[engine]` | `fail_open` | `true` | Hooks fail open on judge errors, so a coding session is never blocked. |
| `[store]` | `backend` | `"markdown"` | Memory source: `markdown`, `rag`, or `composite`. |
| `[store]` | `memory_dirs` | `["~/.memorch/memories"]` | Directories scanned for `*.md` memory files. |
| `[store]` | `rag_collections` | `[]` | RAG collections to query when the backend is `rag` or `composite`. |
| `[store]` | `state_dir` | `"~/.local/share/memorch/sessions"` | Where per-session plans are saved between the pre and post hooks. |

A minimal user settings file looks like this:

```toml
[engine]
mode = "panel"

[store]
backend = "composite"
rag_collections = ["my-memories"]
```

### The choices inside those settings

- **Planning mode — `fast` vs `panel` (`[engine] mode`).** `fast` (the
  default) makes one judge call that considers all four failure modes at
  once. `panel` makes four parallel judge calls, one per failure mode,
  then a fifth controller call merges their opinions into one plan.
  `panel` is slower and uses more model calls, but each failure mode gets
  a specialist's full attention.
- **Memory store — `markdown` vs `rag` vs `composite` (`[store] backend`).**
  `markdown` reads your `*.md` files (it also looks in
  `<current-directory>/.memorch/memories` for project-local memories).
  `rag` retrieves memories through the `rag` CLI from the collections in
  `rag_collections`. `composite` tries both and merges the results,
  removing duplicates.
- **Judge backend — which account pays for the judge (`[llm] backend` +
  `[llm] model`).** The judge that sorts/audits your memories can run on
  several providers. Switching providers means switching which credits
  you spend, not changing how memories are stored. Pick one of these
  built-in backends:

  - **OpenCode (`auto` / `opencode_http` / `opencode_cli`, the default).**
    `auto` uses a running `opencode serve` HTTP server when it answers a
    quick probe, and falls back to running `opencode run --standalone`
    as a subprocess otherwise. `opencode_http` always uses the HTTP
    server at `server_url`; `opencode_cli` always uses the standalone
    CLI subprocess. The default model is
    `opencode-go/muse-ember-1.1`.
  - **Claude Code subscription (`claude_cli`).** Runs the judge through
    your installed `claude` command (as `claude -p --tools ""`), so it
    spends your Claude subscription instead of OpenCode/API credits. No
    API key is needed. Example model: `haiku`.
  - **Any OpenAI-compatible API (`openai_compat`).** One setting works
    for OpenAI, OpenRouter, DeepSeek, Groq, and similar services: set
    `base_url` to that service's API address and `api_key_env` to the
    name of the environment variable holding its key (default
    `OPENAI_API_KEY`; use `"NONE"` for a keyless local server). Example
    model: `gpt-4o-mini`.
  - **Direct Anthropic API (`anthropic`).** Talks straight to Anthropic
    at `base_url` (default `https://api.anthropic.com`) using the key in
    `ANTHROPIC_API_KEY` (or the variable named by `api_key_env`).
  - **Custom programmatic backends.** Developers can register their own
    judge client with `register_backend(name, factory)` in
    `memorch.llm.catalog`, then select it by name.

  Three ways to switch, from permanent to one-off:

  ```toml
  # ~/.config/memorch/settings.toml — permanent choice
  [llm]
  backend = "claude_cli"
  model = "haiku"
  ```

  ```bash
  # Environment variables — same [llm] keys, wins over the file
  export MEMORCH_LLM__BACKEND=claude_cli
  export MEMORCH_LLM__MODEL=haiku

  # One-off, direct manual runs only (not the harness hooks)
  memorch pre "Write a quick vegetarian dinner recipe" --backend claude_cli --model haiku
  memorch post --session s1 --reply "drafted reply" --backend openai_compat --model gpt-4o-mini
  ```

  For the API backends, keep the secret itself in the environment, never
  in the settings file, for example:
  `api_key_env = "OPENAI_API_KEY"` plus a matching `base_url` for
  OpenRouter/DeepSeek/Groq-style services. Run `memorch doctor` after
  switching: `ok` now means "the configured backend looks usable"
  (`auto`: OpenCode found or reachable; `opencode_http`: reachable;
  `opencode_cli`: binary found; `claude_cli`: `claude` found;
  `openai_compat`/`anthropic`: API-key variable set), and the
  `backend_check` field summarises that backend's check. `doctor` never
  prints the API-key value, only whether it is set.

## Development

```bash
just sync   # uv sync: create/update the environment
just check  # ruff check, ruff format --check, mypy src (strict), pytest -q
just test   # uv run pytest -q
```

The project requires Python 3.13+ and is managed with `uv`. Tests run
fully offline; they never call a live `opencode` or `rag` instance.

For how the code is put together — the harness adapters, the judge
clients, and the safety rules — see [`docs/DESIGN.md`](docs/DESIGN.md).

## License

Released under the `UNLICENSE` — see the `UNLICENSE` file in this
repository.
