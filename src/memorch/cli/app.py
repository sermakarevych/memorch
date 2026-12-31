import asyncio
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Annotated, Any, Literal

import typer

from memorch.contract import AuditDecision, HookInput, HookOutput, PostHookInput
from memorch.engine.post import run_post
from memorch.engine.pre import run_pre
from memorch.harnesses.base import HarnessHook
from memorch.harnesses.catalog import harness_for
from memorch.llm.catalog import client_for
from memorch.llm.client import LlmClient
from memorch.llm.opencode_http import OpencodeHttpClient
from memorch.settings.load import load_settings
from memorch.settings.model import Settings
from memorch.store.base import MemoryStore, StateStore
from memorch.store.catalog import state_store_for, store_for

app = typer.Typer(help="MemOrch: harness-agnostic memory orchestration for coding agents.")
hook_app = typer.Typer(help="Hook commands invoked by coding harnesses over stdin/stdout.")
app.add_typer(hook_app, name="hook")


def main() -> None:
    app()


@hook_app.command(
    "pre", help="Run MemOrch_pre for a harness pre-turn hook payload read from stdin."
)
def hook_pre(
    harness: Literal["claude", "agy", "codex", "opencode"] = typer.Option(
        ..., "--harness", help="Coding harness that invoked this hook."
    ),
    config: Annotated[Path | None, typer.Option(help="Path to a settings TOML file.")] = None,
) -> None:
    settings = load_settings(config_path=config)
    adapter = harness_for(harness)
    try:
        out = _pre_output(adapter=adapter, settings=settings)
    except typer.Exit:
        raise
    except Exception as error:
        out = _pre_failure_output(adapter=adapter, settings=settings, error=error)
    _emit(out)


@hook_app.command(
    "post", help="Run MemOrch_post for a harness post-turn hook payload read from stdin."
)
def hook_post(
    harness: Literal["claude", "agy", "codex", "opencode"] = typer.Option(
        ..., "--harness", help="Coding harness that invoked this hook."
    ),
    config: Annotated[Path | None, typer.Option(help="Path to a settings TOML file.")] = None,
) -> None:
    settings = load_settings(config_path=config)
    adapter = harness_for(harness)
    try:
        out = _post_output(adapter=adapter, settings=settings)
    except typer.Exit:
        raise
    except Exception as error:
        out = _post_failure_output(adapter=adapter, settings=settings, error=error)
    _emit(out)


@app.command("pre", help="Run MemOrch_pre directly and print the JSON result to stdout.")
def pre_command(
    query: str = typer.Argument(..., help="User prompt to plan memories for."),
    session: str = typer.Option("default", "--session", help="Session ID for saved state."),
    cwd: str = typer.Option("", "--cwd", help="Working directory for memory retrieval."),
    mode: Literal["fast", "panel"] | None = typer.Option(
        None, "--mode", help="Override the configured planning mode."
    ),
    backend: Literal[
        "auto", "opencode_http", "opencode_cli", "claude_cli", "openai_compat", "anthropic"
    ]
    | None = typer.Option(None, "--backend", help="Override the configured LLM judge backend."),
    model: str | None = typer.Option(
        None, "--model", help="Override the configured LLM judge model."
    ),
    config: Annotated[Path | None, typer.Option(help="Path to a settings TOML file.")] = None,
) -> None:
    settings = load_settings(config_path=config)
    settings = _with_engine_mode_override(settings, mode=mode)
    settings = _with_llm_overrides(settings, backend=backend, model=model)
    result = asyncio.run(
        run_pre(
            hook_input=HookInput(harness="cli", session_id=session, prompt=query, cwd=cwd),
            store=_make_store(settings),
            llm=_make_llm(settings),
            state_store=_make_state_store(settings),
            settings=settings,
        )
    )
    typer.echo(result.model_dump_json(indent=2))


@app.command("post", help="Run MemOrch_post directly and print the JSON decision to stdout.")
def post_command(
    session: str = typer.Option(..., "--session", help="Session ID with saved MemOrch state."),
    reply: str = typer.Option(..., "--reply", help="Drafted assistant reply to audit."),
    prompt: str = typer.Option("", "--prompt", help="Original user prompt, if known."),
    cwd: str = typer.Option("", "--cwd", help="Working directory for the audited reply."),
    backend: Literal[
        "auto", "opencode_http", "opencode_cli", "claude_cli", "openai_compat", "anthropic"
    ]
    | None = typer.Option(None, "--backend", help="Override the configured LLM judge backend."),
    model: str | None = typer.Option(
        None, "--model", help="Override the configured LLM judge model."
    ),
    config: Annotated[Path | None, typer.Option(help="Path to a settings TOML file.")] = None,
) -> None:
    settings = load_settings(config_path=config)
    settings = _with_llm_overrides(settings, backend=backend, model=model)
    decision = asyncio.run(
        run_post(
            post_input=PostHookInput(
                harness="cli",
                session_id=session,
                assistant_message=reply,
                prompt=prompt,
                cwd=cwd,
            ),
            llm=_make_llm(settings),
            state_store=_make_state_store(settings),
            settings=settings,
        )
    )
    typer.echo(decision.model_dump_json(indent=2))


@app.command("install", help="Print a ready-to-paste hook configuration snippet for a harness.")
def install_command(
    harness: Literal["claude", "agy", "codex", "opencode"] = typer.Option(
        ..., "--harness", help="Coding harness to print an install snippet for."
    ),
    memorch_bin: str = typer.Option("memorch", "--bin", help="Path/name of the memorch binary."),
) -> None:
    typer.echo(harness_for(harness).install_snippet(memorch_bin=memorch_bin))


@app.command(
    "doctor",
    help="Print a JSON status report for the configured judge backend and MemOrch stores.",
)
def doctor_command(
    config: Annotated[Path | None, typer.Option(help="Path to a settings TOML file.")] = None,
) -> None:
    settings = load_settings(config_path=config)
    report = _doctor_report(settings)
    typer.echo(json.dumps(report, indent=2))


def _make_llm(settings: Settings) -> LlmClient:
    return client_for(settings.llm)


def _make_store(settings: Settings) -> MemoryStore:
    return store_for(settings.store)


def _make_state_store(settings: Settings) -> StateStore:
    return state_store_for(settings.store)


def _with_engine_mode_override(
    settings: Settings, *, mode: Literal["fast", "panel"] | None
) -> Settings:
    if mode is None:
        return settings
    return settings.model_copy(update={"engine": settings.engine.model_copy(update={"mode": mode})})


def _with_llm_overrides(
    settings: Settings,
    *,
    backend: Literal[
        "auto", "opencode_http", "opencode_cli", "claude_cli", "openai_compat", "anthropic"
    ]
    | None = None,
    model: str | None = None,
) -> Settings:
    updates: dict[str, Any] = {}
    if backend is not None:
        updates["backend"] = backend
    if model is not None:
        updates["model"] = model
    if not updates:
        return settings
    return settings.model_copy(update={"llm": settings.llm.model_copy(update=updates)})


def _emit(out: HookOutput) -> None:
    if out.stdout:
        sys.stdout.write(out.stdout)
    if out.stderr:
        sys.stderr.write(out.stderr)
    raise typer.Exit(code=out.exit_code)


def _read_payload() -> dict[str, Any]:
    raw = sys.stdin.read()
    if not raw.strip():
        raise ValueError("empty stdin; expected a JSON object")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid JSON on stdin: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError("stdin JSON must be an object")
    return payload


def _pre_output(*, adapter: HarnessHook, settings: Settings) -> HookOutput:
    payload = _read_payload()
    hook_input = adapter.parse_pre(payload, dict(os.environ))
    if hook_input is None:
        return adapter.format_pre("")
    result = asyncio.run(
        run_pre(
            hook_input=hook_input,
            store=_make_store(settings),
            llm=_make_llm(settings),
            state_store=_make_state_store(settings),
            settings=settings,
        )
    )
    return adapter.format_pre(result.context_block)


def _post_output(*, adapter: HarnessHook, settings: Settings) -> HookOutput:
    payload = _read_payload()
    post_input = adapter.parse_post(payload, dict(os.environ))
    if post_input is None:
        return adapter.format_post(AuditDecision(passed=True))
    decision = asyncio.run(
        run_post(
            post_input=post_input,
            llm=_make_llm(settings),
            state_store=_make_state_store(settings),
            settings=settings,
        )
    )
    return adapter.format_post(decision)


def _should_fail_open(settings: Settings) -> bool:
    return settings.engine.fail_open


def _pre_failure_output(
    *, adapter: HarnessHook, settings: Settings, error: Exception
) -> HookOutput:
    if _should_fail_open(settings):
        sys.stderr.write(f"memorch: pre hook failed open: {error}\n")
        return adapter.format_pre("")
    sys.stderr.write(f"memorch: pre hook failed: {error}\n")
    raise typer.Exit(code=1)


def _post_failure_output(
    *, adapter: HarnessHook, settings: Settings, error: Exception
) -> HookOutput:
    if _should_fail_open(settings):
        sys.stderr.write(f"memorch: post hook failed open: {error}\n")
        return adapter.format_post(AuditDecision(passed=True))
    sys.stderr.write(f"memorch: post hook failed: {error}\n")
    raise typer.Exit(code=1)


def _doctor_report(settings: Settings) -> dict[str, Any]:
    opencode_path = shutil.which("opencode")
    opencode_found = opencode_path is not None
    opencode_reachable = _doctor_opencode_reachable(settings)
    ok, backend_check = _doctor_backend_check(
        settings=settings,
        opencode_path=opencode_path,
        opencode_reachable=opencode_reachable,
    )
    return {
        "ok": ok,
        "backend_check": backend_check,
        "opencode_found": opencode_found,
        "opencode_path": opencode_path,
        "opencode_reachable": opencode_reachable,
        "opencode": {
            "found": opencode_found,
            "path": opencode_path,
            "reachable": opencode_reachable,
            "server_url": settings.llm.server_url,
            "model": settings.llm.model,
            "backend": settings.llm.backend,
        },
        "llm": {
            "backend": settings.llm.backend,
            "model": settings.llm.model,
            "server_url": settings.llm.server_url,
        },
        "engine": {"mode": settings.engine.mode, "fail_open": settings.engine.fail_open},
        "memory_dirs": _doctor_memory_dirs(settings),
        "state_dir": _doctor_state_dir(settings),
        "store": {"backend": settings.store.backend},
    }


def _doctor_opencode_reachable(settings: Settings) -> bool:
    if settings.llm.backend not in {"auto", "opencode_http", "opencode_cli"}:
        return False
    try:
        return bool(asyncio.run(OpencodeHttpClient(settings.llm).is_reachable()))
    except Exception:
        return False


def _doctor_backend_check(
    *, settings: Settings, opencode_path: str | None, opencode_reachable: bool
) -> tuple[bool, dict[str, Any]]:
    backend = settings.llm.backend
    opencode_check = _doctor_opencode_check(
        settings=settings,
        opencode_path=opencode_path,
        opencode_reachable=opencode_reachable,
    )
    if backend == "claude_cli":
        return _doctor_claude_backend_check()
    if backend in {"openai_compat", "anthropic"}:
        return _doctor_api_key_backend_check(settings=settings, backend=backend)
    if backend == "opencode_http":
        return opencode_reachable, opencode_check
    if backend == "opencode_cli":
        return opencode_path is not None, opencode_check
    return opencode_path is not None or opencode_reachable, opencode_check


def _doctor_memory_dirs(settings: Settings) -> list[dict[str, Any]]:
    return [_doctor_memory_dir(path) for path in settings.store.resolved_memory_dirs()]


def _doctor_state_dir(settings: Settings) -> dict[str, Any]:
    state_dir_path = settings.store.resolved_state_dir()
    return {"path": str(state_dir_path), "exists": state_dir_path.exists()}


def _doctor_opencode_check(
    *, settings: Settings, opencode_path: str | None, opencode_reachable: bool
) -> dict[str, Any]:
    opencode_found = opencode_path is not None
    return {
        "backend": settings.llm.backend,
        "opencode_found": opencode_found,
        "opencode_path": opencode_path,
        "opencode_reachable": opencode_reachable,
        "reachable": opencode_reachable,
        "found": opencode_found,
        "path": opencode_path,
        "server_url": settings.llm.server_url,
        "model": settings.llm.model,
    }


def _doctor_claude_backend_check() -> tuple[bool, dict[str, Any]]:
    claude_path = shutil.which("claude")
    return claude_path is not None, {
        "backend": "claude_cli",
        "claude_found": claude_path is not None,
        "claude_path": claude_path,
    }


def _doctor_api_key_backend_check(
    *, settings: Settings, backend: str
) -> tuple[bool, dict[str, Any]]:
    api_key_env = _doctor_api_key_env(settings=settings, backend=backend)
    api_key_set = _doctor_api_key_is_set(backend=backend, api_key_env=api_key_env)
    return api_key_set, {
        "backend": backend,
        "api_key_env": api_key_env,
        "api_key_set": api_key_set,
        "base_url": _doctor_resolved_base_url(settings=settings, backend=backend),
    }


def _doctor_api_key_env(*, settings: Settings, backend: str) -> str:
    if settings.llm.api_key_env:
        return settings.llm.api_key_env
    return "OPENAI_API_KEY" if backend == "openai_compat" else "ANTHROPIC_API_KEY"


def _doctor_api_key_is_set(*, backend: str, api_key_env: str) -> bool:
    if backend == "openai_compat" and api_key_env.upper() == "NONE":
        return True
    return bool(os.environ.get(api_key_env))


def _doctor_resolved_base_url(*, settings: Settings, backend: str) -> str:
    if settings.llm.base_url:
        return settings.llm.base_url
    return (
        settings.llm.openai_base_url
        if backend == "openai_compat"
        else settings.llm.anthropic_base_url
    )


def _doctor_memory_dir(path: Path) -> dict[str, Any]:
    exists = path.exists()
    markdown_count = _doctor_markdown_count(path)
    return {
        "path": str(path),
        "exists": exists,
        "markdown_count": markdown_count,
        "count": markdown_count,
    }


def _doctor_markdown_count(path: Path) -> int:
    if not path.exists() or not path.is_dir():
        return 0
    return len(list(path.glob("*.md")))
