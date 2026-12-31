"""Typer CLI for MemOrch hooks and direct agent-friendly commands."""

import asyncio
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Annotated, Any, Literal

import typer

from memorch.contract import AuditDecision, HookInput, HookOutput, PostHookInput
from memorch.engine import run_post, run_pre
from memorch.harnesses import harness_for
from memorch.llm import LlmClient, OpencodeHttpClient, client_for
from memorch.settings import load_settings
from memorch.settings.model import Settings
from memorch.store import MemoryStore, StateStore, state_store_for, store_for

app = typer.Typer(help="MemOrch: harness-agnostic memory orchestration for coding agents.")
hook_app = typer.Typer(help="Hook commands invoked by coding harnesses over stdin/stdout.")
app.add_typer(hook_app, name="hook")


def _make_llm(settings: Settings) -> LlmClient:
    return client_for(settings.llm)


def _make_store(settings: Settings) -> MemoryStore:
    return store_for(settings.store)


def _make_state_store(settings: Settings) -> StateStore:
    return state_store_for(settings.store)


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
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON on stdin: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("stdin JSON must be an object")
    return payload


@hook_app.command("pre")
def hook_pre(
    harness: Literal["claude", "agy", "codex", "opencode"] = typer.Option(
        ..., "--harness", help="Coding harness that invoked this hook."
    ),
    config: Annotated[Path | None, typer.Option(help="Path to a settings TOML file.")] = None,
) -> None:
    """Run MemOrch_pre for a harness pre-turn hook payload read from stdin."""
    settings = load_settings(config_path=config)
    adapter = harness_for(harness)
    try:
        payload = _read_payload()
        hook_input = adapter.parse_pre(payload, dict(os.environ))
        if hook_input is None:
            out = adapter.format_pre("")
        else:
            result = asyncio.run(
                run_pre(
                    hook_input,
                    _make_store(settings),
                    _make_llm(settings),
                    _make_state_store(settings),
                    settings,
                )
            )
            out = adapter.format_pre(result.context_block)
    except typer.Exit:
        raise
    except Exception as exc:
        if settings.engine.fail_open:
            sys.stderr.write(f"memorch: pre hook failed open: {exc}\n")
            out = adapter.format_pre("")
        else:
            sys.stderr.write(f"memorch: pre hook failed: {exc}\n")
            raise typer.Exit(code=1) from None
    _emit(out)


@hook_app.command("post")
def hook_post(
    harness: Literal["claude", "agy", "codex", "opencode"] = typer.Option(
        ..., "--harness", help="Coding harness that invoked this hook."
    ),
    config: Annotated[Path | None, typer.Option(help="Path to a settings TOML file.")] = None,
) -> None:
    """Run MemOrch_post for a harness post-turn hook payload read from stdin."""
    settings = load_settings(config_path=config)
    adapter = harness_for(harness)
    try:
        payload = _read_payload()
        post_input = adapter.parse_post(payload, dict(os.environ))
        if post_input is None:
            out = adapter.format_post(AuditDecision(passed=True))
        else:
            decision = asyncio.run(
                run_post(
                    post_input,
                    _make_llm(settings),
                    _make_state_store(settings),
                    settings,
                )
            )
            out = adapter.format_post(decision)
    except typer.Exit:
        raise
    except Exception as exc:
        if settings.engine.fail_open:
            sys.stderr.write(f"memorch: post hook failed open: {exc}\n")
            out = adapter.format_post(AuditDecision(passed=True))
        else:
            sys.stderr.write(f"memorch: post hook failed: {exc}\n")
            raise typer.Exit(code=1) from None
    _emit(out)


@app.command("pre")
def pre_command(
    query: str = typer.Argument(..., help="User prompt to plan memories for."),
    session: str = typer.Option("default", "--session", help="Session ID for saved state."),
    cwd: str = typer.Option("", "--cwd", help="Working directory for memory retrieval."),
    mode: Literal["fast", "panel"] | None = typer.Option(
        None, "--mode", help="Override the configured planning mode."
    ),
    config: Annotated[Path | None, typer.Option(help="Path to a settings TOML file.")] = None,
) -> None:
    """Run MemOrch_pre directly and print the JSON result to stdout."""
    settings = load_settings(config_path=config)
    if mode is not None:
        settings = settings.model_copy(
            update={"engine": settings.engine.model_copy(update={"mode": mode})}
        )
    result = asyncio.run(
        run_pre(
            HookInput(harness="cli", session_id=session, prompt=query, cwd=cwd),
            _make_store(settings),
            _make_llm(settings),
            _make_state_store(settings),
            settings,
        )
    )
    typer.echo(result.model_dump_json(indent=2))


@app.command("post")
def post_command(
    session: str = typer.Option(..., "--session", help="Session ID with saved MemOrch state."),
    reply: str = typer.Option(..., "--reply", help="Drafted assistant reply to audit."),
    prompt: str = typer.Option("", "--prompt", help="Original user prompt, if known."),
    cwd: str = typer.Option("", "--cwd", help="Working directory for the audited reply."),
    config: Annotated[Path | None, typer.Option(help="Path to a settings TOML file.")] = None,
) -> None:
    """Run MemOrch_post directly and print the JSON decision to stdout."""
    settings = load_settings(config_path=config)
    decision = asyncio.run(
        run_post(
            PostHookInput(
                harness="cli",
                session_id=session,
                assistant_message=reply,
                prompt=prompt,
                cwd=cwd,
            ),
            _make_llm(settings),
            _make_state_store(settings),
            settings,
        )
    )
    typer.echo(decision.model_dump_json(indent=2))


@app.command("install")
def install_command(
    harness: Literal["claude", "agy", "codex", "opencode"] = typer.Option(
        ..., "--harness", help="Coding harness to print an install snippet for."
    ),
    memorch_bin: str = typer.Option("memorch", "--bin", help="Path/name of the memorch binary."),
) -> None:
    """Print a ready-to-paste hook configuration snippet for a harness."""
    typer.echo(harness_for(harness).install_snippet(memorch_bin=memorch_bin))


@app.command("doctor")
def doctor_command(
    config: Annotated[Path | None, typer.Option(help="Path to a settings TOML file.")] = None,
) -> None:
    """Print a JSON status report for the OpenCode judge and MemOrch stores."""
    settings = load_settings(config_path=config)
    opencode_path = shutil.which("opencode")
    try:
        reachable = asyncio.run(OpencodeHttpClient(settings.llm).is_reachable())
    except Exception:  # noqa: BLE001 - a probe must never raise
        reachable = False

    memory_dirs: list[dict[str, object]] = []
    for path in settings.store.resolved_memory_dirs():
        exists = path.exists()
        count = len(list(path.glob("*.md"))) if exists and path.is_dir() else 0
        memory_dirs.append(
            {"path": str(path), "exists": exists, "markdown_count": count, "count": count}
        )

    state_dir_path = settings.store.resolved_state_dir()
    state_dir = {"path": str(state_dir_path), "exists": state_dir_path.exists()}
    opencode_found = opencode_path is not None
    report = {
        "ok": opencode_found and reachable,
        "opencode_found": opencode_found,
        "opencode_path": opencode_path,
        "opencode_reachable": reachable,
        "opencode": {
            "found": opencode_found,
            "path": opencode_path,
            "reachable": reachable,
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
        "memory_dirs": memory_dirs,
        "state_dir": state_dir,
        "store": {"backend": settings.store.backend},
    }
    typer.echo(json.dumps(report, indent=2))


def main() -> None:
    app()
