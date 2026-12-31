"""Antigravity (``agy``) hook adapter (``PreInvocation`` / ``Stop``).

Antigravity speaks strict camelCase JSON (``conversationId``,
``lastUserInput``, ``invocationNum`` ...), unlike the snake_case
harnesses.  This adapter is the one place allowed to read a transcript
file, because Antigravity's Stop payload may omit the final assistant
reply from stdin.
"""

import json
from pathlib import Path
from typing import Any

from memorch.contract import AuditDecision, HookInput, HookOutput, PostHookInput
from memorch.harnesses.base import HarnessHook

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


def _is_bypassed(env: dict[str, str]) -> bool:
    return env.get("MEMORCH_BYPASS", "").strip().lower() in _TRUE_VALUES


def _as_str(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    return str(value)


def _truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in _TRUE_VALUES
    return bool(value)


def _invocation_num(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return 0
    return 0


def _read_last_assistant_from_transcript(transcript_path: str) -> str:
    """Return the last assistant text from a JSONL transcript, or ``""``.

    Lines are scanned in reverse looking for JSON objects whose
    ``type`` is ``"PLANNER_RESPONSE"`` or whose ``role`` is
    ``"assistant"``, with a non-empty string ``content``.
    """
    if not transcript_path:
        return ""
    path = Path(transcript_path).expanduser()
    try:
        if not path.is_file():
            return ""
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    for line in reversed(lines):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        if obj.get("type") == "PLANNER_RESPONSE" or obj.get("role") == "assistant":
            content = obj.get("content")
            if isinstance(content, str) and content.strip() != "":
                return content
    return ""


class AgyHook(HarnessHook):
    """Translate Antigravity camelCase hook JSON into MemOrch contracts."""

    name = "agy"

    def parse_pre(self, payload: dict[str, Any], env: dict[str, str]) -> HookInput | None:
        if _is_bypassed(env):
            return None
        if _invocation_num(payload.get("invocationNum", 0)) != 0:
            return None
        prompt = _as_str(payload.get("lastUserInput"))
        if prompt.strip() == "":
            return None
        session_id = _as_str(payload.get("conversationId")) or "default"
        cwd = _as_str(payload.get("cwd"))
        return HookInput(
            harness=self.name,
            session_id=session_id,
            prompt=prompt,
            cwd=cwd,
            raw=dict(payload),
        )

    def format_pre(self, context_block: str) -> HookOutput:
        if context_block.strip() == "":
            return HookOutput(stdout="{}", exit_code=0)
        stdout = json.dumps({"injectSteps": [{"systemMessage": {"systemMessage": context_block}}]})
        return HookOutput(stdout=stdout, exit_code=0)

    def parse_post(self, payload: dict[str, Any], env: dict[str, str]) -> PostHookInput | None:
        if _is_bypassed(env):
            return None
        if _truthy(payload.get("continuationActive", False)) or _truthy(
            payload.get("continuation_active", False)
        ):
            return None
        assistant_message = _as_str(
            payload.get("lastAssistantMessage") or payload.get("last_assistant_message")
        )
        if assistant_message.strip() == "":
            transcript_path = _as_str(
                payload.get("transcriptPath") or payload.get("transcript_path")
            )
            assistant_message = _read_last_assistant_from_transcript(transcript_path)
        if assistant_message.strip() == "":
            return None
        session_id = _as_str(payload.get("conversationId")) or "default"
        return PostHookInput(
            harness=self.name,
            session_id=session_id,
            assistant_message=assistant_message,
            cwd=_as_str(payload.get("cwd")),
            prompt=_as_str(payload.get("lastUserInput")),
            continuation_active=False,
            raw=dict(payload),
        )

    def format_post(self, decision: AuditDecision) -> HookOutput:
        if decision.passed:
            return HookOutput(stdout="{}", exit_code=0)
        stdout = json.dumps(
            {
                "decision": "continue",
                "reason": decision.feedback or "MemOrch audit failed; please revise.",
            }
        )
        return HookOutput(stdout=stdout, exit_code=0)

    def install_snippet(self, memorch_bin: str = "memorch") -> str:
        snippet = {
            "memorch": {
                "PreInvocation": [
                    {
                        "type": "command",
                        "command": f"{memorch_bin} hook pre --harness agy",
                    }
                ],
                "Stop": [
                    {
                        "type": "command",
                        "command": f"{memorch_bin} hook post --harness agy",
                    }
                ],
            }
        }
        return json.dumps(snippet, indent=2)
