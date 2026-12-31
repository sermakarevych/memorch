"""Claude Code hook adapter (``UserPromptSubmit`` / ``Stop``)."""

import json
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


class ClaudeHook(HarnessHook):
    """Translate Claude Code hook JSON into MemOrch domain contracts."""

    name = "claude"

    def parse_pre(self, payload: dict[str, Any], env: dict[str, str]) -> HookInput | None:
        if _is_bypassed(env):
            return None
        prompt = _as_str(payload.get("prompt"))
        if prompt.strip() == "":
            return None
        session_id = _as_str(payload.get("session_id")) or "default"
        cwd = _as_str(payload.get("cwd"))
        return HookInput(
            harness=self.name,
            session_id=session_id,
            prompt=prompt,
            cwd=cwd,
            raw=dict(payload),
        )

    def format_pre(self, context_block: str) -> HookOutput:
        return HookOutput(stdout=context_block, exit_code=0)

    def parse_post(self, payload: dict[str, Any], env: dict[str, str]) -> PostHookInput | None:
        if _is_bypassed(env):
            return None
        if _truthy(payload.get("stop_hook_active")):
            return None
        assistant_message = _as_str(
            payload.get("last_assistant_message") or payload.get("assistant_message")
        )
        if assistant_message.strip() == "":
            return None
        session_id = _as_str(payload.get("session_id")) or "default"
        return PostHookInput(
            harness=self.name,
            session_id=session_id,
            assistant_message=assistant_message,
            cwd=_as_str(payload.get("cwd")),
            prompt=_as_str(payload.get("prompt")),
            continuation_active=False,
            raw=dict(payload),
        )

    def format_post(self, decision: AuditDecision) -> HookOutput:
        if decision.passed:
            return HookOutput(exit_code=0)
        return HookOutput(
            stderr=decision.feedback or "MemOrch audit failed; please revise.",
            exit_code=2,
        )

    def install_snippet(self, memorch_bin: str = "memorch") -> str:
        snippet = {
            "autoMemoryEnabled": False,
            "hooks": {
                "UserPromptSubmit": [
                    {
                        "hooks": [
                            {
                                "type": "command",
                                "command": f"{memorch_bin} hook pre --harness claude",
                            }
                        ]
                    }
                ],
                "Stop": [
                    {
                        "hooks": [
                            {
                                "type": "command",
                                "command": f"{memorch_bin} hook post --harness claude",
                            }
                        ]
                    }
                ],
            },
        }
        return json.dumps(snippet, indent=2)
