import json
from typing import Any

from memorch.contract import AuditDecision, HookInput, HookOutput, PostHookInput
from memorch.harnesses.base import HarnessHook
from memorch.harnesses.payload import as_str, first_non_empty, is_bypassed, is_truthy


class CodexHook(HarnessHook):
    name = "codex"

    def parse_pre(self, payload: dict[str, Any], env: dict[str, str]) -> HookInput | None:
        if is_bypassed(env):
            return None
        prompt = as_str(payload.get("prompt"))
        prompt_is_empty = prompt.strip() == ""
        if prompt_is_empty:
            return None
        return HookInput(
            harness=self.name,
            session_id=_session_id(payload),
            prompt=prompt,
            cwd=as_str(payload.get("cwd")),
            raw=dict(payload),
        )

    def format_pre(self, context_block: str) -> HookOutput:
        return HookOutput(stdout=context_block, exit_code=0)

    def parse_post(self, payload: dict[str, Any], env: dict[str, str]) -> PostHookInput | None:
        if is_bypassed(env):
            return None
        stop_or_continuation_is_active = is_truthy(payload.get("stop_hook_active")) or is_truthy(
            payload.get("continuation_active")
        )
        if stop_or_continuation_is_active:
            return None
        assistant_message = first_non_empty(
            payload.get("last_assistant_message"),
            payload.get("assistant_message"),
            payload.get("output"),
        )
        assistant_message_is_empty = assistant_message.strip() == ""
        if assistant_message_is_empty:
            return None
        return PostHookInput(
            harness=self.name,
            session_id=_session_id(payload),
            assistant_message=assistant_message,
            cwd=as_str(payload.get("cwd")),
            prompt=as_str(payload.get("prompt")),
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
            "hooks": {
                "UserPromptSubmit": [
                    {
                        "hooks": [
                            {
                                "type": "command",
                                "command": f"{memorch_bin} hook pre --harness codex",
                            }
                        ]
                    }
                ],
                "Stop": [
                    {
                        "hooks": [
                            {
                                "type": "command",
                                "command": f"{memorch_bin} hook post --harness codex",
                            }
                        ]
                    }
                ],
            }
        }
        return json.dumps(snippet, indent=2)


def _session_id(payload: dict[str, Any]) -> str:
    return (
        first_non_empty(
            payload.get("session_id"),
            payload.get("turn_id"),
            payload.get("thread_id"),
        )
        or "default"
    )
