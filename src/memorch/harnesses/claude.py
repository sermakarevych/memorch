import json
from typing import Any

from memorch.contract import AuditDecision, HookInput, HookOutput, PostHookInput
from memorch.harnesses.base import HarnessHook
from memorch.harnesses.payload import as_str, first_non_empty, is_bypassed, is_truthy


class ClaudeHook(HarnessHook):
    name = "claude"

    def parse_pre(self, payload: dict[str, Any], env: dict[str, str]) -> HookInput | None:
        if is_bypassed(env):
            return None
        prompt = as_str(payload.get("prompt"))
        prompt_is_empty = prompt.strip() == ""
        if prompt_is_empty:
            return None
        session_id = first_non_empty(payload.get("session_id")) or "default"
        return HookInput(
            harness=self.name,
            session_id=session_id,
            prompt=prompt,
            cwd=as_str(payload.get("cwd")),
            raw=dict(payload),
        )

    def format_pre(self, context_block: str) -> HookOutput:
        return HookOutput(stdout=context_block, exit_code=0)

    def parse_post(self, payload: dict[str, Any], env: dict[str, str]) -> PostHookInput | None:
        if is_bypassed(env):
            return None
        stop_hook_is_active = is_truthy(payload.get("stop_hook_active"))
        if stop_hook_is_active:
            return None
        assistant_message = first_non_empty(
            payload.get("last_assistant_message"),
            payload.get("assistant_message"),
        )
        assistant_message_is_empty = assistant_message.strip() == ""
        if assistant_message_is_empty:
            return None
        session_id = first_non_empty(payload.get("session_id")) or "default"
        return PostHookInput(
            harness=self.name,
            session_id=session_id,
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
