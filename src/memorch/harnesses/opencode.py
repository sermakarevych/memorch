import json
from pathlib import Path
from string import Template
from typing import Any

from memorch.contract import AuditDecision, HookInput, HookOutput, PostHookInput
from memorch.harnesses.base import HarnessHook
from memorch.harnesses.payload import as_str, first_non_empty, is_bypassed, is_truthy

_INSTALL_TEMPLATE_PATH = Path(__file__).parent / "templates" / "opencode_install.txt"
_PLUGIN_TEMPLATE_PATH = Path(__file__).parent / "templates" / "opencode_plugin.ts"


class OpencodeHook(HarnessHook):
    name = "opencode"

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
        system_blocks = [context_block] if context_block.strip() else []
        stdout = json.dumps({"system_blocks": system_blocks})
        return HookOutput(stdout=stdout, exit_code=0)

    def parse_post(self, payload: dict[str, Any], env: dict[str, str]) -> PostHookInput | None:
        if is_bypassed(env):
            return None
        continuation_is_active = is_truthy(payload.get("continuation_active")) or is_truthy(
            payload.get("continuationActive")
        )
        if continuation_is_active:
            return None
        assistant_message = first_non_empty(
            payload.get("assistant_message"),
            payload.get("last_assistant_message"),
            payload.get("assistantMessage"),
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
        stdout = json.dumps({"passed": decision.passed, "feedback": decision.feedback})
        return HookOutput(stdout=stdout, exit_code=0)

    def install_snippet(self, memorch_bin: str = "memorch") -> str:
        install_instructions = _read_and_render_template(_INSTALL_TEMPLATE_PATH, memorch_bin)
        plugin_source = _read_and_render_template(_PLUGIN_TEMPLATE_PATH, memorch_bin)
        return f"{install_instructions}\n\n{plugin_source}"


def _session_id(payload: dict[str, Any]) -> str:
    return first_non_empty(payload.get("session_id"), payload.get("sessionID")) or "default"


def _read_and_render_template(template_path: Path, memorch_bin: str) -> str:
    template_text = template_path.read_text(encoding="utf-8")
    rendered_template = Template(template_text).safe_substitute(memorch_bin=memorch_bin)
    return rendered_template.rstrip("\n")
