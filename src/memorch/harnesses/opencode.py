"""OpenCode hook adapter (plugin-based, see ``plugins/opencode/memorch.ts``)."""

import json
from typing import Any

from memorch.contract import AuditDecision, HookInput, HookOutput, PostHookInput
from memorch.harnesses.base import HarnessHook

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})

_PLUGIN_SNIPPET_TEMPLATE = """\
import { execFileSync } from "node:child_process";

// Invokes `__MEMORCH_BIN__ hook pre --harness opencode` and injects any
// returned `system_blocks` into the system prompt.
export const MemOrchPlugin = async () => {
  return {
    "experimental.chat.system.transform": async (input, output) => {
      if (process.env.MEMORCH_BYPASS === "1") {
        return;
      }
      try {
        const payload = {
          session_id: input.sessionID ?? input.session_id ?? "default",
          prompt: typeof input.prompt === "string" ? input.prompt : "",
          cwd: typeof input.cwd === "string" && input.cwd ? input.cwd : process.cwd(),
        };
        const stdout = execFileSync(
          "__MEMORCH_BIN__",
          ["hook", "pre", "--harness", "opencode"],
          { input: JSON.stringify(payload), encoding: "utf-8", timeout: 10000 },
        );
        const parsed = JSON.parse(stdout);
        if (Array.isArray(parsed.system_blocks)) {
          for (const block of parsed.system_blocks) {
            if (typeof block === "string" && block) {
              output.system.push(block);
            }
          }
        }
      } catch {
        return;
      }
    },
  };
};
"""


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


def _session_id(payload: dict[str, Any]) -> str:
    return _as_str(payload.get("session_id") or payload.get("sessionID")) or "default"


class OpencodeHook(HarnessHook):
    """Translate OpenCode plugin JSON into MemOrch domain contracts."""

    name = "opencode"

    def parse_pre(self, payload: dict[str, Any], env: dict[str, str]) -> HookInput | None:
        if _is_bypassed(env):
            return None
        prompt = _as_str(payload.get("prompt"))
        if prompt.strip() == "":
            return None
        return HookInput(
            harness=self.name,
            session_id=_session_id(payload),
            prompt=prompt,
            cwd=_as_str(payload.get("cwd")),
            raw=dict(payload),
        )

    def format_pre(self, context_block: str) -> HookOutput:
        stdout = json.dumps({"system_blocks": [context_block] if context_block.strip() else []})
        return HookOutput(stdout=stdout, exit_code=0)

    def parse_post(self, payload: dict[str, Any], env: dict[str, str]) -> PostHookInput | None:
        if _is_bypassed(env):
            return None
        continuation_active = _truthy(payload.get("continuation_active")) or _truthy(
            payload.get("continuationActive")
        )
        if continuation_active:
            return None
        assistant_message = _as_str(
            payload.get("assistant_message")
            or payload.get("last_assistant_message")
            or payload.get("assistantMessage")
            or payload.get("output")
        )
        if assistant_message.strip() == "":
            return None
        return PostHookInput(
            harness=self.name,
            session_id=_session_id(payload),
            assistant_message=assistant_message,
            cwd=_as_str(payload.get("cwd")),
            prompt=_as_str(payload.get("prompt")),
            continuation_active=False,
            raw=dict(payload),
        )

    def format_post(self, decision: AuditDecision) -> HookOutput:
        stdout = json.dumps({"passed": decision.passed, "feedback": decision.feedback})
        return HookOutput(stdout=stdout, exit_code=0)

    def install_snippet(self, memorch_bin: str = "memorch") -> str:
        snippet = _PLUGIN_SNIPPET_TEMPLATE.replace("__MEMORCH_BIN__", memorch_bin)
        instructions = (
            "# OpenCode: install the MemOrch plugin\n"
            "# 1. Copy plugins/opencode/memorch.ts into your OpenCode plugin\n"
            "#    directory (e.g. ~/.config/opencode/plugins/memorch.ts or\n"
            "#    .opencode/plugins/memorch.ts in your project).\n"
            "# 2. Make sure the memorch binary is on PATH. Manual smoke test:\n"
            f"#    {memorch_bin} hook pre --harness opencode\n"
            "# 3. Always set MEMORCH_BYPASS=1 when spawning judge/opencode\n"
            "#    subprocesses from MemOrch so the plugin never recurses into\n"
            "#    itself (the plugin returns immediately when MEMORCH_BYPASS=1).\n"
            "#\n"
            "# Plugin source: plugins/opencode/memorch.ts\n"
        )
        return instructions + "\n" + snippet
