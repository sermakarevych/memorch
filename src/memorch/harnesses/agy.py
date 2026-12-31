import json
from pathlib import Path
from typing import Any

from memorch.contract import AuditDecision, HookInput, HookOutput, PostHookInput
from memorch.harnesses.base import HarnessHook
from memorch.harnesses.payload import as_str, first_non_empty, is_bypassed, is_truthy


class AgyHook(HarnessHook):
    name = "agy"

    def parse_pre(self, payload: dict[str, Any], env: dict[str, str]) -> HookInput | None:
        if is_bypassed(env):
            return None
        invocation_number = _invocation_num(payload.get("invocationNum", 0))
        is_not_first_invocation = invocation_number != 0
        if is_not_first_invocation:
            return None
        prompt = as_str(payload.get("lastUserInput"))
        prompt_is_empty = prompt.strip() == ""
        if prompt_is_empty:
            return None
        session_id = first_non_empty(payload.get("conversationId")) or "default"
        return HookInput(
            harness=self.name,
            session_id=session_id,
            prompt=prompt,
            cwd=as_str(payload.get("cwd")),
            raw=dict(payload),
        )

    def format_pre(self, context_block: str) -> HookOutput:
        context_block_is_empty = context_block.strip() == ""
        if context_block_is_empty:
            return HookOutput(stdout="{}", exit_code=0)
        stdout = json.dumps({"injectSteps": [{"systemMessage": {"systemMessage": context_block}}]})
        return HookOutput(stdout=stdout, exit_code=0)

    def parse_post(self, payload: dict[str, Any], env: dict[str, str]) -> PostHookInput | None:
        if is_bypassed(env):
            return None
        continuation_is_active = is_truthy(payload.get("continuationActive", False)) or is_truthy(
            payload.get("continuation_active", False)
        )
        if continuation_is_active:
            return None
        assistant_message = first_non_empty(
            payload.get("lastAssistantMessage"),
            payload.get("last_assistant_message"),
        )
        assistant_message_is_empty = assistant_message.strip() == ""
        if assistant_message_is_empty:
            transcript_path = first_non_empty(
                payload.get("transcriptPath"),
                payload.get("transcript_path"),
            )
            assistant_message = _read_last_assistant_from_transcript(transcript_path)
        assistant_message_is_empty = assistant_message.strip() == ""
        if assistant_message_is_empty:
            return None
        session_id = first_non_empty(payload.get("conversationId")) or "default"
        return PostHookInput(
            harness=self.name,
            session_id=session_id,
            assistant_message=assistant_message,
            cwd=as_str(payload.get("cwd")),
            prompt=as_str(payload.get("lastUserInput")),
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
    transcript_lines = _read_transcript_lines(transcript_path)
    for line in reversed(transcript_lines):
        assistant_content = _assistant_content_from_transcript_line(line)
        content_is_present = assistant_content != ""
        if content_is_present:
            return assistant_content
    return ""


def _read_transcript_lines(transcript_path: str) -> list[str]:
    if not transcript_path:
        return []
    path = Path(transcript_path).expanduser()
    try:
        if not path.is_file():
            return []
        return path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []


def _assistant_content_from_transcript_line(line: str) -> str:
    stripped_line = line.strip()
    if not stripped_line:
        return ""
    try:
        parsed_line = json.loads(stripped_line)
    except json.JSONDecodeError:
        return ""
    if not isinstance(parsed_line, dict):
        return ""
    return _assistant_content_from_transcript_entry(parsed_line)


def _assistant_content_from_transcript_entry(entry: dict[str, Any]) -> str:
    if not _is_assistant_transcript_entry(entry):
        return ""
    content = entry.get("content")
    if not isinstance(content, str):
        return ""
    content_is_empty = content.strip() == ""
    if content_is_empty:
        return ""
    return content


def _is_assistant_transcript_entry(entry: dict[str, Any]) -> bool:
    return entry.get("type") == "PLANNER_RESPONSE" or entry.get("role") == "assistant"
