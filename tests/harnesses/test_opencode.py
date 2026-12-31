import json
from pathlib import Path

import pytest

from memorch.contract import AuditDecision
from memorch.harnesses.base import HarnessHook
from memorch.harnesses.opencode import OpencodeHook

BYPASS_VALUES = ["1", "true", "yes", "on", " TRUE ", "Yes"]

REPO_ROOT = Path(__file__).resolve().parents[2]
PLUGIN_PATH = REPO_ROOT / "plugins" / "opencode" / "memorch.ts"
PLUGIN_TEMPLATE_PATH = (
    REPO_ROOT / "src" / "memorch" / "harnesses" / "templates" / "opencode_plugin.ts"
)
INSTALL_TEMPLATE_PATH = (
    REPO_ROOT / "src" / "memorch" / "harnesses" / "templates" / "opencode_install.txt"
)


@pytest.fixture
def hook() -> OpencodeHook:
    return OpencodeHook()


def test_is_harness_hook_with_name(hook: OpencodeHook) -> None:
    assert isinstance(hook, HarnessHook)
    assert hook.name == "opencode"


def test_parse_pre_session_id(hook: OpencodeHook) -> None:
    payload = {"session_id": "s1", "sessionID": "s-other", "prompt": "hello", "cwd": "/tmp"}
    result = hook.parse_pre(payload, {})
    assert result is not None
    assert result.harness == "opencode"
    assert result.session_id == "s1"
    assert result.prompt == "hello"
    assert result.cwd == "/tmp"
    assert result.raw == payload


def test_parse_pre_falls_back_to_session_id_camel(hook: OpencodeHook) -> None:
    result = hook.parse_pre({"sessionID": "s2", "prompt": "hi"}, {})
    assert result is not None
    assert result.session_id == "s2"


def test_parse_pre_default_session(hook: OpencodeHook) -> None:
    result = hook.parse_pre({"prompt": "hi"}, {})
    assert result is not None
    assert result.session_id == "default"


@pytest.mark.parametrize("prompt", ["", "   "])
def test_parse_pre_empty_prompt_returns_none(hook: OpencodeHook, prompt: str) -> None:
    assert hook.parse_pre({"session_id": "s1", "prompt": prompt}, {}) is None


@pytest.mark.parametrize("value", BYPASS_VALUES)
def test_parse_pre_bypass_env_guard(hook: OpencodeHook, value: str) -> None:
    payload = {"session_id": "s1", "prompt": "hello"}
    assert hook.parse_pre(payload, {"MEMORCH_BYPASS": value}) is None


@pytest.mark.parametrize("value", BYPASS_VALUES)
def test_parse_post_bypass_env_guard(hook: OpencodeHook, value: str) -> None:
    payload = {"session_id": "s1", "assistant_message": "done"}
    assert hook.parse_post(payload, {"MEMORCH_BYPASS": value}) is None


@pytest.mark.parametrize("block", ["", "   ", "\n"])
def test_format_pre_empty_context_gives_empty_system_blocks(hook: OpencodeHook, block: str) -> None:
    out = hook.format_pre(block)
    assert out.exit_code == 0
    assert json.loads(out.stdout) == {"system_blocks": []}


def test_format_pre_nonempty_context_json_contract(hook: OpencodeHook) -> None:
    out = hook.format_pre("memory block")
    assert out.exit_code == 0
    assert json.loads(out.stdout) == {"system_blocks": ["memory block"]}


def test_format_pre_preserves_context_verbatim(hook: OpencodeHook) -> None:
    out = hook.format_pre("  padded block  ")
    assert json.loads(out.stdout) == {"system_blocks": ["  padded block  "]}


def test_parse_post_basic(hook: OpencodeHook) -> None:
    payload = {
        "session_id": "s1",
        "assistant_message": "all done",
        "prompt": "original ask",
        "cwd": "/tmp/proj",
        "continuation_active": False,
    }
    result = hook.parse_post(payload, {})
    assert result is not None
    assert result.harness == "opencode"
    assert result.session_id == "s1"
    assert result.assistant_message == "all done"
    assert result.prompt == "original ask"
    assert result.cwd == "/tmp/proj"
    assert result.continuation_active is False
    assert result.raw == payload


def test_parse_post_falls_back_to_session_id_camel(hook: OpencodeHook) -> None:
    result = hook.parse_post({"sessionID": "s9", "assistant_message": "x"}, {})
    assert result is not None
    assert result.session_id == "s9"


def test_parse_post_continuation_active_skips(hook: OpencodeHook) -> None:
    payload = {"session_id": "s1", "assistant_message": "x", "continuation_active": True}
    assert hook.parse_post(payload, {}) is None


def test_parse_post_continuation_active_camel_skips(hook: OpencodeHook) -> None:
    payload = {"session_id": "s1", "assistant_message": "x", "continuationActive": True}
    assert hook.parse_post(payload, {}) is None


@pytest.mark.parametrize("message", ["", "   "])
def test_parse_post_empty_assistant_returns_none(hook: OpencodeHook, message: str) -> None:
    payload = {"session_id": "s1", "assistant_message": message}
    assert hook.parse_post(payload, {}) is None


def test_format_post_passed_json_contract(hook: OpencodeHook) -> None:
    out = hook.format_post(AuditDecision(passed=True, feedback=""))
    assert out.exit_code == 0
    assert json.loads(out.stdout) == {"passed": True, "feedback": ""}


def test_format_post_failed_json_contract(hook: OpencodeHook) -> None:
    out = hook.format_post(AuditDecision(passed=False, feedback="please revise"))
    assert out.exit_code == 0
    assert json.loads(out.stdout) == {"passed": False, "feedback": "please revise"}


def test_install_snippet_references_plugin_path_and_bypass(hook: OpencodeHook) -> None:
    snippet = hook.install_snippet()
    assert "plugins/opencode/memorch.ts" in snippet
    assert "MEMORCH_BYPASS=1" in snippet
    assert "experimental.chat.system.transform" in snippet
    assert "memorch hook pre --harness opencode" in snippet


def test_install_snippet_custom_bin(hook: OpencodeHook) -> None:
    snippet = hook.install_snippet("/opt/bin/memorch")
    assert "/opt/bin/memorch hook pre --harness opencode" in snippet
    assert "MEMORCH_BYPASS=1" in snippet


def test_typescript_plugin_file_exists_with_required_behavior() -> None:
    assert PLUGIN_PATH.is_file()
    source = PLUGIN_PATH.read_text(encoding="utf-8")
    assert "export const MemOrchPlugin" in source
    assert "export default" not in source
    assert "experimental.chat.system.transform" in source
    assert 'process.env.MEMORCH_BYPASS === "1"' in source
    assert "execFileSync" in source
    assert "child_process" in source
    assert "memorch" in source
    assert '"hook", "pre", "--harness", "opencode"' in source or (
        "hook pre --harness opencode" in source
    )
    assert "system_blocks" in source
    assert "output.system" in source
    assert "push" in source
    assert "HOOK_TIMEOUT_MS = 10_000" in source
    assert "timeout: HOOK_TIMEOUT_MS" in source
    assert "function extractSystemBlocks(raw: string): string[]" in source
    assert "process.stderr.write(" in source
    assert "Map<string," in source
    assert "cachedSystemBlocksBySessionId" in source
    assert "prompt" in source
    assert "blocks" in source


def test_typescript_plugin_has_no_comments_or_unchecked_casts() -> None:
    source = PLUGIN_PATH.read_text(encoding="utf-8")
    assert "//" not in source
    assert "/*" not in source
    assert " as " not in source
    assert "catch {" not in source


def test_plugin_template_matches_plugin_file_with_memorch_bin_substituted() -> None:
    assert PLUGIN_TEMPLATE_PATH.is_file()
    template_source = PLUGIN_TEMPLATE_PATH.read_text(encoding="utf-8")
    plugin_source = PLUGIN_PATH.read_text(encoding="utf-8")
    assert "$memorch_bin" in template_source
    assert template_source.replace("$memorch_bin", "memorch") == plugin_source


def test_install_template_exists_with_memorch_bin_placeholder() -> None:
    assert INSTALL_TEMPLATE_PATH.is_file()
    template_source = INSTALL_TEMPLATE_PATH.read_text(encoding="utf-8")
    assert "$memorch_bin" in template_source
    assert "plugins/opencode/memorch.ts" in template_source
    assert "MEMORCH_BYPASS=1" in template_source


def test_install_snippet_has_no_unsubstituted_placeholder(hook: OpencodeHook) -> None:
    snippet = hook.install_snippet("/opt/bin/memorch")
    assert "$memorch_bin" not in snippet
    assert "__MEMORCH_BIN__" not in snippet
