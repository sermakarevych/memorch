"""Tests for the harness catalog and package exports."""

import pytest

from memorch.contract import AuditDecision
from memorch.harnesses import (
    HARNESSES,
    AgyHook,
    ClaudeHook,
    CodexHook,
    HarnessHook,
    OpencodeHook,
    harness_for,
)
from memorch.harnesses.catalog import HARNESSES as CATALOG_HARNESSES
from memorch.harnesses.catalog import harness_for as catalog_harness_for

EXPECTED = {
    "agy": AgyHook,
    "claude": ClaudeHook,
    "codex": CodexHook,
    "opencode": OpencodeHook,
}


def test_harnesses_registry_contents() -> None:
    assert HARNESSES == EXPECTED
    assert CATALOG_HARNESSES is HARNESSES
    assert set(HARNESSES) == {"agy", "claude", "codex", "opencode"}


def test_harnesses_values_are_harness_hook_subclasses() -> None:
    for name, cls in HARNESSES.items():
        assert issubclass(cls, HarnessHook)
        instance = cls()
        assert isinstance(instance, HarnessHook)
        assert instance.name == name


@pytest.mark.parametrize("name,cls", list(EXPECTED.items()))
def test_harness_for_returns_correct_instance(name: str, cls: type[HarnessHook]) -> None:
    instance = harness_for(name)
    assert isinstance(instance, cls)
    assert instance.name == name


def test_harness_for_matches_catalog_function() -> None:
    for name in EXPECTED:
        assert type(catalog_harness_for(name)) is type(harness_for(name))


def test_harness_for_returns_fresh_instances() -> None:
    assert harness_for("claude") is not harness_for("claude")


@pytest.mark.parametrize("unknown", ["unknown-harness", "", "cursor", "windsurf"])
def test_harness_for_unknown_raises_value_error_listing_known(unknown: str) -> None:
    with pytest.raises(ValueError) as excinfo:
        harness_for(unknown)
    message = str(excinfo.value)
    for known in ("agy", "claude", "codex", "opencode"):
        assert known in message
    if unknown:
        assert unknown in message


def test_catalog_instances_are_usable_end_to_end() -> None:
    hook = harness_for("claude")
    pre = hook.parse_pre({"session_id": "s1", "prompt": "hi", "cwd": "/tmp"}, {})
    assert pre is not None
    assert pre.harness == "claude"
    post = hook.format_post(AuditDecision(passed=False, feedback="revise"))
    assert post.exit_code == 2
    assert post.stderr == "revise"
