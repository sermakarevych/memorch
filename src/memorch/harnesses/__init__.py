"""Harness hook adapters: pure sync translation into MemOrch contracts."""

from memorch.harnesses.agy import AgyHook
from memorch.harnesses.base import HarnessHook
from memorch.harnesses.catalog import HARNESSES, harness_for
from memorch.harnesses.claude import ClaudeHook
from memorch.harnesses.codex import CodexHook
from memorch.harnesses.opencode import OpencodeHook

__all__ = [
    "HARNESSES",
    "AgyHook",
    "ClaudeHook",
    "CodexHook",
    "HarnessHook",
    "OpencodeHook",
    "harness_for",
]
