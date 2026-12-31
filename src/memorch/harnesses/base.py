"""Pure-translation hook adapter contract (inspired by agentic_factory's Harness ABC)."""

from abc import ABC, abstractmethod
from typing import Any

from memorch.contract import AuditDecision, HookInput, HookOutput, PostHookInput


class HarnessHook(ABC):
    """Maps one coding harness's native hook protocol into MemOrch's domain contracts.

    Sync on purpose: pure translation with no LLM calls or network I/O.
    """

    name: str = ""

    @abstractmethod
    def parse_pre(self, payload: dict[str, Any], env: dict[str, str]) -> HookInput | None:
        """Translate a native pre-turn hook JSON payload into `HookInput`.

        Return ``None`` when the hook should no-op (e.g., bypassed session,
        non-zero invocation index, or empty prompt).
        """

    @abstractmethod
    def format_pre(self, context_block: str) -> HookOutput:
        """Translate a formatted Active/Shadow memory block into native hook output.

        When ``context_block`` is empty, return a no-op ``HookOutput``.
        """

    @abstractmethod
    def parse_post(self, payload: dict[str, Any], env: dict[str, str]) -> PostHookInput | None:
        """Translate a native post-turn hook JSON payload into `PostHookInput`.

        Return ``None`` when the hook should no-op (e.g., already in a stop
        continuation loop, bypassed session, or no assistant message).
        """

    @abstractmethod
    def format_post(self, decision: AuditDecision) -> HookOutput:
        """Translate an `AuditDecision` into native stop-hook output."""

    @abstractmethod
    def install_snippet(self, memorch_bin: str = "memorch") -> str:
        """Return a ready-to-paste configuration snippet (JSON or TS) for this harness."""
