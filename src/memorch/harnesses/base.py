from abc import ABC, abstractmethod
from typing import Any

from memorch.contract import AuditDecision, HookInput, HookOutput, PostHookInput


class HarnessHook(ABC):
    name: str = ""

    @abstractmethod
    def parse_pre(self, payload: dict[str, Any], env: dict[str, str]) -> HookInput | None: ...

    @abstractmethod
    def format_pre(self, context_block: str) -> HookOutput: ...

    @abstractmethod
    def parse_post(self, payload: dict[str, Any], env: dict[str, str]) -> PostHookInput | None: ...

    @abstractmethod
    def format_post(self, decision: AuditDecision) -> HookOutput: ...

    @abstractmethod
    def install_snippet(self, memorch_bin: str = "memorch") -> str: ...
