from memorch.harnesses.agy import AgyHook
from memorch.harnesses.base import HarnessHook
from memorch.harnesses.claude import ClaudeHook
from memorch.harnesses.codex import CodexHook
from memorch.harnesses.opencode import OpencodeHook

HARNESSES: dict[str, type[HarnessHook]] = {
    "agy": AgyHook,
    "claude": ClaudeHook,
    "codex": CodexHook,
    "opencode": OpencodeHook,
}


def harness_for(name: str) -> HarnessHook:
    harness_name = name.strip().lower()
    harness_class = HARNESSES.get(harness_name)
    if harness_class is None:
        known_harnesses = ", ".join(sorted(HARNESSES))
        raise ValueError(f"Unknown harness {name!r}. Known harnesses: {known_harnesses}")
    return harness_class()
