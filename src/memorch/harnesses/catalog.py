"""Registry of all known harness hook adapters."""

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
    """Return a fresh adapter instance for ``name``.

    Raises:
        ValueError: If ``name`` is not a known harness.
    """
    cls = HARNESSES.get(name.strip().lower())
    if cls is None:
        known = ", ".join(sorted(HARNESSES))
        raise ValueError(f"Unknown harness {name!r}. Known harnesses: {known}")
    return cls()


__all__ = ["HARNESSES", "harness_for"]
