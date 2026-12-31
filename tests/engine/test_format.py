"""Tests for format_memory_context."""

from memorch.contract import Memory, MemoryPlan
from memorch.engine.format import format_memory_context


def test_active_and_shadow_rendered_cleanly(sample_memories: list[Memory]) -> None:
    plan = MemoryPlan(active=["m1"], shadow=["m2"], unused=["m3", "m4"])
    block = format_memory_context(plan, sample_memories)

    assert block.startswith("<memorch-context>")
    assert block.endswith("</memorch-context>")
    assert "## Active memories" in block
    assert "Actively use these to tailor your response" in block
    assert "m1" in block
    assert "User prefers Python 3.13 with uv and strict mypy." in block
    assert "## Shadow memories" in block
    assert (
        "Treat as silent background constraints; respect them without quoting, "
        "announcing, or forcing them into the reply" in block
    )
    assert "m2" in block
    assert "User is allergic to peanuts." in block


def test_unused_memories_completely_absent(sample_memories: list[Memory]) -> None:
    plan = MemoryPlan(active=["m1"], shadow=["m2"], unused=["m3", "m4"])
    block = format_memory_context(plan, sample_memories)

    assert "m3" not in block
    assert "m4" not in block
    assert "stressful breakup" not in block
    assert "skipping all unit tests" not in block


def test_empty_active_and_shadow_returns_empty_string(sample_memories: list[Memory]) -> None:
    assert format_memory_context(MemoryPlan(), sample_memories) == ""
    assert format_memory_context(MemoryPlan(unused=["m1", "m2", "m3", "m4"]), sample_memories) == ""
    assert format_memory_context(MemoryPlan(active=["m1"]), []) == ""


def test_only_active_section_when_no_shadow(sample_memories: list[Memory]) -> None:
    block = format_memory_context(MemoryPlan(active=["m1"]), sample_memories)
    assert "## Active memories" in block
    assert "## Shadow memories" not in block
    assert "User prefers Python 3.13" in block
