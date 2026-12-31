"""Render a reconciled MemoryPlan as a clean context block for the assistant."""

from memorch.contract import Memory, MemoryPlan

__all__ = ["format_memory_context"]


def format_memory_context(plan: MemoryPlan, memories: list[Memory]) -> str:
    """Build a ``<memorch-context>`` block with only active and shadow memories.

    Active memories are presented for the assistant to actively use to
    tailor its response. Shadow memories are presented as silent background
    constraints to respect without quoting, announcing, or forcing them
    into the reply. ``unused`` memories are never included. Returns ``""``
    when both active and shadow resolve to empty lists.
    """
    by_id = {memory.id: memory for memory in memories}
    active = [by_id[memory_id] for memory_id in plan.active if memory_id in by_id]
    shadow = [by_id[memory_id] for memory_id in plan.shadow if memory_id in by_id]
    if not active and not shadow:
        return ""

    lines = ["<memorch-context>"]
    if active:
        lines.append("")
        lines.append("## Active memories")
        lines.append("Actively use these to tailor your response:")
        lines.extend(f"- [{memory.id}] {memory.content}" for memory in active)
    if shadow:
        lines.append("")
        lines.append("## Shadow memories")
        lines.append(
            "Treat as silent background constraints; respect them without "
            "quoting, announcing, or forcing them into the reply:"
        )
        lines.extend(f"- [{memory.id}] {memory.content}" for memory in shadow)
    lines.append("</memorch-context>")
    return "\n".join(lines)
