from memorch.contract import Memory, MemoryPlan


def format_memory_context(plan: MemoryPlan, memories: list[Memory]) -> str:
    by_id = {memory.id: memory for memory in memories}
    active = _planned_memories(planned_ids=plan.active, by_id=by_id)
    shadow = _planned_memories(planned_ids=plan.shadow, by_id=by_id)
    if _has_no_active_or_shadow_memories(active=active, shadow=shadow):
        return ""
    lines = [
        "<memorch-context>",
        *_active_section_lines(active),
        *_shadow_section_lines(shadow),
        "</memorch-context>",
    ]
    return "\n".join(lines)


def _planned_memories(*, planned_ids: list[str], by_id: dict[str, Memory]) -> list[Memory]:
    return [by_id[memory_id] for memory_id in planned_ids if memory_id in by_id]


def _has_no_active_or_shadow_memories(*, active: list[Memory], shadow: list[Memory]) -> bool:
    return not active and not shadow


def _active_section_lines(active: list[Memory]) -> list[str]:
    if not active:
        return []
    return [
        "",
        "## Active memories",
        "Actively use these to tailor your response:",
        *_memory_lines(active),
    ]


def _shadow_section_lines(shadow: list[Memory]) -> list[str]:
    if not shadow:
        return []
    return [
        "",
        "## Shadow memories",
        "Treat as silent background constraints; respect them without "
        "quoting, announcing, or forcing them into the reply:",
        *_memory_lines(shadow),
    ]


def _memory_lines(memories: list[Memory]) -> list[str]:
    return [f"- [{memory.id}] {memory.content}" for memory in memories]
