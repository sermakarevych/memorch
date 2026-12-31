"""MemOrch_post orchestration: audit a drafted reply and adjust buckets."""

import json

from memorch.contract import (
    AuditDecision,
    AuditViolation,
    MemoryPlan,
    MemoryRole,
    PostHookInput,
)
from memorch.llm.client import LlmCall, LlmClient
from memorch.prompts.render import render_prompt
from memorch.settings.model import Settings
from memorch.store.base import StateStore

__all__ = ["run_post"]


def _apply_suggested_roles(
    plan: MemoryPlan, violations: list[AuditViolation], known_ids: list[str]
) -> MemoryPlan:
    """Apply each violation's ``suggested_role`` transition, then reconcile."""
    known_set = set(known_ids)
    buckets: dict[MemoryRole, list[str]] = {
        MemoryRole.ACTIVE: list(plan.active),
        MemoryRole.SHADOW: list(plan.shadow),
        MemoryRole.UNUSED: list(plan.unused),
    }
    for violation in violations:
        if (
            not violation.memory_id
            or violation.suggested_role is None
            or violation.memory_id not in known_set
        ):
            continue
        for bucket in buckets.values():
            if violation.memory_id in bucket:
                bucket.remove(violation.memory_id)
        buckets[violation.suggested_role].append(violation.memory_id)
    candidate = MemoryPlan(
        active=buckets[MemoryRole.ACTIVE],
        shadow=buckets[MemoryRole.SHADOW],
        unused=buckets[MemoryRole.UNUSED],
        rationale=plan.rationale,
    )
    return candidate.reconcile(known_ids)


def _build_feedback(violations: list[AuditViolation], updated_plan: MemoryPlan) -> str:
    """Build a crisp, actionable revision note from violations and the new plan."""
    details = [violation.description.strip() for violation in violations]
    details = [detail for detail in details if detail]
    summary = "; ".join(details) if details else "the reply does not respect the memory plan"
    moves = []
    if updated_plan.active:
        moves.append(f"active={updated_plan.active}")
    if updated_plan.shadow:
        moves.append(f"shadow={updated_plan.shadow}")
    if updated_plan.unused:
        moves.append(f"unused={updated_plan.unused}")
    plan_note = f" Updated plan: {', '.join(moves)}." if moves else ""
    return (
        f"Revise the reply: {summary}.{plan_note} Use active memories to tailor "
        "the reply, respect shadow memories silently without quoting or "
        "announcing them, and omit unused memories."
    )


async def run_post(
    post_input: PostHookInput,
    llm: LlmClient,
    state_store: StateStore,
    settings: Settings,
) -> AuditDecision:
    """Run MemOrch_post for one drafted assistant reply.

    Skips the audit (returning ``passed=True``) during continuations, without
    saved session state or memories, or once ``max_revisions`` is reached.
    Otherwise one audit call judged against the saved plan; on failure the
    plan is rolled back/promoted (from the decision's ``updated_plan`` or
    its violations' suggested roles), persisted with revisions incremented,
    and a non-empty revision ``feedback`` is returned.
    """
    if post_input.continuation_active:
        return AuditDecision(passed=True)

    state = state_store.load(post_input.session_id)
    if state is None or not state.memories or state.revisions >= settings.engine.max_revisions:
        return AuditDecision(passed=True)

    known_ids = [memory.id for memory in state.memories]
    reply = await llm.complete(
        LlmCall.for_output(
            AuditDecision,
            prompt=render_prompt(
                "post_audit",
                prompt=post_input.prompt or state.prompt,
                memories_json=json.dumps(
                    [memory.model_dump(mode="json") for memory in state.memories],
                    indent=2,
                    ensure_ascii=False,
                ),
                plan_json=json.dumps(
                    state.plan.model_dump(mode="json"), indent=2, ensure_ascii=False
                ),
                assistant_message=post_input.assistant_message,
            ),
            model=settings.llm.model,
            timeout_sec=settings.llm.timeout_sec,
            cwd=post_input.cwd,
        )
    )
    decision = reply.parsed(AuditDecision)
    if decision.passed:
        return decision

    if decision.updated_plan is not None:
        updated_plan = decision.updated_plan.reconcile(known_ids)
    else:
        updated_plan = _apply_suggested_roles(state.plan, decision.violations, known_ids)

    state_store.save(
        state.model_copy(update={"plan": updated_plan, "revisions": state.revisions + 1})
    )
    feedback = (
        decision.feedback
        if decision.feedback.strip()
        else _build_feedback(decision.violations, updated_plan)
    )
    return decision.model_copy(update={"updated_plan": updated_plan, "feedback": feedback})
