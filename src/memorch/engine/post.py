import json

from memorch.contract import (
    AuditDecision,
    AuditViolation,
    Memory,
    MemoryPlan,
    MemoryRole,
    PostHookInput,
    SessionPlanState,
)
from memorch.llm.client import LlmCall, LlmClient
from memorch.prompts.render import render_prompt
from memorch.settings.model import Settings
from memorch.store.base import StateStore


async def run_post(
    *,
    post_input: PostHookInput,
    llm: LlmClient,
    state_store: StateStore,
    settings: Settings,
) -> AuditDecision:
    state = state_store.load(post_input.session_id)
    if _should_skip_audit(post_input=post_input, state=state, settings=settings):
        return AuditDecision(passed=True)
    assert state is not None
    decision = await _request_audit(post_input=post_input, llm=llm, settings=settings, state=state)
    if decision.passed:
        return decision
    updated_plan = _resolve_updated_plan(state=state, decision=decision)
    _persist_incremented_state(state_store=state_store, state=state, updated_plan=updated_plan)
    feedback = _ensure_feedback(decision=decision, updated_plan=updated_plan)
    return decision.model_copy(update={"updated_plan": updated_plan, "feedback": feedback})


def _should_skip_audit(
    *, post_input: PostHookInput, state: SessionPlanState | None, settings: Settings
) -> bool:
    if post_input.continuation_active or state is None:
        return True
    return not state.memories or state.revisions >= settings.engine.max_revisions


async def _request_audit(
    *,
    post_input: PostHookInput,
    llm: LlmClient,
    settings: Settings,
    state: SessionPlanState,
) -> AuditDecision:
    reply = await llm.complete(_audit_call(post_input=post_input, settings=settings, state=state))
    return reply.parsed(AuditDecision)


def _resolve_updated_plan(*, state: SessionPlanState, decision: AuditDecision) -> MemoryPlan:
    if decision.updated_plan is not None:
        return decision.updated_plan.reconcile([memory.id for memory in state.memories])
    return _apply_suggested_roles(
        plan=state.plan,
        violations=decision.violations,
        known_ids=[memory.id for memory in state.memories],
    )


def _persist_incremented_state(
    *, state_store: StateStore, state: SessionPlanState, updated_plan: MemoryPlan
) -> None:
    state_store.save(
        state.model_copy(update={"plan": updated_plan, "revisions": state.revisions + 1})
    )


def _ensure_feedback(*, decision: AuditDecision, updated_plan: MemoryPlan) -> str:
    if decision.feedback.strip():
        return decision.feedback
    return _build_feedback(violations=decision.violations, updated_plan=updated_plan)


def _audit_call(
    *, post_input: PostHookInput, settings: Settings, state: SessionPlanState
) -> LlmCall:
    return LlmCall.for_output(
        AuditDecision,
        prompt=render_prompt(
            "post_audit",
            prompt=post_input.prompt or state.prompt,
            memories_json=_memories_json(state.memories),
            plan_json=_plan_json(state.plan),
            assistant_message=post_input.assistant_message,
        ),
        model=settings.llm.model,
        timeout_sec=settings.llm.timeout_sec,
        cwd=post_input.cwd,
    )


def _memories_json(memories: list[Memory]) -> str:
    return json.dumps(
        [memory.model_dump(mode="json") for memory in memories],
        indent=2,
        ensure_ascii=False,
    )


def _plan_json(plan: MemoryPlan) -> str:
    return json.dumps(plan.model_dump(mode="json"), indent=2, ensure_ascii=False)


def _apply_suggested_roles(
    *, plan: MemoryPlan, violations: list[AuditViolation], known_ids: list[str]
) -> MemoryPlan:
    known_set = set(known_ids)
    buckets: dict[MemoryRole, list[str]] = {
        MemoryRole.ACTIVE: list(plan.active),
        MemoryRole.SHADOW: list(plan.shadow),
        MemoryRole.UNUSED: list(plan.unused),
    }
    for violation in violations:
        suggested_role = _applicable_suggested_role(violation=violation, known_set=known_set)
        if suggested_role is None:
            continue
        for bucket in buckets.values():
            if violation.memory_id in bucket:
                bucket.remove(violation.memory_id)
        buckets[suggested_role].append(violation.memory_id)
    candidate = MemoryPlan(
        active=buckets[MemoryRole.ACTIVE],
        shadow=buckets[MemoryRole.SHADOW],
        unused=buckets[MemoryRole.UNUSED],
        rationale=plan.rationale,
    )
    return candidate.reconcile(known_ids)


def _applicable_suggested_role(
    *, violation: AuditViolation, known_set: set[str]
) -> MemoryRole | None:
    if not violation.memory_id or violation.memory_id not in known_set:
        return None
    return violation.suggested_role


def _build_feedback(*, violations: list[AuditViolation], updated_plan: MemoryPlan) -> str:
    summary = _violation_summary(violations)
    plan_note = _updated_plan_note(updated_plan)
    return (
        f"Revise the reply: {summary}.{plan_note} Use active memories to tailor "
        "the reply, respect shadow memories silently without quoting or "
        "announcing them, and omit unused memories."
    )


def _violation_summary(violations: list[AuditViolation]) -> str:
    details = [violation.description.strip() for violation in violations]
    details = [detail for detail in details if detail]
    return "; ".join(details) if details else "the reply does not respect the memory plan"


def _updated_plan_note(updated_plan: MemoryPlan) -> str:
    moves = []
    if updated_plan.active:
        moves.append(f"active={updated_plan.active}")
    if updated_plan.shadow:
        moves.append(f"shadow={updated_plan.shadow}")
    if updated_plan.unused:
        moves.append(f"unused={updated_plan.unused}")
    return f" Updated plan: {', '.join(moves)}." if moves else ""
