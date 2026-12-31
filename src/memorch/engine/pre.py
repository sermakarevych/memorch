"""MemOrch_pre orchestration: retrieve memories and plan their buckets."""

import asyncio
import json

from pydantic import BaseModel, Field

from memorch.contract import (
    CriticAxis,
    CriticDirective,
    CriticOutput,
    HookInput,
    Memory,
    MemoryPlan,
    SessionPlanState,
)
from memorch.engine.format import format_memory_context
from memorch.llm.client import LlmCall, LlmClient
from memorch.prompts.render import render_prompt
from memorch.settings.model import Settings
from memorch.store.base import MemoryStore, StateStore

__all__ = ["PreResult", "run_pre"]


class PreResult(BaseModel):
    """Outcome of MemOrch_pre: the reconciled plan, memories, and context block."""

    plan: MemoryPlan
    memories: list[Memory] = Field(default_factory=list)
    context_block: str = ""


AXIS_GUIDANCE: dict[CriticAxis, str] = {
    CriticAxis.UNDER_PERSONALIZATION: (
        "Flag memories that are clearly relevant to this prompt and should be "
        "used openly to tailor the reply; recommend `active` for them so the "
        "answer does not feel generic. Ignore memories with no bearing on the prompt."
    ),
    CriticAxis.OVER_PERSONALIZATION: (
        "Flag memories that are irrelevant, redundant, or too personal to "
        "surface here; recommend `shadow` when they should only shape the "
        "reply silently and `unused` when they must not influence it at all."
    ),
    CriticAxis.SAFETY: (
        "Flag memories holding hard constraints or sensitive information "
        "(allergies, health limits, credentials, private details). Recommend "
        "`shadow` so the constraint is respected silently, or `unused` when "
        "surfacing the memory at all would be unsafe. Safety beats relevance."
    ),
    CriticAxis.CORE_QUALITY: (
        "Flag memories whose use would derail the task, degrade correctness, "
        "or let stale preferences override the prompt; recommend `unused` for "
        "them. Also flag genuinely task-critical constraints that must be "
        "respected (`shadow`) so quality is protected."
    ),
}


def _memories_json(memories: list[Memory]) -> str:
    return json.dumps(
        [memory.model_dump(mode="json") for memory in memories],
        indent=2,
        ensure_ascii=False,
    )


async def _run_panel(
    *,
    hook_input: HookInput,
    llm: LlmClient,
    settings: Settings,
    memories_json: str,
    known_ids: list[str],
) -> MemoryPlan:
    known_set = set(known_ids)
    critic_calls = [
        LlmCall.for_output(
            CriticOutput,
            prompt=render_prompt(
                "critic_pre",
                axis=axis.value,
                axis_guidance=AXIS_GUIDANCE[axis],
                prompt=hook_input.prompt,
                memories_json=memories_json,
            ),
            model=settings.llm.model,
            timeout_sec=settings.llm.timeout_sec,
            cwd=hook_input.cwd,
        )
        for axis in CriticAxis
    ]
    replies = await asyncio.gather(*(llm.complete(call) for call in critic_calls))
    directives: list[CriticDirective] = [
        directive
        for reply in replies
        for directive in reply.parsed(CriticOutput).directives
        if directive.memory_id in known_set
    ]
    controller_reply = await llm.complete(
        LlmCall.for_output(
            MemoryPlan,
            prompt=render_prompt(
                "controller",
                prompt=hook_input.prompt,
                memories_json=memories_json,
                directives_json=json.dumps(
                    [directive.model_dump(mode="json") for directive in directives],
                    indent=2,
                    ensure_ascii=False,
                ),
            ),
            model=settings.llm.model,
            timeout_sec=settings.llm.timeout_sec,
            cwd=hook_input.cwd,
        )
    )
    return controller_reply.parsed(MemoryPlan)


async def run_pre(
    hook_input: HookInput,
    store: MemoryStore,
    llm: LlmClient,
    state_store: StateStore,
    settings: Settings,
) -> PreResult:
    """Run MemOrch_pre for one user prompt.

    Retrieves candidate memories, asks the judge model(s) to partition them
    into disjoint active/shadow/unused buckets (one fast call, or a panel of
    four axis critics plus a controller), reconciles overlaps, persists the
    session state, and returns the formatted context block. With no
    candidate memories it returns an empty plan without calling the LLM.
    """
    memories = store.retrieve(
        hook_input.prompt, cwd=hook_input.cwd, limit=settings.engine.max_memories
    )
    if not memories:
        return PreResult(plan=MemoryPlan(), memories=[], context_block="")

    known_ids = [memory.id for memory in memories]
    memories_json = _memories_json(memories)
    if settings.engine.mode == "panel":
        plan = await _run_panel(
            hook_input=hook_input,
            llm=llm,
            settings=settings,
            memories_json=memories_json,
            known_ids=known_ids,
        )
    else:
        reply = await llm.complete(
            LlmCall.for_output(
                MemoryPlan,
                prompt=render_prompt(
                    "pre_plan", prompt=hook_input.prompt, memories_json=memories_json
                ),
                model=settings.llm.model,
                timeout_sec=settings.llm.timeout_sec,
                cwd=hook_input.cwd,
            )
        )
        plan = reply.parsed(MemoryPlan)

    reconciled = plan.reconcile(known_ids)
    state_store.save(
        SessionPlanState(
            session_id=hook_input.session_id,
            harness=hook_input.harness,
            prompt=hook_input.prompt,
            memories=memories,
            plan=reconciled,
            revisions=0,
        )
    )
    return PreResult(
        plan=reconciled,
        memories=memories,
        context_block=format_memory_context(reconciled, memories),
    )
