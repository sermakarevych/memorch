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
from memorch.llm.client import LlmCall, LlmClient, LlmReply
from memorch.prompts.render import load_axis_guidance, render_prompt
from memorch.settings.model import Settings
from memorch.store.base import MemoryStore, StateStore


class PreResult(BaseModel):
    plan: MemoryPlan
    memories: list[Memory] = Field(default_factory=list)
    context_block: str = ""


async def run_pre(
    *,
    hook_input: HookInput,
    store: MemoryStore,
    llm: LlmClient,
    state_store: StateStore,
    settings: Settings,
) -> PreResult:
    memories = _retrieve_memories(hook_input=hook_input, store=store, settings=settings)
    if _has_no_memories(memories):
        return PreResult(plan=MemoryPlan(), memories=[], context_block="")
    plan = await _plan_memories(
        hook_input=hook_input,
        llm=llm,
        settings=settings,
        memories=memories,
    )
    reconciled_plan = _reconcile_plan(plan=plan, memories=memories)
    _save_session_state(
        hook_input=hook_input,
        state_store=state_store,
        memories=memories,
        plan=reconciled_plan,
    )
    context_block = format_memory_context(reconciled_plan, memories)
    return PreResult(plan=reconciled_plan, memories=memories, context_block=context_block)


def _retrieve_memories(
    *, hook_input: HookInput, store: MemoryStore, settings: Settings
) -> list[Memory]:
    return store.retrieve(hook_input.prompt, cwd=hook_input.cwd, limit=settings.engine.max_memories)


def _has_no_memories(memories: list[Memory]) -> bool:
    return not memories


async def _plan_memories(
    *, hook_input: HookInput, llm: LlmClient, settings: Settings, memories: list[Memory]
) -> MemoryPlan:
    if settings.engine.mode == "panel":
        return await _plan_memories_with_panel(
            hook_input=hook_input, llm=llm, settings=settings, memories=memories
        )
    return await _plan_memories_fast(
        hook_input=hook_input, llm=llm, settings=settings, memories=memories
    )


def _reconcile_plan(*, plan: MemoryPlan, memories: list[Memory]) -> MemoryPlan:
    return plan.reconcile([memory.id for memory in memories])


def _save_session_state(
    *,
    hook_input: HookInput,
    state_store: StateStore,
    memories: list[Memory],
    plan: MemoryPlan,
) -> None:
    state_store.save(
        SessionPlanState(
            session_id=hook_input.session_id,
            harness=hook_input.harness,
            prompt=hook_input.prompt,
            memories=memories,
            plan=plan,
            revisions=0,
        )
    )


async def _plan_memories_with_panel(
    *, hook_input: HookInput, llm: LlmClient, settings: Settings, memories: list[Memory]
) -> MemoryPlan:
    memories_json = _memories_json(memories)
    replies = await asyncio.gather(
        *[
            llm.complete(call)
            for call in _critic_calls(
                hook_input=hook_input, settings=settings, memories_json=memories_json
            )
        ]
    )
    directives = _grounded_directives(replies=replies, memories=memories)
    controller_reply = await llm.complete(
        _controller_call(
            hook_input=hook_input,
            settings=settings,
            memories_json=memories_json,
            directives=directives,
        )
    )
    return controller_reply.parsed(MemoryPlan)


async def _plan_memories_fast(
    *, hook_input: HookInput, llm: LlmClient, settings: Settings, memories: list[Memory]
) -> MemoryPlan:
    reply = await llm.complete(
        _judge_call(
            shape=MemoryPlan,
            prompt=render_prompt(
                "pre_plan", prompt=hook_input.prompt, memories_json=_memories_json(memories)
            ),
            hook_input=hook_input,
            settings=settings,
        )
    )
    return reply.parsed(MemoryPlan)


def _memories_json(memories: list[Memory]) -> str:
    return json.dumps(
        [memory.model_dump(mode="json") for memory in memories],
        indent=2,
        ensure_ascii=False,
    )


def _critic_calls(
    *, hook_input: HookInput, settings: Settings, memories_json: str
) -> list[LlmCall]:
    return [
        _judge_call(
            shape=CriticOutput,
            prompt=render_prompt(
                "critic_pre",
                axis=axis.value,
                axis_guidance=load_axis_guidance(axis),
                prompt=hook_input.prompt,
                memories_json=memories_json,
            ),
            hook_input=hook_input,
            settings=settings,
        )
        for axis in CriticAxis
    ]


def _judge_call(
    *, shape: type[BaseModel], prompt: str, hook_input: HookInput, settings: Settings
) -> LlmCall:
    return LlmCall.for_output(
        shape,
        prompt=prompt,
        model=settings.llm.model,
        timeout_sec=settings.llm.timeout_sec,
        cwd=hook_input.cwd,
    )


def _grounded_directives(
    *, replies: list[LlmReply], memories: list[Memory]
) -> list[CriticDirective]:
    known_ids = {memory.id for memory in memories}
    return [
        directive
        for reply in replies
        for directive in reply.parsed(CriticOutput).directives
        if directive.memory_id in known_ids
    ]


def _controller_call(
    *,
    hook_input: HookInput,
    settings: Settings,
    memories_json: str,
    directives: list[CriticDirective],
) -> LlmCall:
    return _judge_call(
        shape=MemoryPlan,
        prompt=render_prompt(
            "controller",
            prompt=hook_input.prompt,
            memories_json=memories_json,
            directives_json=_directives_json(directives),
        ),
        hook_input=hook_input,
        settings=settings,
    )


def _directives_json(directives: list[CriticDirective]) -> str:
    return json.dumps(
        [directive.model_dump(mode="json") for directive in directives],
        indent=2,
        ensure_ascii=False,
    )
