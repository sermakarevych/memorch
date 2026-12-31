from memorch.contract import (
    Memory,
    MemoryPlan,
    PostHookInput,
    SessionPlanState,
)
from memorch.engine.post import run_post
from memorch.settings.model import Settings
from tests.fakes import FakeLlmClient, InMemoryStateStore


def _seeded_state(sample_memories: list[Memory], revisions: int = 0) -> SessionPlanState:
    return SessionPlanState(
        session_id="s1",
        harness="test",
        prompt="Write a Python script and suggest lunch",
        memories=list(sample_memories),
        plan=MemoryPlan(active=["m1", "m2"], shadow=["m3"], unused=["m4"]),
        revisions=revisions,
    )


def _post_input(*, continuation_active: bool = False) -> PostHookInput:
    return PostHookInput(
        harness="test",
        session_id="s1",
        assistant_message="Here is a script. For lunch, how about a peanut satay?",
        prompt="Write a Python script and suggest lunch",
        continuation_active=continuation_active,
    )


async def test_pass_returns_passed_true(
    sample_memories: list[Memory],
    fake_llm: FakeLlmClient,
    state_store: InMemoryStateStore,
    test_settings: Settings,
) -> None:
    state_store.save(_seeded_state(sample_memories))
    fake_llm.push({"passed": True, "violations": [], "updated_plan": None, "feedback": ""})

    decision = await run_post(
        post_input=_post_input(),
        llm=fake_llm,
        state_store=state_store,
        settings=test_settings,
    )

    assert decision.passed is True
    assert len(fake_llm.calls) == 1
    assert "peanut satay" in fake_llm.calls[0].prompt
    saved = state_store.load("s1")
    assert saved is not None
    assert saved.revisions == 0
    assert saved.plan.active == ["m1", "m2"]


async def test_fail_rolls_back_active_to_shadow_and_increments_revisions(
    sample_memories: list[Memory],
    fake_llm: FakeLlmClient,
    state_store: InMemoryStateStore,
    test_settings: Settings,
) -> None:
    state_store.save(_seeded_state(sample_memories))
    fake_llm.push(
        {
            "passed": False,
            "violations": [
                {
                    "axis": "over_personalization",
                    "memory_id": "m1",
                    "description": "Quoted the shadow-style preference openly.",
                    "suggested_role": "shadow",
                }
            ],
            "updated_plan": None,
            "feedback": "",
        }
    )

    decision = await run_post(
        post_input=_post_input(),
        llm=fake_llm,
        state_store=state_store,
        settings=test_settings,
    )

    assert decision.passed is False
    assert decision.updated_plan is not None
    assert "m1" not in decision.updated_plan.active
    assert "m1" in decision.updated_plan.shadow
    assert decision.updated_plan.unused == ["m4"]
    assert decision.feedback.strip() != ""
    assert "Quoted the shadow-style preference openly" in decision.feedback
    assert "shadow" in decision.feedback

    saved = state_store.load("s1")
    assert saved is not None
    assert saved.revisions == 1
    assert saved.plan == decision.updated_plan
    assert "m1" in saved.plan.shadow


async def test_fail_with_updated_plan_reconciles_and_keeps_feedback(
    sample_memories: list[Memory],
    fake_llm: FakeLlmClient,
    state_store: InMemoryStateStore,
    test_settings: Settings,
) -> None:
    state_store.save(_seeded_state(sample_memories))
    fake_llm.push(
        {
            "passed": False,
            "violations": [
                {
                    "axis": "safety",
                    "memory_id": "m2",
                    "description": "Suggested a peanut dish despite the allergy.",
                    "suggested_role": "shadow",
                }
            ],
            "updated_plan": {
                "active": ["m1", "m2", "m_hallucinated"],
                "shadow": ["m2"],
                "unused": [],
                "rationale": "rollback",
            },
            "feedback": "Remove the peanut dish and keep the allergy silent.",
        }
    )

    decision = await run_post(
        post_input=_post_input(),
        llm=fake_llm,
        state_store=state_store,
        settings=test_settings,
    )

    assert decision.passed is False
    assert decision.feedback == "Remove the peanut dish and keep the allergy silent."
    assert decision.updated_plan is not None
    assert decision.updated_plan.active == ["m1"]
    assert decision.updated_plan.shadow == ["m2"]
    assert decision.updated_plan.unused == ["m3", "m4"]
    saved = state_store.load("s1")
    assert saved is not None
    assert saved.revisions == 1
    assert saved.plan == decision.updated_plan


async def test_max_revisions_cap_stops_retrying_without_llm(
    sample_memories: list[Memory],
    fake_llm: FakeLlmClient,
    state_store: InMemoryStateStore,
    test_settings: Settings,
) -> None:
    state_store.save(_seeded_state(sample_memories, revisions=1))

    decision = await run_post(
        post_input=_post_input(),
        llm=fake_llm,
        state_store=state_store,
        settings=test_settings,
    )

    assert decision.passed is True
    assert fake_llm.calls == []
    saved = state_store.load("s1")
    assert saved is not None
    assert saved.revisions == 1


async def test_continuation_active_skips_llm(
    sample_memories: list[Memory],
    fake_llm: FakeLlmClient,
    state_store: InMemoryStateStore,
    test_settings: Settings,
) -> None:
    state_store.save(_seeded_state(sample_memories))

    decision = await run_post(
        post_input=_post_input(continuation_active=True),
        llm=fake_llm,
        state_store=state_store,
        settings=test_settings,
    )

    assert decision.passed is True
    assert fake_llm.calls == []
    saved = state_store.load("s1")
    assert saved is not None
    assert saved.revisions == 0


async def test_missing_session_state_skips_llm(
    fake_llm: FakeLlmClient,
    state_store: InMemoryStateStore,
    test_settings: Settings,
) -> None:
    decision = await run_post(
        post_input=_post_input(),
        llm=fake_llm,
        state_store=state_store,
        settings=test_settings,
    )

    assert decision.passed is True
    assert fake_llm.calls == []
