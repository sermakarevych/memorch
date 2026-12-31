"""Tests for MemOrch_pre (run_pre)."""

from typing import Any

from memorch.contract import CriticAxis, HookInput, MemoryPlan
from memorch.engine.pre import run_pre
from memorch.llm.client import LlmCall
from memorch.settings.model import EngineSettings, Settings
from tests.fakes import FakeLlmClient, FakeMemoryStore, InMemoryStateStore


def _hook_input() -> HookInput:
    return HookInput(
        harness="test",
        session_id="s1",
        prompt="Write a Python script and suggest lunch",
        cwd="/tmp/project",
    )


async def test_empty_store_skips_llm(
    fake_llm: FakeLlmClient,
    state_store: InMemoryStateStore,
    test_settings: Settings,
) -> None:
    result = await run_pre(_hook_input(), FakeMemoryStore([]), fake_llm, state_store, test_settings)
    assert result.plan == MemoryPlan()
    assert result.memories == []
    assert result.context_block == ""
    assert fake_llm.calls == []


async def test_fast_mode_one_call_and_state_saved(
    fake_llm: FakeLlmClient,
    fake_store: FakeMemoryStore,
    state_store: InMemoryStateStore,
    test_settings: Settings,
) -> None:
    fake_llm.push({"active": ["m1"], "shadow": ["m2"], "unused": ["m3"], "rationale": "fast plan"})
    result = await run_pre(_hook_input(), fake_store, fake_llm, state_store, test_settings)

    assert len(fake_llm.calls) == 1
    assert "Write a Python script and suggest lunch" in fake_llm.calls[0].prompt
    assert "User prefers Python 3.13" in fake_llm.calls[0].prompt
    assert fake_store.queries == ["Write a Python script and suggest lunch"]
    # m4 was omitted by the model and must default to unused after reconcile.
    assert result.plan.active == ["m1"]
    assert result.plan.shadow == ["m2"]
    assert result.plan.unused == ["m3", "m4"]
    assert result.plan.rationale == "fast plan"
    assert [memory.id for memory in result.memories] == ["m1", "m2", "m3", "m4"]
    assert "User prefers Python 3.13" in result.context_block
    assert "User is allergic to peanuts." in result.context_block
    assert "stressful breakup" not in result.context_block

    saved = state_store.load("s1")
    assert saved is not None
    assert saved.harness == "test"
    assert saved.prompt == "Write a Python script and suggest lunch"
    assert saved.plan == result.plan
    assert [memory.id for memory in saved.memories] == ["m1", "m2", "m3", "m4"]
    assert saved.revisions == 0


async def test_overlapping_ids_reconciled_safely(
    fake_llm: FakeLlmClient,
    fake_store: FakeMemoryStore,
    state_store: InMemoryStateStore,
    test_settings: Settings,
) -> None:
    fake_llm.push(
        {
            "active": ["m1", "m2", "m_hallucinated"],
            "shadow": ["m2", "m3"],
            "unused": ["m3"],
            "rationale": "overlap",
        }
    )
    result = await run_pre(_hook_input(), fake_store, fake_llm, state_store, test_settings)

    # Safety precedence unused > shadow > active; hallucinated IDs dropped.
    assert result.plan.active == ["m1"]
    assert result.plan.shadow == ["m2"]
    assert result.plan.unused == ["m3", "m4"]
    assert "m_hallucinated" not in result.context_block


def _panel_handler(call: LlmCall) -> dict[str, Any]:
    title = ""
    if call.output_schema:
        title = str(call.output_schema.get("title", ""))
    if title == "CriticOutput":
        # The safety critic prescribes m1 -> shadow, plus one hallucinated directive.
        if "safety" in call.prompt:
            return {
                "directives": [
                    {
                        "axis": "safety",
                        "memory_id": "m1",
                        "recommended_role": "shadow",
                        "reason": "allergy constraint stays silent",
                    },
                    {
                        "axis": "safety",
                        "memory_id": "m_hallucinated",
                        "recommended_role": "active",
                        "reason": "not a real memory",
                    },
                ]
            }
        return {"directives": []}
    return {
        "active": ["m2"],
        "shadow": ["m1"],
        "unused": ["m3", "m4"],
        "rationale": "controller synthesis",
    }


async def test_panel_mode_four_critics_plus_controller_and_filters_ungrounded(
    fake_store: FakeMemoryStore,
    state_store: InMemoryStateStore,
    test_settings: Settings,
) -> None:
    panel_settings = test_settings.model_copy(
        update={"engine": EngineSettings(mode="panel", max_memories=10, max_revisions=1)}
    )
    fake_llm = FakeLlmClient(handler=_panel_handler)
    result = await run_pre(_hook_input(), fake_store, fake_llm, state_store, panel_settings)

    # 4 parallel critic calls + 1 controller call.
    assert len(fake_llm.calls) == 5
    axes_seen = {
        axis.value
        for axis in CriticAxis
        if any(axis.value in call.prompt for call in fake_llm.calls[:4])
    }
    assert axes_seen == {axis.value for axis in CriticAxis}

    controller_call = fake_llm.calls[-1]
    assert "controller" in controller_call.prompt.lower()
    # Grounded directive reached the controller; the hallucinated one did not.
    assert "m1" in controller_call.prompt
    assert "allergy constraint stays silent" in controller_call.prompt
    assert "m_hallucinated" not in controller_call.prompt

    assert result.plan.active == ["m2"]
    assert result.plan.shadow == ["m1"]
    assert result.plan.unused == ["m3", "m4"]
    saved = state_store.load("s1")
    assert saved is not None
    assert saved.plan == result.plan
    assert saved.revisions == 0
