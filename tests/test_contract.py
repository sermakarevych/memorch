"""Tests for domain contracts and MemoryPlan reconciliation."""

from memorch.contract import MemoryPlan


def test_memory_plan_reconcile_enforces_disjoint_safety_precedence() -> None:
    plan = MemoryPlan(
        active=["m1", "m2", "m_hallucinated"],
        shadow=["m2", "m3"],
        unused=["m3"],
        rationale="m2 conflicted active/shadow; m3 conflicted shadow/unused; m4 omitted",
    )
    reconciled = plan.reconcile(["m1", "m2", "m3", "m4"])
    assert reconciled.active == ["m1"]
    assert reconciled.shadow == ["m2"]
    assert reconciled.unused == ["m3", "m4"]
    assert reconciled.rationale == plan.rationale


def test_memory_plan_reconcile_preserves_order_and_drops_duplicates() -> None:
    plan = MemoryPlan(active=["m2", "m2", "m1"], shadow=[], unused=[])
    reconciled = plan.reconcile(["m1", "m2"])
    assert reconciled.active == ["m1", "m2"]
    assert reconciled.shadow == []
    assert reconciled.unused == []
