"""Engine- and harness-agnostic domain models for MemOrch."""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class MemoryRole(StrEnum):
    """The three disjoint MemOrch buckets."""

    ACTIVE = "active"
    SHADOW = "shadow"
    UNUSED = "unused"


class CriticAxis(StrEnum):
    """The four multi-axis memory utilization failure dimensions."""

    UNDER_PERSONALIZATION = "under_personalization"
    OVER_PERSONALIZATION = "over_personalization"
    SAFETY = "safety"
    CORE_QUALITY = "core_quality"


class Memory(BaseModel):
    """One retrieved long-term memory item."""

    id: str = Field(min_length=1)
    content: str = Field(min_length=1)
    source: str = ""
    tags: list[str] = Field(default_factory=list)


class CriticDirective(BaseModel):
    """One concrete recommendation from a specialist critic citing a memory ID."""

    axis: CriticAxis
    memory_id: str = Field(min_length=1)
    recommended_role: MemoryRole
    reason: str = ""


class CriticOutput(BaseModel):
    """Structured reply from a single axis critic in prescribe mode."""

    directives: list[CriticDirective] = Field(default_factory=list)


class MemoryPlan(BaseModel):
    """Disjoint partition of retrieved memory IDs into Active, Shadow, and Unused."""

    active: list[str] = Field(default_factory=list)
    shadow: list[str] = Field(default_factory=list)
    unused: list[str] = Field(default_factory=list)
    rationale: str = ""

    def reconcile(self, known_ids: list[str]) -> "MemoryPlan":
        """Enforce disjointness and drop hallucinated IDs.

        Safety precedence when an LLM places an ID in multiple buckets:
        ``unused`` > ``shadow`` > ``active``. Any known ID omitted by the model
        defaults to ``unused`` so nothing leaks unintentionally.
        """
        known_set = set(known_ids)
        unused_set = {mid for mid in self.unused if mid in known_set}
        shadow_set = {mid for mid in self.shadow if mid in known_set and mid not in unused_set}
        active_set = {
            mid
            for mid in self.active
            if mid in known_set and mid not in unused_set and mid not in shadow_set
        }
        assigned = unused_set | shadow_set | active_set
        missing = [mid for mid in known_ids if mid not in assigned]
        unused_set.update(missing)

        return MemoryPlan(
            active=[mid for mid in known_ids if mid in active_set],
            shadow=[mid for mid in known_ids if mid in shadow_set],
            unused=[mid for mid in known_ids if mid in unused_set],
            rationale=self.rationale,
        )


class HookInput(BaseModel):
    """Normalized pre-turn input translated from any coding harness."""

    harness: str
    session_id: str
    prompt: str
    cwd: str = ""
    raw: dict[str, Any] = Field(default_factory=dict)


class PostHookInput(BaseModel):
    """Normalized post-turn input translated from any coding harness."""

    harness: str
    session_id: str
    assistant_message: str
    cwd: str = ""
    prompt: str = ""
    continuation_active: bool = False
    raw: dict[str, Any] = Field(default_factory=dict)


class HookOutput(BaseModel):
    """Process-level output emitted back to a coding harness."""

    stdout: str = ""
    stderr: str = ""
    exit_code: int = 0


class AuditViolation(BaseModel):
    """One cross-axis violation detected during MemOrch_post audit."""

    axis: CriticAxis
    memory_id: str = ""
    description: str
    suggested_role: MemoryRole | None = None


class AuditDecision(BaseModel):
    """Outcome of MemOrch_post reactive audit and optional bucket adjustment."""

    passed: bool
    violations: list[AuditViolation] = Field(default_factory=list)
    updated_plan: MemoryPlan | None = None
    feedback: str = ""


class SessionPlanState(BaseModel):
    """Persisted per-session plan carried from MemOrch_pre to MemOrch_post."""

    session_id: str
    harness: str
    prompt: str
    memories: list[Memory] = Field(default_factory=list)
    plan: MemoryPlan
    revisions: int = 0
