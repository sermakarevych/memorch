from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class MemoryRole(StrEnum):
    ACTIVE = "active"
    SHADOW = "shadow"
    UNUSED = "unused"


class CriticAxis(StrEnum):
    UNDER_PERSONALIZATION = "under_personalization"
    OVER_PERSONALIZATION = "over_personalization"
    SAFETY = "safety"
    CORE_QUALITY = "core_quality"


class Memory(BaseModel):
    id: str = Field(min_length=1)
    content: str = Field(min_length=1)
    source: str = ""
    tags: list[str] = Field(default_factory=list)


class CriticDirective(BaseModel):
    axis: CriticAxis
    memory_id: str = Field(min_length=1)
    recommended_role: MemoryRole
    reason: str = ""


class CriticOutput(BaseModel):
    directives: list[CriticDirective] = Field(default_factory=list)


class MemoryPlan(BaseModel):
    active: list[str] = Field(default_factory=list)
    shadow: list[str] = Field(default_factory=list)
    unused: list[str] = Field(default_factory=list)
    rationale: str = ""

    def reconcile(self, known_ids: list[str]) -> "MemoryPlan":
        known_set = set(known_ids)
        unused_set = {mid for mid in self.unused if mid in known_set}
        shadow_set = {mid for mid in self.shadow if mid in known_set and mid not in unused_set}
        active_set = {
            mid
            for mid in self.active
            if mid in known_set and mid not in unused_set and mid not in shadow_set
        }
        assigned = unused_set | shadow_set | active_set
        unused_set.update(mid for mid in known_ids if mid not in assigned)

        return MemoryPlan(
            active=[mid for mid in known_ids if mid in active_set],
            shadow=[mid for mid in known_ids if mid in shadow_set],
            unused=[mid for mid in known_ids if mid in unused_set],
            rationale=self.rationale,
        )


class HookInput(BaseModel):
    harness: str
    session_id: str
    prompt: str
    cwd: str = ""
    raw: dict[str, Any] = Field(default_factory=dict)


class PostHookInput(BaseModel):
    harness: str
    session_id: str
    assistant_message: str
    cwd: str = ""
    prompt: str = ""
    continuation_active: bool = False
    raw: dict[str, Any] = Field(default_factory=dict)


class HookOutput(BaseModel):
    stdout: str = ""
    stderr: str = ""
    exit_code: int = 0


class AuditViolation(BaseModel):
    axis: CriticAxis
    memory_id: str = ""
    description: str
    suggested_role: MemoryRole | None = None


class AuditDecision(BaseModel):
    passed: bool
    violations: list[AuditViolation] = Field(default_factory=list)
    updated_plan: MemoryPlan | None = None
    feedback: str = ""


class SessionPlanState(BaseModel):
    session_id: str
    harness: str
    prompt: str
    memories: list[Memory] = Field(default_factory=list)
    plan: MemoryPlan
    revisions: int = 0
