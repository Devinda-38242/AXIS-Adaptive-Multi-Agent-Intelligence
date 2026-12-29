"""Pydantic models for AXIS Phase 05.1 agent performance evaluation."""

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class CheckCategory(str, Enum):
    """Distinguish deterministic Python checks from qualitative text checks."""

    DETERMINISTIC = "deterministic"
    QUALITATIVE_TEXT = "qualitative_text"


class CheckResult(BaseModel):
    """Outcome of a single evaluation check."""

    name: str
    passed: bool
    category: CheckCategory = CheckCategory.DETERMINISTIC
    message: str
    expected: Any = None
    actual: Any = None


class AgentEvaluationResult(BaseModel):
    """Standardized evaluation result for a single AXIS agent."""

    agent_name: str
    overall_score: float = Field(..., ge=0.0, le=1.0)
    total_checks: int = Field(..., ge=0)
    passed_checks: int = Field(..., ge=0)
    failed_checks: int = Field(..., ge=0)
    checks: list[CheckResult] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)
