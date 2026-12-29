from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class MemoryType(str, Enum):
    """Allowed memory categories aligned with MemoryService.VALID_MEMORY_TYPES."""

    GENERAL = "general"
    PREFERENCE = "preference"
    CONTEXT = "context"
    FACT = "fact"
    INSTRUCTION = "instruction"


class MemoryCandidate(BaseModel):
    """Structured memory candidate returned by the extraction engine."""

    content: str = Field(
        ...,
        min_length=1,
        description="Concise, standalone statement of durable information to store.",
    )
    memory_type: MemoryType = Field(
        ...,
        description="Category of memory matching AXIS persistent memory types.",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence that the statement is explicitly supported (0.0-1.0).",
    )
    importance: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Long-term usefulness of this memory for future sessions (0.0-1.0).",
    )
    reason: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Brief explanation of why this information is durable and useful.",
    )
    action_hint: Literal["new", "update", "none"] = Field(
        default="new",
        description=(
            "Suggested action: 'new' for new information, 'update' only when the "
            "user explicitly updates/supersedes an existing memory, 'none' otherwise."
        ),
    )
    updates_existing_content: str | None = Field(
        default=None,
        max_length=500,
        description=(
            "Exact or close text of the existing memory being explicitly updated, "
            "when action_hint is 'update'."
        ),
    )

    @field_validator("content", "reason")
    @classmethod
    def strip_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Field cannot be empty or whitespace only.")
        return value

    @field_validator("updates_existing_content")
    @classmethod
    def strip_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None


class MemoryExtractionPayload(BaseModel):
    """Top-level JSON schema returned by Gemini for memory extraction."""

    candidates: list[MemoryCandidate] = Field(
        default_factory=list,
        description="Zero or more durable memory candidates extracted from the exchange.",
    )


class MemoryAction(str, Enum):
    """Outcome action recorded for each evaluated memory candidate."""

    SAVED = "saved"
    UPDATED = "updated"
    SKIPPED_DUPLICATE = "skipped_duplicate"
    SKIPPED_CONFLICT = "skipped_conflict"
    SKIPPED_INVALID = "skipped_invalid"
    SKIPPED_LOW_SCORE = "skipped_low_score"
    SKIPPED_SENSITIVE = "skipped_sensitive"
    FAILED_STORAGE = "failed_storage"


class MemoryStorageOutcome(BaseModel):
    """Per-candidate processing outcome for observability and testing."""

    action: MemoryAction
    content: str
    memory_id: str | None = None
    reason: str


class MemoryExtractionResult(BaseModel):
    """Summary returned by MemoryExtractionService.extract_and_store."""

    status: Literal["success", "disabled", "failed", "skipped"]
    saved_count: int = 0
    updated_count: int = 0
    skipped_count: int = 0
    outcomes: list[MemoryStorageOutcome] = Field(default_factory=list)
    error: str | None = None
