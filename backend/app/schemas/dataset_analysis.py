from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

ExecutionMode = Literal["deterministic", "ai_enhanced"]
AnalysisStatus = Literal["PENDING", "RUNNING", "COMPLETED", "FAILED", "INTERRUPTED"]


class DatasetAnalysisCreate(BaseModel):
    execution_mode: ExecutionMode = "deterministic"


class DatasetAnalysisResponse(BaseModel):
    id: str
    dataset_id: str
    workflow_id: str | None
    status: AnalysisStatus
    execution_mode: ExecutionMode
    result: dict[str, Any] | None
    error_message: str | None
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None


class DatasetAnalysisListResponse(BaseModel):
    items: list[DatasetAnalysisResponse]
    total: int = Field(ge=0)
    offset: int = Field(ge=0)
    limit: int = Field(ge=1, le=100)


class DatasetAnalysisSummaryResponse(BaseModel):
    completed_total: int = Field(ge=0)
