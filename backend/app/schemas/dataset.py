from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class DatasetSummary(BaseModel):
    id: str
    name: str
    file_format: Literal["csv", "xlsx"]
    size_bytes: int
    row_count: int
    column_count: int
    processing_status: str
    created_at: datetime
    latest_analysis_id: str | None = None
    latest_analysis_status: Literal[
        "PENDING", "RUNNING", "COMPLETED", "FAILED", "INTERRUPTED"
    ] | None = None


class DatasetListResponse(BaseModel):
    items: list[DatasetSummary]
    total: int
    offset: int
    limit: int


class DatasetColumn(BaseModel):
    name: str
    data_type: str


class DatasetDetailResponse(DatasetSummary):
    columns: list[DatasetColumn]


class DatasetPreviewResponse(BaseModel):
    dataset_id: str
    columns: list[DatasetColumn]
    rows: list[dict[str, Any]]
    total_rows: int
    offset: int
    limit: int


class DatasetProfileResponse(BaseModel):
    dataset_id: str
    profile: dict[str, Any]


class DatasetDeleteResponse(BaseModel):
    dataset_id: str
    deleted: bool = True


class DatasetFilters(BaseModel):
    search: str | None = Field(default=None, max_length=255)
