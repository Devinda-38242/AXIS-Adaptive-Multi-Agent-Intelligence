from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, UploadFile, status
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.logging import get_logger
from app.db.models import Dataset, DatasetAnalysisRun, User
from app.db.session import get_db
from app.schemas.dataset import (
    DatasetColumn,
    DatasetDeleteResponse,
    DatasetDetailResponse,
    DatasetListResponse,
    DatasetPreviewResponse,
    DatasetProfileResponse,
    DatasetSummary,
)
from app.security.auth import get_current_user, require_csrf
from app.services.datasets import DatasetNotFoundError, DatasetService

router = APIRouter()
logger = get_logger(__name__)
dataset_service = DatasetService()


def _summary(
    dataset: Dataset,
    latest_analysis: DatasetAnalysisRun | None = None,
) -> DatasetSummary:
    return DatasetSummary(
        id=dataset.id,
        name=dataset.name,
        file_format=dataset.file_format,
        size_bytes=dataset.size_bytes,
        row_count=dataset.row_count,
        column_count=dataset.column_count,
        processing_status=dataset.processing_status,
        created_at=dataset.created_at,
        latest_analysis_id=latest_analysis.id if latest_analysis else None,
        latest_analysis_status=latest_analysis.status if latest_analysis else None,
    )


@router.post(
    "/datasets",
    response_model=DatasetSummary,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_csrf)],
)
async def upload_dataset(
    file: UploadFile,
    db: Session = Depends(get_db),  # noqa: B008
    user: User = Depends(get_current_user),  # noqa: B008
) -> DatasetSummary:
    """Validate and store a CSV/XLSX upload under a generated server name."""
    filename = file.filename or ""
    file_format = Path(filename.replace("\\", "/")).suffix.lower().lstrip(".")
    if file_format not in {"csv", "xlsx"}:
        raise HTTPException(status_code=415, detail="Only CSV and XLSX files are supported.")

    storage_root = dataset_service.storage_root()
    temporary_path = storage_root / f".upload-{uuid4().hex}.{file_format}"
    size_bytes = 0
    try:
        with temporary_path.open("xb") as target:
            while chunk := await file.read(1024 * 1024):
                size_bytes += len(chunk)
                if size_bytes > settings.DATASET_MAX_FILE_SIZE_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="The dataset exceeds the configured upload size limit.",
                    )
                target.write(chunk)
        if size_bytes == 0:
            raise HTTPException(status_code=400, detail="The uploaded dataset is empty.")

        dataset = dataset_service.create_from_upload(
            db,
            user_id=user.id,
            temporary_path=temporary_path,
            filename=filename,
            file_format=file_format,
            size_bytes=size_bytes,
        )
        return _summary(dataset)
    except HTTPException:
        raise
    except (ValueError, OSError) as exc:
        logger.info("Dataset upload rejected (error_type=%s).", type(exc).__name__)
        raise HTTPException(
            status_code=422,
            detail="The uploaded file could not be read as a supported dataset.",
        ) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Dataset upload persistence failed (error_type=%s).", type(exc).__name__)
        raise HTTPException(
            status_code=503, detail="Dataset storage is temporarily unavailable."
        ) from exc
    finally:
        temporary_path.unlink(missing_ok=True)
        await file.close()


@router.get("/datasets", response_model=DatasetListResponse)
def list_datasets(
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    search: str | None = Query(default=None, max_length=255),
    file_format: str | None = Query(default=None, pattern="^(csv|xlsx)$"),
    processing_status: str | None = Query(default=None, pattern="^ready$"),
    db: Session = Depends(get_db),  # noqa: B008
    user: User = Depends(get_current_user),  # noqa: B008
) -> DatasetListResponse:
    items, total = dataset_service.list_owned(
        db,
        user_id=user.id,
        offset=offset,
        limit=limit,
        search=search,
        file_format=file_format,
        processing_status=processing_status,
    )
    latest_analyses: dict[str, DatasetAnalysisRun] = {}
    if items:
        analysis_runs = db.scalars(
            select(DatasetAnalysisRun)
            .where(DatasetAnalysisRun.dataset_id.in_([item.id for item in items]))
            .order_by(DatasetAnalysisRun.created_at.desc())
        ).all()
        for run in analysis_runs:
            latest_analyses.setdefault(run.dataset_id, run)
    return DatasetListResponse(
        items=[_summary(dataset, latest_analyses.get(dataset.id)) for dataset in items],
        total=total,
        offset=offset,
        limit=limit,
    )


@router.get("/datasets/{dataset_id}", response_model=DatasetDetailResponse)
def get_dataset(
    dataset_id: str,
    db: Session = Depends(get_db),  # noqa: B008
    user: User = Depends(get_current_user),  # noqa: B008
) -> DatasetDetailResponse:
    try:
        dataset = dataset_service.get_owned(db, dataset_id=dataset_id, user_id=user.id)
        _rows, columns = dataset_service.preview(dataset, offset=0, limit=1)
        return DatasetDetailResponse(
            **_summary(dataset).model_dump(),
            columns=[DatasetColumn(**column) for column in columns],
        )
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Dataset not found.") from exc
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=503, detail="Stored dataset is unavailable.") from exc


@router.get("/datasets/{dataset_id}/preview", response_model=DatasetPreviewResponse)
def preview_dataset(
    dataset_id: str,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),  # noqa: B008
    user: User = Depends(get_current_user),  # noqa: B008
) -> DatasetPreviewResponse:
    try:
        dataset = dataset_service.get_owned(db, dataset_id=dataset_id, user_id=user.id)
        rows, columns = dataset_service.preview(dataset, offset=offset, limit=limit)
        return DatasetPreviewResponse(
            dataset_id=dataset.id,
            columns=[DatasetColumn(**column) for column in columns],
            rows=rows,
            total_rows=dataset.row_count,
            offset=offset,
            limit=limit,
        )
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Dataset not found.") from exc
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=503, detail="Stored dataset is unavailable.") from exc


@router.get("/datasets/{dataset_id}/profile", response_model=DatasetProfileResponse)
def profile_dataset(
    dataset_id: str,
    db: Session = Depends(get_db),  # noqa: B008
    user: User = Depends(get_current_user),  # noqa: B008
) -> DatasetProfileResponse:
    try:
        dataset = dataset_service.get_owned(db, dataset_id=dataset_id, user_id=user.id)
        return DatasetProfileResponse(
            dataset_id=dataset.id,
            profile=dataset_service.profile(dataset),
        )
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Dataset not found.") from exc
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=503, detail="Dataset profiling is unavailable.") from exc


@router.delete(
    "/datasets/{dataset_id}",
    response_model=DatasetDeleteResponse,
    dependencies=[Depends(require_csrf)],
)
def delete_dataset(
    dataset_id: str,
    db: Session = Depends(get_db),  # noqa: B008
    user: User = Depends(get_current_user),  # noqa: B008
) -> DatasetDeleteResponse:
    try:
        dataset_service.delete_owned(db, dataset_id=dataset_id, user_id=user.id)
        return DatasetDeleteResponse(dataset_id=dataset_id)
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Dataset not found.") from exc
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Dataset delete persistence failed (error_type=%s).", type(exc).__name__)
        raise HTTPException(
            status_code=503, detail="Dataset storage is temporarily unavailable."
        ) from exc
