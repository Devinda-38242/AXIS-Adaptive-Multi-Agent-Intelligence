from datetime import UTC, datetime

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.agentic.dataset_intelligence_graph import build_dataset_intelligence_graph
from app.core.logging import get_logger
from app.db.models import DatasetAnalysisRun, User, WorkflowExecution
from app.db.session import SessionLocal, get_db
from app.schemas.dataset_analysis import (
    DatasetAnalysisCreate,
    DatasetAnalysisListResponse,
    DatasetAnalysisResponse,
    DatasetAnalysisSummaryResponse,
)
from app.schemas.workflow import WorkflowStatus
from app.security.auth import get_current_user, require_csrf
from app.services.datasets import DatasetNotFoundError, DatasetService
from app.services.workflow import WorkflowRecoveryService, WorkflowService
from app.services.workflow.exceptions import (
    WorkflowAlreadyRunningError,
    WorkflowNotResumableError,
)

router = APIRouter()
logger = get_logger(__name__)
dataset_service = DatasetService()
workflow_service = WorkflowService()


def _response(run: DatasetAnalysisRun) -> DatasetAnalysisResponse:
    return DatasetAnalysisResponse(
        id=run.id,
        dataset_id=run.dataset_id,
        workflow_id=run.workflow_id,
        status=run.status,
        execution_mode=run.execution_mode,
        result=run.result,
        error_message=(
            "Dataset analysis did not complete. You can retry or resume it if eligible."
            if run.status in {"FAILED", "INTERRUPTED"}
            else None
        ),
        created_at=run.created_at,
        started_at=run.started_at,
        completed_at=run.completed_at,
    )


def _owned_run(db: Session, *, analysis_id: str, user_id: str) -> DatasetAnalysisRun:
    run = db.scalar(
        select(DatasetAnalysisRun).where(
            DatasetAnalysisRun.id == analysis_id,
            DatasetAnalysisRun.user_id == user_id,
        )
    )
    if run is None:
        raise HTTPException(status_code=404, detail="Dataset analysis not found.")
    return run


def _reconcile_run_status(db: Session, run: DatasetAnalysisRun) -> DatasetAnalysisRun:
    if run.status not in {"PENDING", "RUNNING"} or not run.workflow_id:
        return run
    workflow = db.get(WorkflowExecution, run.workflow_id)
    if workflow is None:
        return run

    updated = False
    if workflow.status == WorkflowStatus.INTERRUPTED.value:
        run.status = "INTERRUPTED"
        run.error_code = run.error_code or "WorkflowInterrupted"
        updated = True
    elif workflow.status == WorkflowStatus.FAILED.value:
        run.status = "FAILED"
        run.error_code = run.error_code or "WorkflowFailed"
        run.completed_at = run.completed_at or datetime.now(UTC)
        updated = True
    elif workflow.status == WorkflowStatus.COMPLETED.value and run.result is None:
        run.status = "FAILED"
        run.error_code = "AnalysisResultNotPersisted"
        run.completed_at = run.completed_at or workflow.completed_at or datetime.now(UTC)
        updated = True

    if updated:
        db.commit()
        db.refresh(run)
    return run


def _recovery_service() -> WorkflowRecoveryService:
    return WorkflowRecoveryService(
        workflow_service=workflow_service,
        dataset_service=dataset_service,
        graph_builder=build_dataset_intelligence_graph,
    )


async def _execute_background(analysis_id: str, user_id: str) -> None:
    with SessionLocal() as db:
        run = db.scalar(
            select(DatasetAnalysisRun).where(
                DatasetAnalysisRun.id == analysis_id,
                DatasetAnalysisRun.user_id == user_id,
            )
        )
        if run is None:
            return
        await _run_graph(
            db,
            run=run,
            user_id=user_id,
            recovery=_recovery_service(),
        )


async def _run_graph(
    db: Session,
    *,
    run: DatasetAnalysisRun,
    user_id: str,
    recovery: WorkflowRecoveryService,
    resume: bool = False,
) -> DatasetAnalysisRun | None:
    analysis_id = run.id
    previous_status = run.status
    previous_started_at = run.started_at
    run.status = "RUNNING"
    run.started_at = run.started_at or datetime.now(UTC)
    db.commit()
    try:
        if resume:
            workflow, result = await recovery.resume_workflow(
                db, workflow_id=run.workflow_id, user_id=user_id
            )
            if workflow.status != WorkflowStatus.COMPLETED.value:
                raise RuntimeError("Dataset analysis recovery did not complete.")
        else:
            workflow = db.get(WorkflowExecution, run.workflow_id)
            if workflow is None:
                raise RuntimeError("Dataset analysis workflow is unavailable.")
            result = await recovery.execute_workflow(
                db,
                workflow=workflow,
                initial_state={
                    "user_request": "Run deterministic dataset intelligence.",
                    "user_id": user_id,
                    "dataset_id": run.dataset_id,
                    "analysis_run_id": run.id,
                    "execution_mode": run.execution_mode,
                    "tool_results": [],
                    "execution_trace": [],
                    "errors": [],
                },
            )
        run.result = result.get("analysis_result")
        if not isinstance(run.result, dict):
            raise TypeError("Dataset analysis returned an invalid result.")
        run.status = "COMPLETED"
        run.completed_at = datetime.now(UTC)
        run.error_code = None
    except (WorkflowAlreadyRunningError, WorkflowNotResumableError):
        db.rollback()
        run = db.get(DatasetAnalysisRun, analysis_id)
        if run is None:
            return None
        run.status = previous_status
        run.started_at = previous_started_at
        db.commit()
        raise
    except Exception as exc:  # noqa: BLE001 - persist safe run status for recovery.
        db.rollback()
        run = db.get(DatasetAnalysisRun, analysis_id)
        if run is None:
            logger.info(
                "Dataset analysis disappeared during execution | analysis_id=%s",
                analysis_id,
            )
            return None
        workflow = (
            db.get(WorkflowExecution, run.workflow_id)
            if run and run.workflow_id
            else None
        )
        run.status = (
            "INTERRUPTED"
            if workflow and workflow.status == WorkflowStatus.INTERRUPTED.value
            else "FAILED"
        )
        run.error_code = type(exc).__name__[:120]
        logger.error(
            "Dataset intelligence workflow stopped | analysis_id=%s status=%s error_type=%s",
            run.id,
            run.status,
            type(exc).__name__,
        )
    db.commit()
    db.refresh(run)
    return run


@router.post(
    "/datasets/{dataset_id}/analyses",
    response_model=DatasetAnalysisResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_csrf)],
)
async def create_dataset_analysis(
    dataset_id: str,
    request: DatasetAnalysisCreate,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),  # noqa: B008
    user: User = Depends(get_current_user),  # noqa: B008
) -> DatasetAnalysisResponse:
    try:
        dataset = dataset_service.get_owned(db, dataset_id=dataset_id, user_id=user.id)
        run = DatasetAnalysisRun(
            dataset_id=dataset.id,
            user_id=user.id,
            status="PENDING",
            execution_mode=request.execution_mode,
        )
        db.add(run)
        db.commit()
        db.refresh(run)
        workflow = workflow_service.create_workflow(
            db,
            user_id=user.id,
            original_input={
                "dataset_id": dataset.id,
                "user_id": user.id,
                "analysis_run_id": run.id,
                "execution_mode": request.execution_mode,
            },
        )
        run.workflow_id = workflow.workflow_id
        db.commit()
        db.refresh(run)
        background_tasks.add_task(_execute_background, run.id, user.id)
        return _response(run)
    except DatasetNotFoundError as exc:
        db.rollback()
        raise HTTPException(status_code=404, detail="Dataset not found.") from exc
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error(
            "Dataset analysis persistence failed (error_type=%s).", type(exc).__name__
        )
        raise HTTPException(
            status_code=503, detail="Dataset analysis storage is unavailable."
        ) from exc


@router.get(
    "/datasets/{dataset_id}/analyses",
    response_model=DatasetAnalysisListResponse,
)
def list_dataset_analyses(
    dataset_id: str,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),  # noqa: B008
    user: User = Depends(get_current_user),  # noqa: B008
) -> DatasetAnalysisListResponse:
    try:
        dataset_service.get_owned(db, dataset_id=dataset_id, user_id=user.id)
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Dataset not found.") from exc
    statement = select(DatasetAnalysisRun).where(
        DatasetAnalysisRun.dataset_id == dataset_id,
        DatasetAnalysisRun.user_id == user.id,
    )
    total = db.scalar(select(func.count()).select_from(statement.subquery())) or 0
    runs = db.scalars(
        statement.order_by(DatasetAnalysisRun.created_at.desc())
        .offset(offset)
        .limit(limit)
    ).all()
    return DatasetAnalysisListResponse(
        items=[_response(_reconcile_run_status(db, run)) for run in runs],
        total=int(total),
        offset=offset,
        limit=limit,
    )


@router.get(
    "/dataset-analyses/summary",
    response_model=DatasetAnalysisSummaryResponse,
)
def dataset_analysis_summary(
    db: Session = Depends(get_db),  # noqa: B008
    user: User = Depends(get_current_user),  # noqa: B008
) -> DatasetAnalysisSummaryResponse:
    try:
        completed_total = db.scalar(
            select(func.count()).where(
                DatasetAnalysisRun.user_id == user.id,
                DatasetAnalysisRun.status == "COMPLETED",
            )
        )
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error(
            "Dataset analysis summary failed (error_type=%s).", type(exc).__name__
        )
        raise HTTPException(
            status_code=503, detail="Dataset analysis summary is unavailable."
        ) from exc
    return DatasetAnalysisSummaryResponse(completed_total=int(completed_total or 0))


@router.get(
    "/dataset-analyses/{analysis_id}",
    response_model=DatasetAnalysisResponse,
)
def get_dataset_analysis(
    analysis_id: str,
    db: Session = Depends(get_db),  # noqa: B008
    user: User = Depends(get_current_user),  # noqa: B008
) -> DatasetAnalysisResponse:
    run = _owned_run(db, analysis_id=analysis_id, user_id=user.id)
    return _response(_reconcile_run_status(db, run))


@router.post(
    "/dataset-analyses/{analysis_id}/resume",
    response_model=DatasetAnalysisResponse,
    dependencies=[Depends(require_csrf)],
)
async def resume_dataset_analysis(
    analysis_id: str,
    db: Session = Depends(get_db),  # noqa: B008
    user: User = Depends(get_current_user),  # noqa: B008
) -> DatasetAnalysisResponse:
    run = _owned_run(db, analysis_id=analysis_id, user_id=user.id)
    if run.status not in {"INTERRUPTED", "PENDING"} or not run.workflow_id:
        raise HTTPException(status_code=409, detail="Dataset analysis cannot be resumed.")
    try:
        resumed = await _run_graph(
            db,
            run=run,
            user_id=user.id,
            recovery=_recovery_service(),
            resume=True,
        )
    except (WorkflowAlreadyRunningError, WorkflowNotResumableError) as exc:
        raise HTTPException(status_code=409, detail="Dataset analysis cannot be resumed.") from exc
    if resumed is None:
        raise HTTPException(status_code=404, detail="Dataset analysis not found.")
    return _response(resumed)
