
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.routes.agents import router as agents_router
from app.api.routes.auth import router as auth_router
from app.api.routes.chat import router as chat_router
from app.api.routes.conversations import router as conversations_router
from app.api.routes.dataset_analyses import router as dataset_analyses_router
from app.api.routes.datasets import router as datasets_router
from app.api.routes.health import router as health_router
from app.api.routes.workflows import router as workflows_router
from app.core.config import settings
from app.core.logging import get_logger, setup_logging
from app.db.session import SessionLocal
from app.services.workflow import WorkflowService, get_checkpoint_manager

# Initialise application logging
setup_logging()

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Manage durable checkpointer lifecycle and stale workflow recovery on startup."""

    checkpoint_manager = get_checkpoint_manager()
    if settings.WORKFLOW_CHECKPOINT_ENABLED:
        try:
            checkpoint_manager.initialize()
        except Exception as exc:  # noqa: BLE001 - startup must continue if checkpoint setup is unavailable.
            logger.warning(
                "Starting without initialized workflow checkpointer "
                "(error_type=%s).",
                type(exc).__name__,
            )

    if settings.WORKFLOW_RECOVERY_ENABLED:
        try:
            with SessionLocal() as db:
                recovered = WorkflowService().mark_stale_workflows_interrupted(db)
                if recovered:
                    logger.warning(
                        "Marked %d stale RUNNING/RETRYING workflow(s) as INTERRUPTED on startup.",
                        recovered,
                    )
        except Exception as exc:  # noqa: BLE001 - startup must continue if the recovery sweep is unavailable.
            logger.warning(
                "Skipped stale workflow sweep on startup (error_type=%s).",
                type(exc).__name__,
            )

    try:
        yield
    finally:
        checkpoint_manager.close()


app = FastAPI(
    title=settings.APP_NAME,
    description=(
        "An adaptive multi-agent intelligence platform "
        "for data analysis and business insights."
    ),
    version=settings.APP_VERSION,
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def sanitized_auth_validation_error(
    request: Request,
    _exc: RequestValidationError,
) -> JSONResponse:
    """Do not echo submitted credentials in FastAPI's validation detail."""
    if request.url.path.startswith("/api/v1/auth/"):
        return JSONResponse(
            status_code=422,
            content={"detail": "Some account information is invalid."},
            headers={"Cache-Control": "no-store"},
        )
    return await request_validation_exception_handler(request, _exc)

# Register API routes
app.include_router(
    auth_router,
    prefix="/api/v1/auth",
    tags=["Authentication"],
)

app.include_router(
    chat_router,
    prefix="/api/v1",
    tags=["AI Chat"],
)

app.include_router(
    workflows_router,
    prefix="/api/v1",
    tags=["Workflow Recovery"],
)

app.include_router(
    agents_router,
    prefix="/api/v1",
    tags=["Agent Centre"],
)

app.include_router(
    conversations_router,
    prefix="/api/v1",
    tags=["Conversations"],
)

app.include_router(
    datasets_router,
    prefix="/api/v1",
    tags=["Datasets"],
)

app.include_router(
    dataset_analyses_router,
    prefix="/api/v1",
    tags=["Dataset Intelligence"],
)

app.include_router(
    health_router,
    tags=["Health"],
)


@app.get("/")
async def root():
    logger.info("AXIS root endpoint accessed")

    return {
        "message": "Welcome to AXIS",
        "platform": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "status": "running",
    }
