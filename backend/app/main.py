
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.config import settings
from app.core.logging import setup_logging, get_logger
from app.api.routes.chat import router as chat_router
from app.api.routes.health import router as health_router
from app.api.routes.workflows import router as workflows_router
from app.db.session import SessionLocal
from app.services.workflow import get_checkpoint_manager, WorkflowService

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
        except Exception as exc:
            logger.warning(
                "Starting without initialized workflow checkpointer: %s",
                exc,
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
        except Exception as exc:
            logger.warning(
                "Skipped stale workflow sweep on startup: %s",
                exc,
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

# Register API routes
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
