
from fastapi import FastAPI

from app.core.config import settings
from app.core.logging import setup_logging, get_logger
from app.api.routes.chat import router as chat_router
from app.api.routes.health import router as health_router

# Initialise application logging
setup_logging()

logger = get_logger(__name__)


app = FastAPI(
    title=settings.APP_NAME,
    description=(
        "An adaptive multi-agent intelligence platform "
        "for data analysis and business insights."
    ),
    version=settings.APP_VERSION,
)


# Register API routes
app.include_router(
    chat_router,
    prefix="/api/v1",
    tags=["AI Chat"],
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


@app.get("/health")
async def health_check():
    logger.info("AXIS health check requested")

    return {
        "status": "healthy",
        "application": settings.APP_NAME,
        "environment": settings.ENVIRONMENT,
    }
