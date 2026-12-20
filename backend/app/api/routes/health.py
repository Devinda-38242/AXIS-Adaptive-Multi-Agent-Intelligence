
from fastapi import APIRouter

from app.core.config import settings
from app.core.logging import get_logger


router = APIRouter()

logger = get_logger(__name__)


@router.get("/health")
async def health_check():
    logger.info("AXIS health check requested")

    return {
        "status": "healthy",
        "application": settings.APP_NAME,
        "environment": settings.ENVIRONMENT,
    }
