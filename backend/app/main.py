
from fastapi import FastAPI

from app.core.config import settings
from app.api.routes.chat import router as chat_router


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


@app.get("/")
async def root():
    return {
        "message": "Welcome to AXIS",
        "platform": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "status": "running",
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "application": settings.APP_NAME,
        "environment": settings.ENVIRONMENT,
    }
