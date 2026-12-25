
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):

    # Application settings
    APP_NAME: str = "AXIS"
    APP_VERSION: str = "0.1.0"
    ENVIRONMENT: str = "development"
    DEBUG: bool = True

    # Gemini settings
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"
    
    GEMINI_EMBEDDING_MODEL: str = "gemini-embedding-001"
    GEMINI_EMBEDDING_DIMENSIONS: int = 768

    # PostgreSQL settings
    DATABASE_URL: str = (
        "postgresql+psycopg://postgres:password@localhost:5432/axis_db"
    )

    # Qdrant settings
    QDRANT_LOCAL_PATH: str = str(
        PROJECT_ROOT / "storage" / "qdrant"
    )

    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_API_KEY: str = ""

    # Environment configuration
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


settings = Settings()
