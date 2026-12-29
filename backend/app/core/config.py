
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

    # Automatic memory extraction settings
    MEMORY_EXTRACTION_ENABLED: bool = True
    MEMORY_EXTRACTION_MODEL: str = ""
    MEMORY_MIN_CONFIDENCE: float = 0.7
    MEMORY_MIN_IMPORTANCE: float = 0.6
    MEMORY_MAX_CANDIDATES: int = 5
    MEMORY_MAX_CONTENT_LENGTH: int = 500
    MEMORY_DEDUPLICATION_SIMILARITY_THRESHOLD: float = 0.80
    MEMORY_UPDATE_SIMILARITY_THRESHOLD: float = 0.50
    MEMORY_EXISTING_CHECK_LIMIT: int = 50

    # Workflow recovery & retry settings (Phase 04.4)
    WORKFLOW_CHECKPOINT_ENABLED: bool = True
    WORKFLOW_RECOVERY_ENABLED: bool = True
    WORKFLOW_MAX_RETRIES: int = 3
    WORKFLOW_INITIAL_RETRY_DELAY: float = 0.5
    WORKFLOW_MAX_RETRY_DELAY: float = 30.0
    WORKFLOW_RETRY_BACKOFF_MULTIPLIER: float = 2.0
    WORKFLOW_RETRY_JITTER: bool = True
    WORKFLOW_LEASE_TIMEOUT_SECONDS: int = 300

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
