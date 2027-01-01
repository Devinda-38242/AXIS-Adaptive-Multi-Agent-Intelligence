
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):

    # Application settings
    APP_NAME: str = "AXIS"
    APP_VERSION: str = "0.1.0"
    ENVIRONMENT: str = "development"
    DEBUG: bool = False

    # Authentication cookies are host-only and server sessions expire after this window.
    AUTH_SESSION_TTL_HOURS: int = Field(default=12, ge=1, le=168)
    AUTH_COOKIE_SECURE: bool = False
    AUTH_CSRF_SECRET: str = ""

    # Maximum upload size checked before any dataset/document parser is invoked.
    DATASET_MAX_FILE_SIZE_BYTES: int = Field(
        default=25 * 1024 * 1024,
        ge=1024 * 1024,
        le=100 * 1024 * 1024,
    )
    DATASET_STORAGE_DIR: str = str(PROJECT_ROOT / "storage" / "datasets")
    DOCUMENT_MAX_FILE_SIZE_BYTES: int = Field(
        default=10 * 1024 * 1024,
        ge=1024 * 1024,
        le=50 * 1024 * 1024,
    )

    # Gemini settings
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-3.5-flash"
    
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

    @model_validator(mode="after")
    def reject_placeholder_database_credentials_in_production(self) -> "Settings":
        if (
            self.ENVIRONMENT.strip().lower() in {"production", "prod"}
            and self.DATABASE_URL
            == "postgresql+psycopg://postgres:password@localhost:5432/axis_db"
        ):
            raise ValueError("DATABASE_URL must be configured for production.")
        if self.ENVIRONMENT.strip().lower() in {"production", "prod"}:
            if not self.AUTH_COOKIE_SECURE:
                raise ValueError("AUTH_COOKIE_SECURE must be enabled in production.")
            if len(self.AUTH_CSRF_SECRET.encode("utf-8")) < 32:
                raise ValueError("AUTH_CSRF_SECRET must contain at least 32 bytes in production.")
        return self


settings = Settings()
