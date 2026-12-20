from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.config import settings


# Create PostgreSQL database engine
engine = create_engine(
    settings.DATABASE_URL,
    pool_pre_ping=True,  # Enable connection pool pre-ping to check if connections are alive    
)

# Create database sessions
SessionLocal = sessionmaker(
    autocommit = False,
    autoflush = False,
    bind = engine
)

# Dependancy for Fast API database operations
def get_db():
    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()
