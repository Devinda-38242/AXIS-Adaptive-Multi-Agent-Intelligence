
from functools import lru_cache
from pathlib import Path

from qdrant_client import QdrantClient

from app.core.config import settings


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    """
    Create and return a persistent local Qdrant client.
    """

    storage_path = Path(settings.QDRANT_LOCAL_PATH)

    storage_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    client = QdrantClient(
        path=str(storage_path)
    )

    return client
