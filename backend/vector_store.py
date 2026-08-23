
from qdrant_client import QdrantClient
from config import settings


def _build_client() -> QdrantClient:
    if settings.QDRANT_MODE == "embedded":
        return QdrantClient(path=settings.QDRANT_PATH)
    return QdrantClient(url=settings.QDRANT_URL)


qdrant = _build_client()