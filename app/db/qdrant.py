from functools import lru_cache
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from app.core.config import get_settings

COLLECTION_NAME = "a1_chunks"


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    settings = get_settings()
    if settings.qdrant_mode == "local":
        Path(settings.qdrant_local_path).mkdir(parents=True, exist_ok=True)
        return QdrantClient(path=settings.qdrant_local_path)
    return QdrantClient(url=settings.qdrant_url, timeout=30)


def ensure_collection(client: QdrantClient, vector_size: int) -> None:
    if client.collection_exists(COLLECTION_NAME):
        info = client.get_collection(COLLECTION_NAME)
        vectors = info.config.params.vectors
        current_size = getattr(vectors, "size", None)
        if current_size is not None and current_size != vector_size:
            raise ValueError(
                f"Qdrant collection {COLLECTION_NAME} 的向量维度是 {current_size}，"
                f"当前 embedding 维度是 {vector_size}。请删除旧 collection 后重新入库。"
            )
        return

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )
