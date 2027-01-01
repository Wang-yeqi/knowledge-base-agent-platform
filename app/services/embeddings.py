from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence

import httpx

from app.core.config import get_settings


class EmbeddingError(RuntimeError):
    pass


def _mock_embed(text: str, dim: int) -> list[float]:
    """Deterministic hash embedding for smoke tests; NOT semantic."""
    vector = [0.0] * dim
    tokens = re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]", text.lower())
    if not tokens:
        vector[0] = 1.0
        return vector
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % dim
        vector[index] += 1.0 if digest[4] % 2 else -1.0
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def embed_texts(texts: Sequence[str]) -> list[list[float]]:
    if not texts:
        return []

    settings = get_settings()
    if settings.mock_ai:
        return [_mock_embed(text, settings.mock_embedding_dim) for text in texts]

    if not settings.embedding_api_key:
        raise EmbeddingError("EMBEDDING_API_KEY 为空。请在 .env 填写，或先设置 MOCK_AI=true。")

    url = settings.embedding_base_url.rstrip("/") + "/embeddings"
    headers = {"Authorization": f"Bearer {settings.embedding_api_key}"}
    result: list[list[float]] = []

    for start in range(0, len(texts), 32):
        batch = list(texts[start : start + 32])
        payload = {"model": settings.embedding_model, "input": batch}
        try:
            response = httpx.post(url, headers=headers, json=payload, timeout=60)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise EmbeddingError(
                f"Embedding API 返回 {exc.response.status_code}: {exc.response.text[:300]}"
            ) from exc
        except httpx.HTTPError as exc:
            raise EmbeddingError(f"Embedding 请求失败: {exc}") from exc

        data = response.json().get("data", [])
        data.sort(key=lambda item: item.get("index", 0))
        result.extend(item["embedding"] for item in data)

    if len(result) != len(texts):
        raise EmbeddingError("Embedding API 返回数量与输入不一致")
    return result
