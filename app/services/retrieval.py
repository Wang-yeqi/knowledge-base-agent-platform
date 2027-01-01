from __future__ import annotations

import logging
from dataclasses import dataclass

import jieba
from rank_bm25 import BM25Okapi
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import Chunk, Document
from app.db.qdrant import COLLECTION_NAME, get_qdrant_client
from app.services.embeddings import embed_texts

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    chunk_id: int
    document_id: int
    filename: str
    page: int | None
    content: str
    score: float


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in jieba.lcut(text) if token.strip()]


def _vector_search(query: str, limit: int) -> list[RetrievedChunk]:
    try:
        client = get_qdrant_client()
        if not client.collection_exists(COLLECTION_NAME):
            return []
        query_vector = embed_texts([query])[0]
        if hasattr(client, "query_points"):
            response = client.query_points(
                collection_name=COLLECTION_NAME,
                query=query_vector,
                limit=limit,
                with_payload=True,
            )
            hits = response.points
        else:
            hits = client.search(
                collection_name=COLLECTION_NAME,
                query_vector=query_vector,
                limit=limit,
                with_payload=True,
            )
    except Exception as exc:
        logger.warning("Vector search failed, falling back to BM25: %s", exc)
        return []

    results: list[RetrievedChunk] = []
    for hit in hits:
        payload = hit.payload or {}
        results.append(
            RetrievedChunk(
                chunk_id=int(payload.get("chunk_id", hit.id)),
                document_id=int(payload.get("document_id", 0)),
                filename=str(payload.get("filename", "")),
                page=payload.get("page"),
                content=str(payload.get("content", "")),
                score=float(hit.score),
            )
        )
    return results


def _keyword_search(db: Session, query: str, limit: int) -> list[RetrievedChunk]:
    rows = db.execute(
        select(Chunk, Document.filename)
        .join(Document, Chunk.document_id == Document.id)
        .order_by(Chunk.id)
    ).all()
    if not rows:
        return []

    corpus = [tokenize(chunk.content) for chunk, _ in rows]
    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(tokenize(query))
    ranked = sorted(zip(rows, scores, strict=True), key=lambda item: float(item[1]), reverse=True)

    results: list[RetrievedChunk] = []
    for (chunk, filename), score in ranked[:limit]:
        if score <= 0:
            continue
        results.append(
            RetrievedChunk(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                filename=filename,
                page=(chunk.meta or {}).get("page"),
                content=chunk.content,
                score=float(score),
            )
        )
    return results


def retrieve(db: Session, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
    settings = get_settings()
    top_k = max(1, min(top_k or settings.retrieval_top_k, 20))
    candidate_limit = max(top_k * 3, 8)

    vector_results = _vector_search(query, candidate_limit)
    keyword_results = _keyword_search(db, query, candidate_limit)
    if not vector_results and not keyword_results:
        return []

    merged: dict[int, dict] = {}
    for rank, item in enumerate(vector_results, start=1):
        entry = merged.setdefault(item.chunk_id, {"item": item, "score": 0.0})
        entry["item"] = item
        entry["score"] += 1.0 / (60 + rank)
    for rank, item in enumerate(keyword_results, start=1):
        entry = merged.setdefault(item.chunk_id, {"item": item, "score": 0.0})
        entry["score"] += 1.0 / (60 + rank)

    ordered = sorted(merged.values(), key=lambda entry: entry["score"], reverse=True)
    return [
        RetrievedChunk(
            chunk_id=entry["item"].chunk_id,
            document_id=entry["item"].document_id,
            filename=entry["item"].filename,
            page=entry["item"].page,
            content=entry["item"].content,
            score=float(entry["score"]),
        )
        for entry in ordered[:top_k]
    ]
