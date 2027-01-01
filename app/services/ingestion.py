from __future__ import annotations

import hashlib
import logging
import mimetypes

from qdrant_client.models import PointStruct
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import Chunk, Document
from app.db.qdrant import COLLECTION_NAME, ensure_collection, get_qdrant_client
from app.services.chunking import chunk_text
from app.services.embeddings import embed_texts
from app.services.parsing import parse_document

logger = logging.getLogger(__name__)


def ingest_bytes(
    db: Session,
    filename: str,
    data: bytes,
    mime_type: str | None = None,
) -> Document:
    settings = get_settings()
    content_hash = hashlib.sha256(data).hexdigest()

    existing = db.scalar(select(Document).where(Document.content_hash == content_hash))
    if existing is not None:
        return existing

    pages = parse_document(filename, data)
    if not pages:
        raise ValueError("文件里没有可提取的文本")

    document = Document(
        filename=filename,
        content_hash=content_hash,
        mime_type=mime_type or mimetypes.guess_type(filename)[0] or "application/octet-stream",
        status="processing",
        meta={"pages": len(pages)},
    )
    db.add(document)
    db.flush()

    chunks: list[Chunk] = []
    for page_number, page_text in pages:
        for piece in chunk_text(
            page_text,
            chunk_size=settings.chunk_size_chars,
            overlap=settings.chunk_overlap_chars,
        ):
            chunks.append(
                Chunk(
                    document_id=document.id,
                    chunk_index=len(chunks),
                    content=piece,
                    token_count=max(1, len(piece) // 2),
                    meta={"page": page_number},
                )
            )

    if not chunks:
        db.rollback()
        raise ValueError("切分后没有得到文本片段")

    db.add_all(chunks)
    db.commit()
    document_id = document.id

    try:
        vectors = embed_texts([chunk.content for chunk in chunks])
        if len(vectors) != len(chunks):
            raise ValueError("embedding 数量与 chunk 数量不一致")

        client = get_qdrant_client()
        ensure_collection(client, len(vectors[0]))
        points = [
            PointStruct(
                id=chunk.id,
                vector=vector,
                payload={
                    "chunk_id": chunk.id,
                    "document_id": document.id,
                    "filename": document.filename,
                    "page": (chunk.meta or {}).get("page"),
                    "content": chunk.content,
                    "token_count": chunk.token_count,
                },
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        client.upsert(collection_name=COLLECTION_NAME, points=points, wait=True)

        document.status = "ready"
        document.meta = {"pages": len(pages), "chunks": len(chunks)}
        db.commit()
        logger.info("Ingested %s: %s chunks", document.filename, len(chunks))
        return document
    except Exception as exc:
        db.rollback()
        failed = db.get(Document, document_id)
        if failed is not None:
            failed.status = "failed"
            failed.meta = {
                "pages": len(pages),
                "chunks": len(chunks),
                "error": str(exc)[:500],
            }
            db.commit()
        raise
