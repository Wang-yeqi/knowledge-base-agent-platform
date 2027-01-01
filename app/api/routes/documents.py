from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Document
from app.db.session import get_db
from app.schemas import DocumentOut
from app.services.ingestion import ingest_bytes

router = APIRouter(prefix="/documents", tags=["documents"])


def _document_out(document: Document) -> DocumentOut:
    return DocumentOut(
        id=document.id,
        filename=document.filename,
        status=document.status,
        chunks=len(document.chunks),
        created_at=document.created_at,
    )


@router.post("", response_model=DocumentOut)
async def upload_document(
    file: Annotated[UploadFile, File()],
    db: Annotated[Session, Depends(get_db)],
) -> DocumentOut:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="文件为空")
    try:
        document = ingest_bytes(
            db,
            file.filename or "upload.txt",
            data,
            file.content_type,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return _document_out(document)


@router.get("", response_model=list[DocumentOut])
def list_documents(db: Annotated[Session, Depends(get_db)]) -> list[DocumentOut]:
    documents = db.scalars(select(Document).order_by(Document.id.desc())).all()
    return [_document_out(document) for document in documents]


@router.get("/{document_id}", response_model=DocumentOut)
def get_document(
    document_id: int,
    db: Annotated[Session, Depends(get_db)],
) -> DocumentOut:
    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="文档不存在")
    return _document_out(document)
