from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.schemas import SearchRequest, SearchResult
from app.services.retrieval import retrieve

router = APIRouter(tags=["search"])


@router.post("/search", response_model=list[SearchResult])
def search(
    request: SearchRequest,
    db: Annotated[Session, Depends(get_db)],
) -> list[SearchResult]:
    results = retrieve(db, request.query, request.top_k)
    return [
        SearchResult(
            chunk_id=item.chunk_id,
            document_id=item.document_id,
            filename=item.filename,
            page=item.page,
            content=item.content,
            score=item.score,
        )
        for item in results
    ]
