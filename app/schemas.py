from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    status: str
    chunks: int = 0
    created_at: datetime | None = None


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=4, ge=1, le=20)


class SearchResult(BaseModel):
    chunk_id: int
    document_id: int
    filename: str
    page: int | None
    content: str
    score: float


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    conversation_id: int | None = None


class ChatResponse(BaseModel):
    conversation_id: int
    answer: str
    route: str
    citations: list[dict] = Field(default_factory=list)
    usage: dict = Field(default_factory=dict)
    grounded: bool = False
