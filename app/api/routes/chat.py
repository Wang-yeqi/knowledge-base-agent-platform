from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Conversation, Message
from app.db.session import get_db
from app.schemas import ChatRequest, ChatResponse
from app.services.agent import answer_question

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    db: Annotated[Session, Depends(get_db)],
) -> ChatResponse:
    if request.conversation_id is not None:
        conversation = db.get(Conversation, request.conversation_id)
        if conversation is None:
            raise HTTPException(status_code=404, detail="会话不存在")
    else:
        conversation = Conversation(title=request.message[:60])
        db.add(conversation)
        db.commit()
        db.refresh(conversation)

    previous = db.scalars(
        select(Message)
        .where(Message.conversation_id == conversation.id)
        .order_by(Message.id.desc())
        .limit(6)
    ).all()
    history = [{"role": message.role, "content": message.content} for message in reversed(previous)]

    db.add(
        Message(
            conversation_id=conversation.id,
            role="user",
            content=request.message,
        )
    )
    db.commit()

    result = answer_question(db, request.message, history)
    db.add(
        Message(
            conversation_id=conversation.id,
            role="assistant",
            content=result.answer,
            citations=result.citations,
            token_usage=result.usage,
        )
    )
    db.commit()

    return ChatResponse(
        conversation_id=conversation.id,
        answer=result.answer,
        route=result.route,
        citations=result.citations,
        usage=result.usage,
        grounded=result.grounded,
    )
