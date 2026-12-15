from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.deps import get_current_user, get_db, get_rag
from app.models import Conversation, User
from app.rag.pipeline import RagService
from app.schemas import (
    ChatRequest,
    ChatResponse,
    CitationOut,
    ConversationDetail,
    ConversationOut,
    MessageOut,
)

router = APIRouter(prefix="/api", tags=["chat"])


def _owned_conversation(db: Session, user: User, cid: uuid.UUID) -> Conversation:
    conv = db.scalar(select(Conversation).where(Conversation.id == cid, Conversation.user_id == user.id))
    if conv is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")
    return conv


@router.post("/chat", response_model=ChatResponse)
def chat(
    body: ChatRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    rag: RagService = Depends(get_rag),
):
    conv = _owned_conversation(db, user, body.conversation_id) if body.conversation_id else None
    result = rag.chat(db, user, body.question, conv, body.top_k, body.document_ids)
    return ChatResponse(
        answer=result.answer,
        citations=[
            CitationOut(
                number=c.number,
                document_id=c.chunk.document_id,
                filename=c.chunk.filename,
                page=c.chunk.page,
                score=c.chunk.score,
                snippet=c.chunk.text[:400],
            )
            for c in result.citations
        ],
        conversation_id=result.conversation_id,
        provider=result.provider,
        warnings=result.warnings,
    )


@router.get("/conversations", response_model=list[ConversationOut])
def list_conversations(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    convs = db.scalars(
        select(Conversation)
        .where(Conversation.user_id == user.id)
        .order_by(Conversation.created_at.desc())
    ).all()
    return [ConversationOut(id=c.id, title=c.title, created_at=c.created_at) for c in convs]


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail)
def get_conversation(
    conversation_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    rag: RagService = Depends(get_rag),
):
    conv = _owned_conversation(db, user, conversation_id)
    return ConversationDetail(
        id=conv.id,
        title=conv.title,
        created_at=conv.created_at,
        messages=[
            MessageOut(
                role=m.role,
                content=rag.cipher.decrypt(m.content_encrypted),
                citations=[CitationOut(**c) for c in m.citations] if m.citations else None,
                created_at=m.created_at,
            )
            for m in conv.messages
        ],
    )


@router.delete("/conversations/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_conversation(
    conversation_id: uuid.UUID, user: User = Depends(get_current_user), db: Session = Depends(get_db)
):
    db.delete(_owned_conversation(db, user, conversation_id))
    db.commit()
