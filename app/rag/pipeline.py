"""The RAG pipeline: ingest -> chunk -> embed -> index, and retrieve -> ground -> answer."""

from __future__ import annotations

import hashlib
import logging
import re
import uuid
from dataclasses import dataclass, field
from datetime import timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings
from app.models import Chunk, Conversation, Document, Message, User, utcnow
from app.rag.chunking import chunk_pages
from app.rag.embeddings import Embedder
from app.rag.llm import LLM, ContextPassage, ExtractiveLLM, HistoryTurn
from app.rag.parsing import extract_pages
from app.rag.vector_store import QdrantStore
from app.security import Cipher

log = logging.getLogger(__name__)


class IngestError(ValueError):
    pass


class DuplicateDocumentError(IngestError):
    def __init__(self, existing: Document):
        super().__init__(f"'{existing.filename}' is already in your vault")
        self.existing = existing


@dataclass
class RetrievedChunk:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    page: int
    chunk_index: int
    text: str
    score: float


@dataclass
class Citation:
    number: int  # matches the [n] marker in the answer text
    chunk: RetrievedChunk


@dataclass
class Answer:
    answer: str
    citations: list[Citation]
    provider: str
    conversation_id: uuid.UUID
    warnings: list[str] = field(default_factory=list)


_CITE = re.compile(r"\[(\d+)\]")


class RagService:
    def __init__(
        self,
        settings: Settings,
        embedder: Embedder,
        store: QdrantStore,
        llm: LLM,
        cipher: Cipher,
    ):
        self.settings = settings
        self.embedder = embedder
        self.store = store
        self.llm = llm
        self.cipher = cipher
        self._fallback = ExtractiveLLM()

    # ------------------------------------------------------------ ingestion
    def ingest(
        self, db: Session, user: User, filename: str, content_type: str, data: bytes
    ) -> Document:
        digest = hashlib.sha256(data).hexdigest()
        existing = db.scalar(
            select(Document).where(Document.user_id == user.id, Document.sha256 == digest)
        )
        if existing:
            raise DuplicateDocumentError(existing)

        pages = extract_pages(filename, data)
        pieces = chunk_pages(pages, self.settings.chunk_size, self.settings.chunk_overlap)
        if not pieces:
            raise IngestError("No extractable text found (scanned PDFs need OCR first)")

        doc = Document(
            id=uuid.uuid4(),
            user_id=user.id,
            filename=filename,
            content_type=content_type or "application/octet-stream",
            size_bytes=len(data),
            sha256=digest,
            num_pages=len(pages),
            num_chunks=len(pieces),
        )
        chunk_rows = [
            Chunk(
                id=uuid.uuid4(),
                document_id=doc.id,
                user_id=user.id,
                chunk_index=p.index,
                page=p.page,
                char_count=len(p.text),
                text_encrypted=self.cipher.encrypt(p.text),
            )
            for p in pieces
        ]
        db.add(doc)
        db.add_all(chunk_rows)
        db.flush()  # catch DB errors before touching the vector store

        vectors = self.embedder.embed_documents([p.text for p in pieces])
        try:
            self.store.upsert(user.id, doc.id, [c.id for c in chunk_rows], vectors)
            db.commit()
        except Exception:
            db.rollback()
            try:
                self.store.delete_document(user.id, doc.id)
            except Exception:  # pragma: no cover - best effort cleanup
                log.exception("cleanup of vectors failed for %s", doc.id)
            raise
        log.info("indexed %s (%d chunks) for user %s", filename, len(pieces), user.id)
        return doc

    def delete_document(self, db: Session, user: User, doc: Document) -> None:
        assert doc.user_id == user.id
        self.store.delete_document(user.id, doc.id)
        db.delete(doc)
        db.commit()

    def delete_user(self, db: Session, user: User) -> None:
        self.store.delete_user(user.id)
        db.delete(user)
        db.commit()

    # ------------------------------------------------------------ retrieval
    def retrieve(
        self,
        db: Session,
        user: User,
        query: str,
        top_k: int | None = None,
        document_ids: list[uuid.UUID] | None = None,
    ) -> list[RetrievedChunk]:
        k = top_k or self.settings.top_k
        qvec = self.embedder.embed_query(query)
        hits = self.store.search(user.id, qvec, k, document_ids)
        hits = [h for h in hits if h.score >= self.settings.min_score]
        if not hits:
            return []
        rows = db.execute(
            select(Chunk, Document.filename)
            .join(Document, Document.id == Chunk.document_id)
            # Defence in depth: even if the vector store returned a foreign id, the
            # relational lookup is scoped to the authenticated user.
            .where(Chunk.id.in_([h.chunk_id for h in hits]), Chunk.user_id == user.id)
        ).all()
        by_id = {chunk.id: (chunk, fname) for chunk, fname in rows}
        results = []
        for h in hits:
            if h.chunk_id not in by_id:
                continue
            chunk, fname = by_id[h.chunk_id]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    filename=fname,
                    page=chunk.page,
                    chunk_index=chunk.chunk_index,
                    text=self.cipher.decrypt(chunk.text_encrypted),
                    score=round(h.score, 4),
                )
            )
        return results

    # ------------------------------------------------------------ chat
    def _history(self, conv: Conversation) -> list[HistoryTurn]:
        turns = conv.messages[-2 * self.settings.history_turns :]
        return [HistoryTurn(m.role, self.cipher.decrypt(m.content_encrypted)) for m in turns]

    def chat(
        self,
        db: Session,
        user: User,
        question: str,
        conversation: Conversation | None = None,
        top_k: int | None = None,
        document_ids: list[uuid.UUID] | None = None,
    ) -> Answer:
        if conversation is None:
            conversation = Conversation(id=uuid.uuid4(), user_id=user.id, title=question[:120])
            db.add(conversation)
            db.flush()
        history = self._history(conversation)

        # Make follow-ups ("what about the second one?") retrievable by adding the last user turn.
        last_user = next((t.content for t in reversed(history) if t.role == "user"), "")
        retrieval_query = f"{last_user}\n{question}" if last_user else question
        chunks = self.retrieve(db, user, retrieval_query, top_k, document_ids)
        passages = [
            ContextPassage(i + 1, c.filename, c.page, c.text) for i, c in enumerate(chunks)
        ]

        warnings: list[str] = []
        provider = self.llm.name
        try:
            text = self.llm.generate(question, passages, history)
        except Exception as exc:
            log.warning("LLM provider %s failed: %s; using extractive fallback", provider, exc)
            warnings.append(f"LLM provider unavailable ({type(exc).__name__}); showing an extractive answer")
            provider = self._fallback.name
            text = self._fallback.generate(question, passages, history)

        # Keep only the passages the answer actually cites (all of them if it cites none).
        cited_numbers = {int(n) for n in _CITE.findall(text)}
        citations = [
            Citation(i + 1, c) for i, c in enumerate(chunks) if (i + 1) in cited_numbers
        ] or [Citation(i + 1, c) for i, c in enumerate(chunks)]

        # Stored citation metadata holds ids only, never document text (that stays encrypted).
        citation_json = [
            {
                "number": c.number,
                "document_id": str(c.chunk.document_id),
                "filename": c.chunk.filename,
                "page": c.chunk.page,
                "score": c.chunk.score,
            }
            for c in citations
        ]
        now = utcnow()
        db.add_all(
            [
                Message(
                    conversation_id=conversation.id,
                    role="user",
                    content_encrypted=self.cipher.encrypt(question),
                    created_at=now,
                ),
                Message(
                    conversation_id=conversation.id,
                    role="assistant",
                    content_encrypted=self.cipher.encrypt(text),
                    citations=citation_json,
                    created_at=now + timedelta(microseconds=1),
                ),
            ]
        )
        db.commit()
        return Answer(text, citations, provider, conversation.id, warnings)
