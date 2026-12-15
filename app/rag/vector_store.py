"""Qdrant vector store. Stores ONLY vectors plus ids (user, document, chunk) as payload;
the text itself lives encrypted in PostgreSQL. Every query is filtered by user_id."""

from __future__ import annotations

import logging
import uuid
import warnings
from dataclasses import dataclass

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from app.config import Settings

log = logging.getLogger(__name__)


@dataclass
class VectorHit:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    score: float


class QdrantStore:
    def __init__(self, client: QdrantClient, collection: str, dim: int):
        self.client = client
        self.collection = collection
        self.dim = dim
        self._ensure_collection()

    @classmethod
    def from_settings(cls, settings: Settings, dim: int, embedder_name: str) -> QdrantStore:
        if settings.qdrant_url:
            client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
        elif settings.qdrant_path == ":memory:":
            client = QdrantClient(location=":memory:")
        else:
            client = QdrantClient(path=settings.qdrant_path)
        # One collection per embedding model so switching models never mixes vector spaces.
        safe = "".join(c if c.isalnum() else "_" for c in embedder_name.lower())
        return cls(client, f"{settings.qdrant_collection}__{safe}", dim)

    def _ensure_collection(self) -> None:
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config=qm.VectorParams(size=self.dim, distance=qm.Distance.COSINE),
            )
        for field in ("user_id", "document_id"):
            try:  # payload indexes make the per-user filter fast on a Qdrant server
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")  # embedded mode warns that indexes are no-ops
                    self.client.create_payload_index(
                        self.collection, field, field_schema=qm.PayloadSchemaType.KEYWORD
                    )
            except Exception:  # embedded mode has no payload indexes; already-exists is fine too
                pass

    def upsert(
        self,
        user_id: uuid.UUID,
        document_id: uuid.UUID,
        chunk_ids: list[uuid.UUID],
        vectors: np.ndarray,
    ) -> None:
        points = [
            qm.PointStruct(
                id=str(cid),
                vector=vec.tolist(),
                payload={"user_id": str(user_id), "document_id": str(document_id)},
            )
            for cid, vec in zip(chunk_ids, vectors)
        ]
        for i in range(0, len(points), 256):
            self.client.upsert(self.collection, points=points[i : i + 256], wait=True)

    @staticmethod
    def _user_filter(user_id: uuid.UUID, document_ids: list[uuid.UUID] | None = None) -> qm.Filter:
        must: list[qm.Condition] = [
            qm.FieldCondition(key="user_id", match=qm.MatchValue(value=str(user_id)))
        ]
        if document_ids:
            must.append(
                qm.FieldCondition(
                    key="document_id", match=qm.MatchAny(any=[str(d) for d in document_ids])
                )
            )
        return qm.Filter(must=must)

    def search(
        self,
        user_id: uuid.UUID,
        vector: np.ndarray,
        top_k: int,
        document_ids: list[uuid.UUID] | None = None,
    ) -> list[VectorHit]:
        res = self.client.query_points(
            self.collection,
            query=vector.tolist(),
            query_filter=self._user_filter(user_id, document_ids),
            limit=top_k,
            with_payload=True,
        )
        hits = []
        for p in res.points:
            if p.payload.get("user_id") != str(user_id):  # belt and braces
                continue
            hits.append(
                VectorHit(uuid.UUID(str(p.id)), uuid.UUID(p.payload["document_id"]), float(p.score))
            )
        return hits

    def delete_document(self, user_id: uuid.UUID, document_id: uuid.UUID) -> None:
        self.client.delete(
            self.collection,
            points_selector=qm.FilterSelector(filter=self._user_filter(user_id, [document_id])),
            wait=True,
        )

    def delete_user(self, user_id: uuid.UUID) -> None:
        self.client.delete(
            self.collection,
            points_selector=qm.FilterSelector(filter=self._user_filter(user_id)),
            wait=True,
        )

    def count(self, user_id: uuid.UUID | None = None) -> int:
        flt = self._user_filter(user_id) if user_id else None
        return self.client.count(self.collection, count_filter=flt, exact=True).count

    def healthy(self) -> bool:
        try:
            self.client.get_collection(self.collection)
            return True
        except Exception as exc:
            log.warning("Qdrant health check failed: %s", exc)
            return False
