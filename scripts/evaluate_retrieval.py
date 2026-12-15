"""Measure retrieval quality (Hit@k, MRR) and answer containment on the sample set.

Usage:
    python -m scripts.evaluate_retrieval                     # default embedder (fastembed)
    EMBEDDING_PROVIDER=hash python -m scripts.evaluate_retrieval

Runs fully in-process: temporary SQLite + in-memory Qdrant, so it never touches real data.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from app.config import Settings
from app.db import init_db, make_engine, make_session_factory
from app.models import User
from app.rag.embeddings import build_embedder
from app.rag.llm import ExtractiveLLM
from app.rag.pipeline import RagService
from app.rag.vector_store import QdrantStore
from app.security import Cipher

SAMPLES = Path(__file__).resolve().parent.parent / "samples"
K = 3


def main() -> None:
    tmp = tempfile.mkdtemp()
    settings = Settings(
        environment="test",
        database_url=f"sqlite:///{tmp}/eval.db",
        qdrant_path=":memory:",
        secret_key="evaluation-only-secret-key-0123456789",
        embedding_provider=os.getenv("EMBEDDING_PROVIDER", "fastembed"),
        llm_provider="extractive",
    )
    engine = make_engine(settings.database_url)
    init_db(engine)
    embedder = build_embedder(settings)
    store = QdrantStore.from_settings(settings, embedder.dim, embedder.name)
    rag = RagService(settings, embedder, store, ExtractiveLLM(), Cipher(settings.secret_key))

    questions = json.loads((SAMPLES / "eval_questions.json").read_text())
    with make_session_factory(engine)() as db:
        user = User(email="eval@example.com", password_hash="x")
        db.add(user)
        db.commit()
        for path in sorted(SAMPLES.iterdir()):
            if path.suffix in {".md", ".txt"}:
                rag.ingest(db, user, path.name, "text/plain", path.read_bytes())

        hits = rr = contains = 0
        for q in questions:
            results = rag.retrieve(db, user, q["question"], top_k=K)
            files = [r.filename for r in results]
            if q["source"] in files:
                hits += 1
                rr += 1 / (files.index(q["source"]) + 1)
            answer = rag.chat(db, user, q["question"]).answer
            ok = q["answer_contains"].lower() in answer.lower()
            contains += ok
            print(f"{'OK ' if ok else '-- '} {q['question'][:60]:<60} top={files[0] if files else None}")

    n = len(questions)
    print(f"\nEmbedder: {embedder.name}   questions: {n}")
    print(f"Hit@{K}: {hits / n:.2%}   MRR@{K}: {rr / n:.3f}   answer contains expected fact: {contains / n:.2%}")


if __name__ == "__main__":
    main()
