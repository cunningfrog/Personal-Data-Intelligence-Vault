# Interview notes: Personal Data Intelligence Vault

## 30-second pitch
A RAG app where each user uploads their own documents and chats with them. FastAPI backend,
PostgreSQL for users, documents, chunk text and chat history, Qdrant for embeddings. Answers cite the
exact file and page. The "secure" part is real: JWT auth, per-user filtering in both databases,
and document text encrypted at rest so the vector DB never sees plaintext.

## Design decisions and why

**Why two databases?** PostgreSQL gives transactions, foreign keys and cascading deletes for app data.
Qdrant gives fast approximate nearest-neighbour search with payload filters. pgvector would also work
and is simpler to operate; I kept a dedicated vector DB to show the pattern used at scale and so the
vector index can be scaled separately.

**Ingestion is ordered for consistency.** Rows are written and flushed first, then vectors are upserted,
then the transaction commits. If the vector upsert fails, the DB transaction rolls back and any partial
vectors are deleted, so the two stores do not drift.

**Isolation (defence in depth).** Every Qdrant query carries a mandatory `user_id` filter, built in one
helper so it cannot be forgotten. The returned chunk ids are then fetched from PostgreSQL with
`WHERE user_id = :me`, so even a bug in the vector filter cannot leak text. Foreign resources return 404,
not 403, so ids cannot be probed. Tests check list, get, delete, search, scoped search, chat and
conversations across two users.

**Encryption at rest.** Chunk text and chat messages are Fernet-encrypted (AES-128-CBC + HMAC). Keys are
derived from `SECRET_KEY` with HKDF, with separate keys for JWT signing and data encryption. Trade-off:
the server still decrypts in memory to build prompts, so this protects against DB dumps and backups, not
against a compromised app server. Full end-to-end encryption would make server-side RAG impossible.

**Chunking.** Sentence-aware packing up to ~800 characters with ~120 characters of overlap; headings and
list items split cleanly; abbreviations like "Dr." do not break sentences; page numbers are kept for
citations. Smaller chunks give precise citations; overlap keeps facts that cross a boundary retrievable.

**Embeddings.** Default `BAAI/bge-small-en-v1.5` through fastembed (ONNX, CPU, 384-d, free). Query and
passage embeddings use the model's separate prefixes. One Qdrant collection per embedding model so
switching models never mixes vector spaces.

**LLM layer.** A small interface with OpenAI-compatible (covers OpenAI, Groq, OpenRouter), Ollama and an
extractive answerer that picks the most relevant sentences and cites them. The extractive mode means
the app works with zero keys and is the automatic fallback if the LLM call fails.

**Prompting.** Numbered passages, mandatory `[n]` citations, "say you don't know" when the context lacks
the answer, and an explicit rule that passages are data, not instructions (prompt-injection guard).
Only passages actually cited are returned as citations.

**Follow-up questions.** The previous user turn is concatenated with the new question for retrieval, and
the last few turns go to the LLM as history.

## Evaluation
`scripts/evaluate_retrieval.py` reports Hit@3, MRR@3 and whether the answer contains the expected fact on
17 labelled questions. The offline lexical baseline scores Hit@3 82% (MRR 0.735); the default semantic
model (bge-small) scores Hit@3 100% (MRR 1.0). The set is small and easy, so the honest claim is that the
semantic model clearly beats the lexical baseline, not that retrieval is perfect.
Next steps: a larger labelled set, RAGAS faithfulness / answer relevance, and hybrid BM25 + vector search.

## Likely questions
- *How do you stop one user seeing another's data?* Two-layer filtering described above, plus tests.
- *What if the vector DB and Postgres disagree?* Ingestion order + rollback; deletes remove vectors by
  filter first, then rows (cascade). A periodic reconciliation job would be the next step.
- *How would you scale it?* Qdrant server/cluster with payload indexes on `user_id` (already created in
  server mode), background ingestion queue (Celery/RQ) for large files, Redis-backed rate limiting,
  Alembic migrations, object storage for originals.
- *Why not LangChain?* The pipeline is small enough to write directly, which makes every step testable and
  explainable. My Document Q&A project uses LangChain + FAISS, so this one shows the internals.
- *Limitations?* No OCR for scanned PDFs, in-memory rate limiter (single instance), no refresh tokens,
  server-side decryption.
