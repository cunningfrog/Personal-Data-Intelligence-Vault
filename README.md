# Personal Data Intelligence Vault

A retrieval-augmented generation (RAG) app to **securely search and chat with your own documents**.
Upload PDFs, Word files, Markdown or text; ask questions in plain English; get answers grounded in
*your* files with page-level citations. Built with **FastAPI**, **PostgreSQL** (application data) and
**Qdrant** (vector database), and it runs with **no paid API key**.

![CI](https://github.com/cunningfrog/Personal-Data-Intelligence-Vault/actions/workflows/ci.yml/badge.svg)

## Features

- **Chat with your documents**: multi-turn chat, answers cite `[n]` passages with file name and page.
- **Semantic search**: vector search over all your files, or only the ones you pick.
- **Secure by design**
  - JWT auth with bcrypt-hashed passwords, login rate limiting and no account enumeration.
  - **Per-user isolation at two layers**: every vector query is filtered by `user_id` in Qdrant, and every
    chunk lookup is filtered by `user_id` again in PostgreSQL. Other users' ids return `404`.
  - **Encryption at rest**: chunk text and chat history are stored Fernet-encrypted in PostgreSQL.
    The vector DB holds only vectors and ids, never plaintext.
  - Prompt-injection guard: the system prompt treats document text as data, not instructions.
  - Upload limits (type + size), SHA-256 de-duplication, security headers, delete-my-account endpoint.
- **Pluggable models**
  - Embeddings: `fastembed` (BAAI/bge-small-en-v1.5, local CPU, free) · any OpenAI-compatible API · `hash` (offline).
  - LLM: any OpenAI-compatible API (OpenAI, **Groq free tier**, OpenRouter) · **Ollama** (local) ·
    **extractive** mode that needs no LLM at all. If the LLM fails, the app falls back to extractive answers.
- **Production basics**: Docker Compose stack, health checks, GitHub Actions CI (PostgreSQL + SQLite +
  Docker smoke test), one-click Hugging Face Spaces deploy from GitHub Actions, a Render blueprint and a
  retrieval-evaluation script.

## Architecture

```mermaid
flowchart LR
    U[Browser UI<br/>vanilla JS] -->|JWT| API[FastAPI]
    subgraph Ingestion
      API --> P[Parse PDF / DOCX / TXT / MD] --> C[Sentence-aware chunking<br/>with overlap] --> E[Embedder<br/>fastembed bge-small]
    end
    E -->|vectors + user_id, doc_id| Q[(Qdrant<br/>vector DB)]
    C -->|encrypted chunk text| PG[(PostgreSQL<br/>users, documents,<br/>chunks, chats)]
    subgraph Question answering
      API --> QE[Embed question] --> Q
      Q -->|top-k chunk ids<br/>filtered by user_id| R[Fetch + decrypt chunks<br/>filtered by user_id] --> PG
      R --> L[LLM: Groq / OpenAI / Ollama<br/>or extractive fallback]
    end
    L -->|answer + citations| API
```

**Request flow for a question**
1. The question (plus the previous user turn, for follow-ups) is embedded.
2. Qdrant returns the top-k chunk ids, restricted to the caller's `user_id` (and optional document ids).
3. PostgreSQL returns those chunks only if they belong to the caller; the text is decrypted in memory.
4. The LLM gets numbered passages and must cite them; the answer and citation metadata are saved
   (encrypted) to the conversation.

| Store | Holds | Why |
|---|---|---|
| PostgreSQL | users, documents, chunk text (encrypted), conversations, messages (encrypted) | relational integrity, cascading deletes, transactions |
| Qdrant | 384-d vectors + `{user_id, document_id}` payload | fast filtered ANN search; no sensitive text |

## Quick start

### Option A: Docker Compose (recommended)

```bash
git clone https://github.com/cunningfrog/Personal-Data-Intelligence-Vault.git
cd Personal-Data-Intelligence-Vault
cp .env.example .env            # set SECRET_KEY to a long random string
docker compose up --build       # open http://localhost:8000
```

Optional free LLM: create a key at [console.groq.com](https://console.groq.com), then in `.env`:

```bash
LLM_API_BASE=https://api.groq.com/openai/v1
LLM_API_KEY=your-key
LLM_MODEL=llama-3.1-8b-instant
```

Fully local LLM instead: `docker compose --profile ollama up -d`, run
`docker compose exec ollama ollama pull llama3.2`, and set `LLM_PROVIDER=ollama`,
`OLLAMA_HOST=http://ollama:11434`.

### Option B: run locally without Docker

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
# PostgreSQL must be running; Qdrant runs embedded on disk if QDRANT_URL is unset
export DATABASE_URL=postgresql+psycopg://vault:vault@localhost:5432/vault
export SECRET_KEY=$(python -c "import secrets;print(secrets.token_urlsafe(48))")
uvicorn app.main:app --reload
```

Load the sample documents and ask a first question:

```bash
python -m scripts.seed_demo --url http://localhost:8000
```

Interactive API docs are at `http://localhost:8000/docs`.

## API

| Method | Path | Description |
|---|---|---|
| POST | `/api/auth/register` | create an account |
| POST | `/api/auth/login` | OAuth2 password form, returns a JWT |
| GET / DELETE | `/api/auth/me` | current user / delete account and all data |
| POST | `/api/documents` | upload and index a file (multipart) |
| GET | `/api/documents` | list your documents |
| GET / DELETE | `/api/documents/{id}` | one document / delete it with its vectors |
| POST | `/api/search` | semantic search `{query, top_k?, document_ids?}` |
| POST | `/api/chat` | RAG chat `{question, conversation_id?, top_k?, document_ids?}` |
| GET / DELETE | `/api/conversations[/{id}]` | chat history |
| GET | `/api/health` | DB, vector store and provider status |

## Tests and evaluation

```bash
pytest -q                                                    # SQLite + in-memory Qdrant, no network
TEST_DATABASE_URL=postgresql+psycopg://vault:vault@localhost:5432/vault_test pytest -q
python -m scripts.evaluate_retrieval                         # Hit@3, MRR@3 on samples/eval_questions.json
```

33 tests cover chunking, parsing, encryption, tokens, rate limiting, upload validation, search ranking,
chat with citations and history, LLM failure fallback, and **cross-user isolation** (a second user can
never list, fetch, delete, search or chat over the first user's documents or conversations).

Results on the 17 labelled sample questions (a small, fictional set, so treat it as a smoke test):

| Embedder | Hit@3 | MRR@3 | Answer contains expected fact |
|---|---|---|---|
| `hash` (lexical baseline, no model) | 82.4% | 0.735 | 94.1% |
| `fastembed` BAAI/bge-small-en-v1.5 (default) | 100% | 1.000 | 100% |

CI reruns the semantic evaluation on every push (the "Retrieval evaluation" step).

## Deployment

### Hugging Face Spaces (free, one account, recommended)

The app runs as a single Docker container on a free CPU Space: SQLite + embedded Qdrant on the
container disk, and the `bge-small` embedding model baked into the image. A GitHub Action
(`.github/workflows/deploy-hf.yml`) creates the Space and redeploys it after every green CI run on `main`.

1. Sign up at huggingface.co.
2. Hugging Face: profile picture > **Settings** > **Access Tokens** > **Create new token** >
   type **Write** > name it `github-deploy` > **Create token** > copy it.
3. GitHub: this repo > **Settings** > **Secrets and variables** > **Actions** > **New repository secret** >
   name `HF_TOKEN`, paste the token > **Add secret**.
4. Optional, for full LLM answers: create a free key at console.groq.com > **API Keys**, and add it as a
   second secret named `LLM_API_KEY`.
5. GitHub: **Actions** tab > **Deploy to Hugging Face** > **Run workflow** > **Run workflow**.
6. When the run is green, open `https://huggingface.co/spaces/<your-hf-username>/personal-data-vault`.
   The first build takes about 5 to 10 minutes. The app itself is at
   `https://<your-hf-username>-personal-data-vault.hf.space`.

Free Spaces sleep after 48 hours without visits and wake on the next visit. Their disk is temporary, so
accounts and uploads reset when the Space restarts. To keep data, add `DATABASE_URL` (a free Neon
PostgreSQL URL), `QDRANT_URL` and `QDRANT_API_KEY` (a free Qdrant Cloud cluster) and a long random
`SECRET_KEY` as GitHub secrets and rerun the workflow; they are passed to the Space as secrets.

### Other hosts

- **Docker Compose** anywhere: `docker compose up --build` (PostgreSQL + Qdrant server + app).
- **Render**: New > Blueprint > this repo. `render.yaml` creates the web service and a free PostgreSQL;
  add `QDRANT_URL` / `QDRANT_API_KEY` from Qdrant Cloud. The free plan has 512 MB RAM, which is tight for
  the embedding model.
- **Any Docker host** (Railway, Fly.io, a VM): build the `Dockerfile`; it listens on `$PORT`. With no
  database settings it runs the self-contained SQLite + embedded Qdrant demo.

Keep `SECRET_KEY` (or `ENCRYPTION_KEY`) stable wherever data is permanent: it decrypts the stored text.
With `ENVIRONMENT=prod` the app refuses to start without it.

## Project structure

```
app/
  main.py            app factory, lifespan wiring, security headers, health
  config.py          settings from env vars
  models.py          SQLAlchemy models (users, documents, chunks, conversations, messages)
  security.py        bcrypt, JWT, Fernet encryption, login rate limiter
  routers/           auth, documents + search, chat + conversations
  rag/
    parsing.py       PDF / DOCX / TXT / MD / CSV -> pages
    chunking.py      sentence-aware chunking with overlap and page numbers
    embeddings.py    fastembed / OpenAI-compatible / hash embedders
    vector_store.py  Qdrant wrapper with mandatory per-user filters
    llm.py           OpenAI-compatible, Ollama and extractive answerers + prompt
    pipeline.py      ingest, retrieve, chat (the RAG service)
  static/            single-page UI
tests/               unit + API tests
scripts/             seed_demo.py, evaluate_retrieval.py, deploy_hf_space.py
samples/             fictional demo documents + evaluation questions
```

## Resume bullets

- Built a retrieval-augmented generation (RAG) application to securely search and chat with personal
  documents, using vector search (Qdrant) to ground answers in the user's own files with page-level citations.
- Developed a FastAPI backend with PostgreSQL for application data and a vector database for embeddings;
  enforced per-user isolation at both layers, JWT auth, and Fernet encryption of document text at rest.
- Designed pluggable embedding and LLM providers (local fastembed, Groq/OpenAI, Ollama, extractive fallback),
  containerised with Docker Compose and covered by 33 automated tests in GitHub Actions CI.

## Interview talking points

See [`docs/INTERVIEW.md`](docs/INTERVIEW.md) for design decisions, trade-offs and likely questions.

## Screenshots

Run the app, then save screenshots of the sign-in page, the chat view with citations and the search view
into `docs/screenshots/` and link them here.

## License

MIT
