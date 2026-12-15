"""FastAPI application factory."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db import init_db, make_engine, make_session_factory
from app.deps import get_db
from app.rag.embeddings import build_embedder
from app.rag.llm import build_llm
from app.rag.pipeline import RagService
from app.rag.vector_store import QdrantStore
from app.routers import auth, chat, documents
from app.schemas import HealthOut
from app.security import Cipher, LoginRateLimiter, TokenService

STATIC_DIR = Path(__file__).parent / "static"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    settings.warn_if_insecure()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = make_engine(settings.database_url)
        init_db(engine)
        embedder = build_embedder(settings)
        store = QdrantStore.from_settings(settings, embedder.dim, embedder.name)
        app.state.settings = settings
        app.state.engine = engine
        app.state.session_factory = make_session_factory(engine)
        app.state.tokens = TokenService(settings.secret_key, settings.access_token_expire_minutes)
        app.state.login_limiter = LoginRateLimiter(
            settings.login_rate_limit, settings.login_rate_window_seconds
        )
        app.state.rag = RagService(
            settings,
            embedder,
            store,
            build_llm(settings),
            Cipher(settings.secret_key, settings.encryption_key),
        )
        logging.getLogger(__name__).info(
            "Ready: embeddings=%s llm=%s collection=%s",
            embedder.name,
            app.state.rag.llm.name,
            store.collection,
        )
        yield
        store.client.close()
        engine.dispose()

    app = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        description="Securely search and chat with your own documents (RAG over PostgreSQL + Qdrant).",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if request.url.path.startswith("/api"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    app.include_router(auth.router)
    app.include_router(documents.router)
    app.include_router(chat.router)

    @app.get("/api/health", response_model=HealthOut, tags=["meta"])
    def health(request: Request, db: Session = Depends(get_db)):
        try:
            db.execute(text("SELECT 1"))
            db_ok = True
        except Exception:
            db_ok = False
        rag: RagService = request.app.state.rag
        vec_ok = rag.store.healthy()
        return HealthOut(
            status="ok" if db_ok and vec_ok else "degraded",
            database=db_ok,
            vector_store=vec_ok,
            embedding_provider=rag.embedder.name,
            llm_provider=rag.llm.name,
        )

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
