"""Application settings, read from environment variables (or a .env file)."""

from __future__ import annotations

import logging
import os
import secrets
from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

log = logging.getLogger(__name__)

DEV_SECRET = "dev-only-change-me-please-0123456789abcdef"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Personal Data Intelligence Vault"
    environment: Literal["dev", "test", "prod"] = "dev"

    # --- Relational database (users, documents, encrypted chunks, chat history)
    database_url: str = "postgresql+psycopg://vault:vault@localhost:5432/vault"

    # --- Vector database (Qdrant). Use QDRANT_URL for a server / Qdrant Cloud,
    # otherwise Qdrant runs embedded on disk at QDRANT_PATH (":memory:" for tests).
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_path: str = "./data/qdrant"
    qdrant_collection: str = "vault_chunks"

    # --- Security
    secret_key: str = DEV_SECRET
    encryption_key: str | None = None  # optional explicit Fernet key; derived from SECRET_KEY otherwise
    access_token_expire_minutes: int = 60
    allow_registration: bool = True
    login_rate_limit: int = 10  # failed attempts per window, per (ip, email)
    login_rate_window_seconds: int = 300

    # --- Ingestion
    max_upload_mb: int = 10
    chunk_size: int = 800
    chunk_overlap: int = 120

    # --- Embeddings: fastembed (local ONNX, free) | openai (any OpenAI-compatible API) | hash (offline, tests)
    embedding_provider: Literal["fastembed", "openai", "hash"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384  # used by the openai and hash providers
    embedding_api_base: str = "https://api.openai.com/v1"
    embedding_api_key: str | None = None

    # --- LLM: auto picks "openai" when LLM_API_KEY is set, else "extractive" (no LLM needed)
    llm_provider: Literal["auto", "openai", "ollama", "extractive"] = "auto"
    llm_api_base: str = "https://api.openai.com/v1"  # e.g. https://api.groq.com/openai/v1
    llm_api_key: str | None = None
    llm_model: str = "gpt-4o-mini"  # e.g. llama-3.1-8b-instant on Groq
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    llm_timeout_seconds: float = 60.0

    # --- Retrieval
    top_k: int = 5
    min_score: float = Field(default=0.0, description="Drop hits below this cosine score")
    history_turns: int = 4

    @field_validator("database_url")
    @classmethod
    def use_psycopg_driver(cls, v: str) -> str:
        # Render / Neon / Heroku hand out postgres:// or postgresql:// URLs.
        for prefix in ("postgres://", "postgresql://"):
            if v.startswith(prefix):
                return "postgresql+psycopg://" + v[len(prefix):]
        return v

    @field_validator("qdrant_url", "qdrant_api_key", "llm_api_key", "embedding_api_key", "encryption_key")
    @classmethod
    def empty_is_none(cls, v: str | None) -> str | None:
        return v or None

    def resolved_llm_provider(self) -> str:
        if self.llm_provider != "auto":
            return self.llm_provider
        return "openai" if self.llm_api_key else "extractive"

    def warn_if_insecure(self) -> None:
        if self.secret_key != DEV_SECRET:
            return
        if os.getenv("SPACE_ID"):
            # Running on a Hugging Face Space without a SECRET_KEY secret: never fall back to the
            # public dev key. A random per-boot key is safe there because a free Space starts from
            # a fresh disk on every restart anyway (sign-ins and demo data reset together).
            self.secret_key = secrets.token_urlsafe(48)
            log.warning("SECRET_KEY not set on this Space; using a random key for this run.")
            return
        if self.environment == "prod":
            raise RuntimeError("SECRET_KEY must be set in production")
        log.warning("Using the development SECRET_KEY. Set SECRET_KEY before deploying.")


@lru_cache
def get_settings() -> Settings:
    return Settings()
