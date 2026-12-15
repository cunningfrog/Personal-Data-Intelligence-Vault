"""Pluggable embedding providers.

* fastembed – BAAI/bge-small-en-v1.5 via ONNX Runtime, runs on CPU, no API key (default)
* openai    – any OpenAI-compatible /embeddings endpoint
* hash      – deterministic feature hashing; no downloads, used in tests/offline demos
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import httpx
import numpy as np

from app.config import Settings

_TOKEN = re.compile(r"[a-z0-9]+")


def _l2(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class HashEmbedder:
    """Signed feature hashing of word unigrams + bigrams (a lexical baseline, not semantic)."""

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.name = f"hash-{dim}"

    def _vec(self, text: str) -> np.ndarray:
        tokens = _TOKEN.findall(text.lower())
        feats = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        v = np.zeros(self.dim, dtype=np.float32)
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _l2(np.stack([self._vec(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class FastEmbedEmbedder:
    def __init__(self, model: str):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model)
        self.name = f"fastembed-{model}"
        self.dim = int(next(iter(self._model.embed(["dimension probe"]))).shape[0])

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _l2(np.array(list(self._model.passage_embed(texts)), dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        return _l2(np.array(list(self._model.query_embed(text)), dtype=np.float32))[0]


class OpenAIEmbedder:
    def __init__(self, base_url: str, api_key: str | None, model: str, dim: int, timeout: float = 60):
        self._url = base_url.rstrip("/") + "/embeddings"
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._model = model
        self.dim = dim
        self.name = f"openai-{model}"
        self._timeout = timeout

    def _call(self, texts: list[str]) -> np.ndarray:
        out: list[list[float]] = []
        for i in range(0, len(texts), 96):
            r = httpx.post(
                self._url,
                headers=self._headers,
                json={"model": self._model, "input": texts[i : i + 96]},
                timeout=self._timeout,
            )
            r.raise_for_status()
            data = sorted(r.json()["data"], key=lambda d: d["index"])
            out.extend(d["embedding"] for d in data)
        arr = np.array(out, dtype=np.float32)
        if arr.shape[1] != self.dim:
            raise ValueError(f"Embedding dim {arr.shape[1]} != EMBEDDING_DIM {self.dim}")
        return _l2(arr)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._call(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._call([text])[0]


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "hash":
        return HashEmbedder(settings.embedding_dim)
    if settings.embedding_provider == "openai":
        return OpenAIEmbedder(
            settings.embedding_api_base,
            settings.embedding_api_key,
            settings.embedding_model,
            settings.embedding_dim,
        )
    return FastEmbedEmbedder(settings.embedding_model)
