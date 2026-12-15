FROM python:3.12-slim

# Defaults run a self-contained demo (SQLite + embedded Qdrant on the container disk).
# docker-compose.yml and render.yaml override DATABASE_URL / QDRANT_URL with PostgreSQL and a Qdrant server.

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/models \
    PORT=8000 \
    DATABASE_URL=sqlite:////app/data/vault.db \
    QDRANT_PATH=/app/data/qdrant

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

# Bake the default embedding model into the image so cold starts need no download.
ARG PRELOAD_EMBEDDINGS=true
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
RUN if [ "$PRELOAD_EMBEDDINGS" = "true" ]; then \
      python -c "from fastembed import TextEmbedding; TextEmbedding('${EMBEDDING_MODEL}')"; \
    fi

COPY app ./app
RUN useradd --create-home --uid 1000 vault && mkdir -p /app/data && chown -R vault:vault /app /models
USER vault

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
  CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/api/health')" || exit 1
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
