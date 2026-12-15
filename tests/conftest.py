"""Test fixtures. Uses an in-memory Qdrant, the offline hash embedder and the extractive
answerer, so the suite needs no network or API keys. Set TEST_DATABASE_URL to run against
PostgreSQL (CI does); otherwise a temporary SQLite file is used."""

from __future__ import annotations

import io
import os

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.db import Base
from app.main import create_app

LEASE = """Residential Lease Agreement.
The tenant is Harsh Pandey and the landlord is Meera Iyer.
The monthly rent is 18,000 rupees, due on the 5th day of every month.
The security deposit is 54,000 rupees and is refundable within 30 days of move-out.
The lease starts on 1 July 2026 and ends on 30 June 2027.
Pets are not allowed without written permission from the landlord.

Maintenance. The landlord pays for structural repairs. The tenant pays for electricity and internet.
Either party may terminate the lease with two months written notice."""

INTERNSHIP = """Internship Completion Report.
During the internship at Labmentix the intern built a TensorFlow image classifier.
The final model reached 91 percent validation accuracy after data augmentation.
The model was deployed behind a FastAPI endpoint inside a Docker container.
The mentor for the internship was Dr. Rao, who reviewed the work every Friday."""

SECRET_NOTE = """Private medical note. Blood group is O positive. Allergic to penicillin.
Annual health check-up is scheduled with Dr. Kapoor in March."""


def make_pdf(pages: list[str]) -> bytes:
    """Build a tiny valid PDF with one text line per page (no extra dependencies)."""
    objs: list[bytes] = []
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(len(pages)))
    objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
    font_id = 3 + 2 * len(pages)
    for i, text in enumerate(pages):
        safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode()
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {4 + 2 * i} 0 R "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> >>".encode()
        )
        objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for n, body in enumerate(objs, start=1):
        offsets.append(out.tell())
        out.write(f"{n} 0 obj\n".encode() + body + b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets:
        out.write(f"{off:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode())
    return out.getvalue()


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        environment="test",
        database_url=os.getenv("TEST_DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}"),
        qdrant_path=":memory:",
        secret_key="test-secret-key-that-is-long-enough-123456",
        embedding_provider="hash",
        llm_provider="extractive",
        chunk_size=300,
        chunk_overlap=60,
        max_upload_mb=1,
        login_rate_limit=3,
    )


@pytest.fixture
def app(settings):
    application = create_app(settings)
    with TestClient(application) as client:
        application.state.client = client
        yield application
        Base.metadata.drop_all(application.state.engine)


@pytest.fixture
def client(app) -> TestClient:
    return app.state.client


def register_and_login(client: TestClient, email: str, password: str = "s3cret-pass") -> dict:
    r = client.post("/api/auth/register", json={"email": email, "password": password})
    assert r.status_code == 201, r.text
    r = client.post("/api/auth/login", data={"username": email, "password": password})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def upload(client: TestClient, headers: dict, name: str, content: bytes | str, ctype="text/plain"):
    if isinstance(content, str):
        content = content.encode()
    return client.post("/api/documents", headers=headers, files={"file": (name, content, ctype)})


@pytest.fixture
def alice(client):
    return register_and_login(client, "alice@example.com")


@pytest.fixture
def bob(client):
    return register_and_login(client, "bob@example.com")
