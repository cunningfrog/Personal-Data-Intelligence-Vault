"""Create a demo account and upload the sample documents through the public API.

Usage:  python -m scripts.seed_demo --url http://localhost:8000 --email demo@example.com --password demo-pass-123
"""

from __future__ import annotations

import argparse
from pathlib import Path

import httpx

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--email", default="demo@example.com")
    p.add_argument("--password", default="demo-pass-123")
    a = p.parse_args()

    with httpx.Client(base_url=a.url, timeout=120) as c:
        r = c.post("/api/auth/register", json={"email": a.email, "password": a.password})
        if r.status_code not in (201, 409):
            r.raise_for_status()
        token = c.post("/api/auth/login", data={"username": a.email, "password": a.password}).json()[
            "access_token"
        ]
        headers = {"Authorization": f"Bearer {token}"}
        for path in sorted(SAMPLES.iterdir()):
            if path.suffix not in {".md", ".txt", ".pdf", ".docx"}:
                continue
            r = c.post("/api/documents", headers=headers, files={"file": (path.name, path.read_bytes())})
            status = "indexed" if r.status_code == 201 else r.json().get("detail")
            print(f"{path.name}: {status}")
        q = "When is my insurance renewal due and how much is the premium?"
        ans = c.post("/api/chat", headers=headers, json={"question": q}).json()
        print(f"\nQ: {q}\nA: {ans['answer']}\n(provider: {ans['provider']})")


if __name__ == "__main__":
    main()
