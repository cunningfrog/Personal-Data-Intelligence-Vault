"""End-to-end API tests: auth, upload, search, chat, isolation between users, deletion."""

import uuid

from sqlalchemy import select

from app.models import Chunk, Message
from tests.conftest import INTERNSHIP, LEASE, SECRET_NOTE, make_pdf, register_and_login, upload


# ------------------------------------------------------------------ auth
def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["database"] and body["vector_store"]
    assert body["llm_provider"] == "extractive"


def test_ui_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Personal Data Intelligence Vault" in r.text
    assert r.headers["x-frame-options"] == "DENY"


def test_register_login_me(client):
    headers = register_and_login(client, "Carol@Example.com")
    r = client.get("/api/auth/me", headers=headers)
    assert r.status_code == 200 and r.json()["email"] == "carol@example.com"
    assert "password" not in r.text


def test_duplicate_and_weak_registration(client, alice):
    r = client.post("/api/auth/register", json={"email": "alice@example.com", "password": "an0ther-pass"})
    assert r.status_code == 409
    r = client.post("/api/auth/register", json={"email": "x@example.com", "password": "short"})
    assert r.status_code == 422
    r = client.post("/api/auth/register", json={"email": "x@example.com", "password": "onlyletters"})
    assert r.status_code == 422


def test_login_errors_do_not_reveal_accounts_and_are_rate_limited(client, alice):
    unknown = client.post("/api/auth/login", data={"username": "nobody@example.com", "password": "whatever1"})
    wrong = client.post("/api/auth/login", data={"username": "alice@example.com", "password": "whatever1"})
    assert unknown.status_code == wrong.status_code == 401
    assert unknown.json() == wrong.json()
    # limit is 3 failures per window in the test settings
    client.post("/api/auth/login", data={"username": "alice@example.com", "password": "whatever1"})
    client.post("/api/auth/login", data={"username": "alice@example.com", "password": "whatever1"})
    blocked = client.post("/api/auth/login", data={"username": "alice@example.com", "password": "s3cret-pass"})
    assert blocked.status_code == 429


def test_endpoints_require_auth(client):
    for method, path in [
        ("get", "/api/documents"),
        ("post", "/api/search"),
        ("post", "/api/chat"),
        ("get", "/api/conversations"),
    ]:
        assert getattr(client, method)(path).status_code == 401
    bad = {"Authorization": "Bearer not-a-real-token"}
    assert client.get("/api/documents", headers=bad).status_code == 401


# ------------------------------------------------------------------ documents
def test_upload_list_get_delete(client, alice):
    r = upload(client, alice, "lease.txt", LEASE)
    assert r.status_code == 201, r.text
    doc = r.json()
    assert doc["num_chunks"] >= 2 and doc["filename"] == "lease.txt"

    listed = client.get("/api/documents", headers=alice).json()
    assert [d["id"] for d in listed] == [doc["id"]]
    assert client.get(f"/api/documents/{doc['id']}", headers=alice).status_code == 200

    rag = client.app.state.rag
    assert rag.store.count() == doc["num_chunks"]
    assert client.delete(f"/api/documents/{doc['id']}", headers=alice).status_code == 204
    assert client.get("/api/documents", headers=alice).json() == []
    assert rag.store.count() == 0  # vectors removed too


def test_upload_pdf_keeps_pages(client, alice):
    pdf = make_pdf(["The warranty covers two years of repairs.", "Returns are accepted within 10 days."])
    r = upload(client, alice, "policy.pdf", pdf, "application/pdf")
    assert r.status_code == 201 and r.json()["num_pages"] == 2
    hits = client.post("/api/search", headers=alice, json={"query": "returns accepted days"}).json()
    assert hits[0]["page"] == 2


def test_upload_validation(client, alice):
    assert upload(client, alice, "virus.exe", b"MZ...").status_code == 415
    assert upload(client, alice, "empty.txt", b"").status_code == 422
    assert upload(client, alice, "big.txt", b"a " * (1024 * 1024)).status_code == 413
    assert upload(client, alice, "lease.txt", LEASE).status_code == 201
    dup = upload(client, alice, "lease-copy.txt", LEASE)
    assert dup.status_code == 409


def test_text_is_encrypted_at_rest_and_not_in_vector_store(client, alice):
    upload(client, alice, "medical.txt", SECRET_NOTE)
    with client.app.state.session_factory() as db:
        blobs = [c.text_encrypted for c in db.scalars(select(Chunk)).all()]
    assert blobs and all(b"penicillin" not in bytes(b) for b in blobs)

    store = client.app.state.rag.store
    points, _ = store.client.scroll(store.collection, with_payload=True, limit=100)
    assert points and all(set(p.payload) == {"user_id", "document_id"} for p in points)


# ------------------------------------------------------------------ search & chat
def test_search_ranks_relevant_document_first(client, alice):
    upload(client, alice, "lease.txt", LEASE)
    upload(client, alice, "internship.txt", INTERNSHIP)
    hits = client.post("/api/search", headers=alice, json={"query": "validation accuracy of the model"}).json()
    assert hits and hits[0]["filename"] == "internship.txt"
    hits = client.post("/api/search", headers=alice, json={"query": "security deposit refundable"}).json()
    assert hits[0]["filename"] == "lease.txt"


def test_search_can_be_scoped_to_documents(client, alice):
    lease = upload(client, alice, "lease.txt", LEASE).json()
    upload(client, alice, "internship.txt", INTERNSHIP)
    hits = client.post(
        "/api/search", headers=alice, json={"query": "model accuracy", "document_ids": [lease["id"]]}
    ).json()
    assert hits and {h["filename"] for h in hits} == {"lease.txt"}


def test_chat_answers_with_citations_and_keeps_history(client, alice):
    upload(client, alice, "lease.txt", LEASE)
    upload(client, alice, "internship.txt", INTERNSHIP)
    r = client.post("/api/chat", headers=alice, json={"question": "What is the monthly rent?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert "18,000" in body["answer"]
    assert body["citations"] and body["citations"][0]["filename"] == "lease.txt"
    assert f"[{body['citations'][0]['number']}]" in body["answer"]
    assert body["provider"] == "extractive"

    cid = body["conversation_id"]
    r2 = client.post(
        "/api/chat", headers=alice, json={"question": "Who was the mentor?", "conversation_id": cid}
    )
    assert "Rao" in r2.json()["answer"] and r2.json()["conversation_id"] == cid

    convs = client.get("/api/conversations", headers=alice).json()
    assert [c["id"] for c in convs] == [cid]
    detail = client.get(f"/api/conversations/{cid}", headers=alice).json()
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant", "user", "assistant"]
    assert detail["messages"][1]["citations"][0]["filename"] == "lease.txt"

    with client.app.state.session_factory() as db:
        stored = [bytes(m.content_encrypted) for m in db.scalars(select(Message)).all()]
    assert all(b"rent" not in s for s in stored)  # chat history encrypted too


def test_chat_without_documents_says_not_found(client, alice):
    r = client.post("/api/chat", headers=alice, json={"question": "What is my blood group?"})
    assert r.status_code == 200
    assert "couldn't find" in r.json()["answer"] and r.json()["citations"] == []


def test_llm_failure_falls_back_to_extractive(client, alice):
    class Broken:
        name = "openai:broken"

        def generate(self, *a, **k):
            raise ConnectionError("provider down")

    client.app.state.rag.llm = Broken()
    upload(client, alice, "lease.txt", LEASE)
    body = client.post("/api/chat", headers=alice, json={"question": "When does the lease end?"}).json()
    assert body["provider"] == "extractive" and body["warnings"]
    assert "30 June 2027" in body["answer"]


# ------------------------------------------------------------------ isolation (the "secure" part)
def test_users_cannot_see_each_others_documents(client, alice, bob):
    secret = upload(client, alice, "medical.txt", SECRET_NOTE).json()
    upload(client, bob, "lease.txt", LEASE)

    # listing / fetching / deleting another user's document
    assert [d["filename"] for d in client.get("/api/documents", headers=bob).json()] == ["lease.txt"]
    assert client.get(f"/api/documents/{secret['id']}", headers=bob).status_code == 404
    assert client.delete(f"/api/documents/{secret['id']}", headers=bob).status_code == 404

    # semantic search and chat never surface Alice's chunks for Bob, even when asked directly
    hits = client.post("/api/search", headers=bob, json={"query": "allergic to penicillin blood group"}).json()
    assert all(h["filename"] != "medical.txt" for h in hits)
    hits = client.post(
        "/api/search", headers=bob, json={"query": "penicillin", "document_ids": [secret["id"]]}
    ).json()
    assert hits == []
    chat = client.post("/api/chat", headers=bob, json={"question": "What is the blood group and allergy?"}).json()
    assert "penicillin" not in chat["answer"].lower()
    assert all(c["filename"] != "medical.txt" for c in chat["citations"])

    # Alice still gets her own answer
    mine = client.post("/api/chat", headers=alice, json={"question": "What am I allergic to?"}).json()
    assert "penicillin" in mine["answer"].lower()


def test_users_cannot_read_each_others_conversations(client, alice, bob):
    upload(client, alice, "lease.txt", LEASE)
    cid = client.post("/api/chat", headers=alice, json={"question": "rent?"}).json()["conversation_id"]
    assert client.get(f"/api/conversations/{cid}", headers=bob).status_code == 404
    r = client.post("/api/chat", headers=bob, json={"question": "continue", "conversation_id": cid})
    assert r.status_code == 404
    assert client.get("/api/conversations", headers=bob).json() == []
    assert client.get(f"/api/conversations/{uuid.uuid4()}", headers=alice).status_code == 404


def test_delete_account_removes_everything(client, alice, bob):
    upload(client, alice, "lease.txt", LEASE)
    upload(client, bob, "internship.txt", INTERNSHIP)
    client.post("/api/chat", headers=alice, json={"question": "rent?"})
    store = client.app.state.rag.store
    before = store.count()
    assert client.delete("/api/auth/me", headers=alice).status_code == 204
    assert client.get("/api/documents", headers=alice).status_code == 401
    assert store.count() < before
    assert client.get("/api/documents", headers=bob).json()[0]["filename"] == "internship.txt"
    with client.app.state.session_factory() as db:
        assert db.scalars(select(Message)).all() == []
