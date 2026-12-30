"""Needs a Postgres with pgvector. TEST_DATABASE_URL must name a database ending in _test: it is wiped."""
import os
import threading

import fitz
import pytest

URL = os.environ["TEST_DATABASE_URL"]
assert URL.rsplit("/", 1)[-1].endswith("_test"), "refusing to wipe a database not named *_test"
os.environ["DATABASE_URL"] = URL

from fastapi.testclient import TestClient  # noqa: E402

from backend import worker  # noqa: E402
from backend.db import migrate, pool  # noqa: E402
from backend.main import app  # noqa: E402

PASSWORD = "correct horse battery"


class FakeEmbedder:
    def embed_texts(self, texts):
        return [[float(len(t))] + [0.0] * 383 for t in texts]


class BrokenEmbedder:
    def embed_texts(self, texts):
        raise RuntimeError("secret internal detail")


def make_pdf(*pages, **save_options) -> bytes:
    doc = fitz.open()
    for text in pages:
        doc.new_page().insert_text((72, 72), text)
    return doc.tobytes(**save_options)


PDF = make_pdf("Attention is all you need.", "", "Results on page three.")


def sql(query, *args):
    with pool.connection() as conn:
        cur = conn.execute(query, args)
        return cur.fetchall() if cur.description else None


@pytest.fixture(scope="module")
def server():
    with TestClient(app, base_url="https://testserver"):
        yield


@pytest.fixture
def new_user(server):
    sql("TRUNCATE users CASCADE")

    def make(email):
        client = TestClient(app, base_url="https://testserver")
        assert client.post("/auth/register", json={"email": email, "password": PASSWORD}).status_code == 201
        return client
    return make


@pytest.fixture
def alice(new_user):
    return new_user("alice@example.com")


def upload(client, data=PDF, filename="paper.pdf"):
    return client.post("/papers", params={"filename": filename}, content=data)


def test_session_lifecycle(alice):
    assert alice.get("/auth/me").json()["email"] == "alice@example.com"
    old = alice.cookies["session"]
    assert alice.post("/auth/logout").status_code == 204
    assert alice.get("/auth/me").status_code == 401
    alice.cookies["session"] = old
    assert alice.get("/auth/me").status_code == 401, "logout must revoke the session on the server"
    alice.cookies.clear()

    bad = alice.post("/auth/login", json={"email": "alice@example.com", "password": "wrong password"})
    unknown = alice.post("/auth/login", json={"email": "nobody@example.com", "password": PASSWORD})
    assert (bad.status_code, bad.json()) == (unknown.status_code, unknown.json()) == (401, bad.json())
    ok = alice.post("/auth/login", json={"email": "Alice@Example.com", "password": PASSWORD})
    assert ok.status_code == 200
    cookie = ok.headers["set-cookie"].lower()
    assert "httponly" in cookie and "secure" in cookie and "samesite=lax" in cookie


def test_expired_session_is_rejected(alice):
    sql("UPDATE sessions SET expires_at = now() - interval '1 second'")
    assert alice.get("/auth/me").status_code == 401


def test_duplicate_and_invalid_registration(alice):
    def register(email, password=PASSWORD):
        return alice.post("/auth/register", json={"email": email, "password": password}).status_code
    assert register("ALICE@example.com") == 409
    assert register("not-an-email") == 422
    assert register("nul\x00@example.com") == 422
    assert register("bob@example.com", "short") == 422


def test_papers_are_private(alice, new_user):
    bob = new_user("bob@example.com")
    paper = upload(alice).json()["id"]
    for call in (bob.get, bob.delete):
        assert call(f"/papers/{paper}").status_code == 404
    assert bob.get(f"/papers/{paper}/file").status_code == 404
    assert bob.get("/papers").json() == []
    assert upload(bob).json()["id"] != paper, "the same file gives each user their own paper"
    assert alice.get(f"/papers/{paper}/file").content == PDF

    anonymous = TestClient(app, base_url="https://testserver")
    assert upload(anonymous).status_code == 401
    assert anonymous.get("/papers").status_code == 401
    assert anonymous.get(f"/papers/{paper}/file").status_code == 401


def test_ingestion_keeps_page_numbers(alice):
    paper = upload(alice).json()
    assert paper["status"] == "queued"
    assert worker.run_once(FakeEmbedder())
    assert not worker.run_once(FakeEmbedder())
    done = alice.get(f"/papers/{paper['id']}").json()
    assert (done["status"], done["page_count"]) == ("ready", 3)
    assert sql("SELECT page, text FROM chunks ORDER BY ordinal") == [
        {"page": 1, "text": "Attention is all you need."},
        {"page": 3, "text": "Results on page three."},
    ]


def test_same_upload_twice_creates_no_duplicates(alice):
    first = upload(alice).json()
    worker.run_once(FakeEmbedder())
    again = upload(alice, filename="renamed.pdf").json()
    assert (again["id"], again["status"]) == (first["id"], "ready")
    assert not worker.run_once(FakeEmbedder())
    assert len(alice.get("/papers").json()) == 1
    assert sql("SELECT count(*) AS n FROM chunks")[0]["n"] == 2


def test_delete_removes_everything(alice):
    paper = upload(alice).json()["id"]
    worker.run_once(FakeEmbedder())
    assert alice.delete(f"/papers/{paper}").status_code == 204
    for table in ("papers", "paper_files", "chunks"):
        assert sql(f"SELECT count(*) AS n FROM {table}")[0]["n"] == 0


def test_upload_limits(alice, monkeypatch):
    assert upload(alice, b"<html>").status_code == 415
    assert upload(alice, filename="nul\x00.pdf").status_code == 422
    monkeypatch.setattr("backend.papers.MAX_PDF_BYTES", 100)
    assert upload(alice).status_code == 413
    assert alice.get("/papers").json() == []


@pytest.mark.parametrize("data, message", [
    (make_pdf(""), "scanned"),
    (b"%PDF-1.7 garbage", "damaged"),
    (make_pdf("x", encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="pw", owner_pw="pw"), "password"),
    (make_pdf(*["x"] * 501), "501 pages"),
])
def test_unusable_pdf_fails_with_a_reason(alice, data, message):
    paper = upload(alice, data).json()["id"]
    worker.run_once(FakeEmbedder())
    result = alice.get(f"/papers/{paper}").json()
    assert result["status"] == "failed" and message in result["error"]


def test_crash_retries_then_fails_then_reupload_restarts(alice):
    paper = upload(alice).json()["id"]
    for _ in range(worker.MAX_ATTEMPTS):
        assert worker.run_once(BrokenEmbedder())
        assert not worker.run_once(BrokenEmbedder()), "a retry must wait"
        sql("UPDATE papers SET run_after = now()")
    result = alice.get(f"/papers/{paper}").json()
    assert result["status"] == "failed" and "secret" not in result["error"]
    assert not worker.run_once(FakeEmbedder())

    assert upload(alice).json()["status"] == "queued"
    worker.run_once(FakeEmbedder())
    assert alice.get(f"/papers/{paper}").json()["status"] == "ready"


def test_worker_that_lost_its_claim_cannot_write(alice):
    upload(alice)
    slow = worker.claim()
    assert worker.claim() is None
    sql("UPDATE papers SET run_after = now()")
    current = worker.claim()
    worker.process(slow, FakeEmbedder())
    worker._fail(slow, "late", retry=False)
    assert sql("SELECT status FROM papers") == [{"status": "processing"}]
    worker.process(current, FakeEmbedder())
    assert sql("SELECT status FROM papers") == [{"status": "ready"}]


def test_paper_that_keeps_killing_workers_is_given_up(alice):
    upload(alice)
    for _ in range(worker.MAX_ATTEMPTS):
        assert worker.claim()
        sql("UPDATE papers SET run_after = now()")
    assert worker.claim() is None
    assert sql("SELECT status FROM papers") == [{"status": "failed"}]


def test_concurrent_workers_never_share_a_paper(alice):
    for i in range(6):
        upload(alice, make_pdf(f"paper {i}"))
    claimed = []
    threads = [threading.Thread(target=lambda: claimed.append(worker.claim())) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    ids = [job["id"] for job in claimed if job]
    assert len(ids) == len(set(ids)) == 6


def test_migrations_can_run_again(server):
    migrate()
