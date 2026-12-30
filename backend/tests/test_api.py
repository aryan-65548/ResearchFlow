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
