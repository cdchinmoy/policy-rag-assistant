"""Tests for duplicate handling when files are uploaded or ingested.

Run:  env/bin/python -m pytest test_duplicates.py -v

Every test uses its own temporary documents and index folders (pytest's tmp_path),
so your real docs/ and chroma_db/ are never touched.

Rules being tested (see app.py upload()):
  same name + same content  ->  200 "unchanged"
  same name + new content   ->  200 "replaced"
  new name  + known content ->  409 Conflict, nothing saved
  new name  + new content   ->  200 "indexed"
"""
import pytest
from fastapi.testclient import TestClient

import app
import rag

FAQ = open("docs/faq.md", "rb").read()           # 8 chunks
FEES = open("docs/fees-and-payments.md", "rb").read()


# Purpose: point rag.py at empty temporary folders for each test and return an API client.
# Example:
#   input:  (pytest passes tmp_path, e.g. /tmp/pytest-1/test_x0)
#   output: TestClient for app.py; rag.DOCS_DIR = .../docs, rag.DB_DIR = .../db
@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(rag, "DOCS_DIR", tmp_path / "docs")
    monkeypatch.setattr(rag, "DB_DIR", str(tmp_path / "db"))
    return TestClient(app.app)


# Purpose: upload files through the API, like Swagger or curl would.
# Example:
#   input:  upload(client, ("faq.md", b"..."))
#   output: the HTTP response; response.json() -> [{"file": "faq.md", "status": "indexed", ...}]
def upload(client, *files):
    return client.post("/upload", files=[("files", (name, data, "application/octet-stream"))
                                         for name, data in files])


def test_new_file_is_indexed(client):
    r = upload(client, ("faq.md", FAQ))
    assert r.status_code == 200
    assert r.json()[0]["status"] == "indexed"
    assert rag.get_collection().count() == 8


def test_same_file_again_is_unchanged(client):
    upload(client, ("faq.md", FAQ))
    for _ in range(3):
        r = upload(client, ("faq.md", FAQ))
        assert r.json()[0] == {"file": "faq.md", "status": "unchanged", "chunks": 8, "warning": None}
    assert rag.get_collection().count() == 8


def test_same_name_new_content_is_replaced(client):
    upload(client, ("faq.md", FAQ))
    r = upload(client, ("faq.md", b"# Parking\nParking now costs 50 rupees."))
    assert r.json()[0]["status"] == "replaced"
    assert rag.get_collection().count() == 1                   # old 8 chunks are gone
    assert "50 rupees" in rag.retrieve("parking", k=1)[0][0]


def test_same_content_new_name_is_rejected(client):
    upload(client, ("faq.md", FAQ))
    r = upload(client, ("faq-copy.md", FAQ))
    assert r.status_code == 409
    assert "already indexed as faq.md" in r.json()["detail"]
    assert rag.get_collection().count() == 8                   # nothing added
    assert not (rag.DOCS_DIR / "faq-copy.md").exists()         # nothing saved


def test_two_identical_files_in_one_request_are_rejected(client):
    r = upload(client, ("faq.md", FAQ), ("faq-copy.md", FAQ))
    assert r.status_code == 409
    assert rag.get_collection().count() == 0                   # neither was saved
    assert not (rag.DOCS_DIR / "faq.md").exists()


def test_replacing_with_content_of_another_file_is_rejected(client):
    upload(client, ("faq.md", FAQ), ("fees.md", FEES))
    r = upload(client, ("faq.md", FEES))                       # faq.md would become a copy of fees.md
    assert r.status_code == 409
    assert rag.chunk_count("faq.md") == 8                      # faq.md is untouched


def test_damaged_replacement_keeps_the_old_version(client):
    upload(client, ("notes.pdf", open("restaurant_docs/copper-lantern-policy-manual.pdf", "rb").read()))
    before = rag.chunk_count("notes.pdf")
    r = upload(client, ("notes.pdf", b"not really a pdf"))
    assert r.status_code == 400
    assert rag.chunk_count("notes.pdf") == before              # old chunks still there
    assert (rag.DOCS_DIR / "notes.pdf").read_bytes().startswith(b"%PDF")   # old file put back


def test_documents_lists_fingerprints(client):
    upload(client, ("faq.md", FAQ))
    docs = client.get("/documents").json()
    assert docs == [{"file": "faq.md", "chunks": 8, "sha256": rag.content_hash(FAQ)[:12]}]


def test_ingest_skips_identical_copies(client, capsys):
    rag.DOCS_DIR.mkdir(parents=True)
    (rag.DOCS_DIR / "faq.md").write_bytes(FAQ)
    (rag.DOCS_DIR / "faq-copy.md").write_bytes(FAQ)
    rag.ingest()
    out = capsys.readouterr().out
    assert "Skipped faq.md: same content as faq-copy.md" in out   # sorted: faq-copy.md comes first
    assert "Indexed 8 chunks from 1 files." in out
    assert rag.get_collection().count() == 8
