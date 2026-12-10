import pytest
from conftest import make_pdf
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture
def client(store, embedder):
    return TestClient(create_app(store=store, embedder=embedder))


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_upload_list_delete_roundtrip(client):
    pdf = make_pdf(["Some text on page one"])
    r = client.post("/api/documents", files={"file": ("../x.pdf", pdf, "application/pdf")})
    assert r.status_code == 200
    body = r.json()
    assert body["filename"] == "x.pdf" and body["pages"] == 1
    assert [d["doc_id"] for d in client.get("/api/documents").json()] == [body["doc_id"]]
    assert client.delete(f"/api/documents/{body['doc_id']}").status_code == 204
    assert client.delete(f"/api/documents/{body['doc_id']}").status_code == 404


def test_upload_rejects_non_pdf(client):
    r = client.post("/api/documents", files={"file": ("a.pdf", b"MZ not a pdf", "application/pdf")})
    assert r.status_code == 400
