import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture
def client(store, embedder):
    return TestClient(create_app(store=store, embedder=embedder))


def test_index_and_assets_are_served(client):
    page = client.get("/")
    assert page.status_code == 200 and "Pagewise" in page.text
    assert client.get("/app.js").status_code == 200
    assert client.get("/style.css").status_code == 200


def test_public_config_exposes_no_secrets(client):
    cfg = client.get("/api/config").json()
    assert set(cfg) == {"app_name", "demo_mode", "max_file_mb"}


def test_api_routes_not_shadowed_by_static(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/api/documents").json() == []


def test_frontend_never_uses_innerhtml():
    """Document text is untrusted: the UI must only render it via textContent."""
    from app.config import ROOT

    assert "innerHTML" not in (ROOT / "static" / "app.js").read_text(encoding="utf-8")
