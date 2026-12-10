from pathlib import Path

from conftest import FakeLLM, KeywordEmbedder, make_pdf
from fastapi.testclient import TestClient

from app.config import Settings
from app.demo import preload_demo_docs
from app.main import create_app

CORPUS = Path(__file__).parent.parent / "eval" / "corpus"


def demo_settings(**kw):
    return Settings(demo_mode=True, demo_dir=str(CORPUS), **kw)


def test_preload_indexes_sample_pdfs_and_is_idempotent(store):
    n = preload_demo_docs(demo_settings(), KeywordEmbedder(), store)
    assert n == 5
    names = {d.filename for d in store.list_documents()}
    assert names == {"orbit_labs_handbook.pdf", "solar_system_guide.pdf", "sourdough_basics.pdf",
                     "meeting_notes.pdf", "northwind_handbook.pdf"}
    before = sum(d.chunks for d in store.list_documents())
    preload_demo_docs(demo_settings(), KeywordEmbedder(), store)
    assert sum(d.chunks for d in store.list_documents()) == before  # no duplicates


def test_demo_app_preloads_on_startup_and_blocks_writes(store):
    app = create_app(store=store, embedder=KeywordEmbedder(), llm=FakeLLM(), settings=demo_settings())
    with TestClient(app) as client:  # `with` runs the startup preload
        docs = client.get("/api/documents").json()
        assert len(docs) == 5
        assert client.get("/api/config").json()["demo_mode"] is True

        pdf = make_pdf(["sneaky upload"])
        up = client.post("/api/documents", files={"file": ("x.pdf", pdf, "application/pdf")})
        assert up.status_code == 403
        assert client.delete(f"/api/documents/{docs[0]['doc_id']}").status_code == 403
        assert len(client.get("/api/documents").json()) == 5  # untouched

        r = client.post("/api/chat", json={"question": "What is the tallest volcano in the solar system?"})
        assert r.status_code == 200 and "solar_system_guide.pdf" in r.text


def test_missing_demo_dir_does_not_crash(store, tmp_path):
    s = Settings(demo_mode=True, demo_dir=str(tmp_path / "nope"))
    assert preload_demo_docs(s, KeywordEmbedder(), store) == 0
