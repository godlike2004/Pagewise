"""Debug mode: logs retrieved chunks (rank, page, score) per question. Off by default, and never
active in demo mode, because it prints questions and document text."""
import logging

import pytest
from conftest import FakeLLM, KeywordEmbedder, make_pdf
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.main import create_app
from app.retrieve import Retriever


def debug_lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == "pagewise.debug"]


@pytest.fixture
def indexed(store):
    pages = ["The office days are Tuesday and Thursday.", "Totally unrelated gardening advice about roses."]
    app = create_app(store=store, embedder=KeywordEmbedder(), llm=FakeLLM(), settings=Settings())
    client = TestClient(app)
    client.post("/api/documents", files={"file": ("h.pdf", make_pdf(pages), "application/pdf")})
    return store


def test_debug_is_off_by_default():
    assert Settings().debug is False and Settings().debug_active is False
    assert get_settings().debug is False  # and the shipped config.yaml keeps it off


def test_retriever_logs_rank_page_distance_and_cutoff_verdict(indexed, caplog):
    caplog.set_level(logging.INFO)
    r = Retriever(indexed, KeywordEmbedder(), top_k=5, max_distance=0.74, debug=True)
    r.retrieve("office days Tuesday")
    lines = "\n".join(debug_lines(caplog))
    assert "question='office days Tuesday'" in lines
    assert "#1" in lines and "p.1" in lines and "distance=" in lines and "keep" in lines
    assert "DROPPED (beyond cutoff)" in lines  # the unrelated page is shown with its verdict


def test_retriever_logs_nothing_without_debug(indexed, caplog):
    caplog.set_level(logging.DEBUG)
    Retriever(indexed, KeywordEmbedder(), top_k=5, max_distance=0.74).retrieve("office days Tuesday")
    assert debug_lines(caplog) == []


def test_chat_endpoint_logs_only_when_debug_setting_is_on(indexed, caplog):
    caplog.set_level(logging.INFO)

    def ask(settings):
        caplog.clear()
        app = create_app(store=indexed, embedder=KeywordEmbedder(), llm=FakeLLM(), settings=settings)
        TestClient(app).post("/api/chat", json={"question": "office days Tuesday"})
        return debug_lines(caplog)

    assert ask(Settings(debug=False)) == []
    assert any("p.1" in line for line in ask(Settings(debug=True)))


def test_debug_is_forced_off_in_demo_mode(indexed, caplog):
    caplog.set_level(logging.INFO)
    s = Settings(debug=True, demo_mode=True)
    assert s.debug_active is False
    app = create_app(store=indexed, embedder=KeywordEmbedder(), llm=FakeLLM(), settings=s)
    TestClient(app).post("/api/chat", json={"question": "office days Tuesday"})  # no `with`: no preload
    assert debug_lines(caplog) == []
    assert any("ignored because demo_mode" in r.getMessage() for r in caplog.records)


def test_enabling_debug_warns_loudly(store, caplog):
    caplog.set_level(logging.WARNING)
    create_app(store=store, embedder=KeywordEmbedder(), llm=FakeLLM(), settings=Settings(debug=True))
    assert any("DEBUG MODE ON" in r.getMessage() for r in caplog.records)


def test_env_flag_enables_debug(monkeypatch):
    from app.config import _apply_env_overrides

    monkeypatch.setenv("PAGEWISE_DEBUG", "1")
    assert _apply_env_overrides({})["debug"] is True
    monkeypatch.setenv("PAGEWISE_DEBUG", "no")
    assert _apply_env_overrides({})["debug"] is False
