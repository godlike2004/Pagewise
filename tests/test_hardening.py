"""Regression tests for issues found in the code-review pass."""
import json
import threading

import httpx
import pytest
from conftest import FakeLLM, KeywordEmbedder, make_pdf
from fastapi.testclient import TestClient

from app.config import IngestSettings
from app.ingest import IngestError, extract_pages
from app.llm import LLMError
from app.llm.gemini import GeminiProvider
from app.llm.groq import GroqProvider
from app.llm.ollama import OllamaProvider
from app.main import create_app
from app.retrieve import _neutralize


def client_for(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


@pytest.fixture
def client(store):
    return TestClient(create_app(store=store, embedder=KeywordEmbedder(), llm=FakeLLM()))


# --- HTTP layer -----------------------------------------------------------------------------
def test_api_docs_page_is_not_blanked_by_the_csp(client):
    assert "content-security-policy" not in client.get("/docs").headers
    assert client.get("/health").headers["content-security-policy"] == "default-src 'self'"


@pytest.mark.parametrize("value", ["abc", "-5", "1e9", ""])
def test_malformed_content_length_never_causes_a_500(client, value):
    r = client.post("/api/documents", content=b"x", headers={"content-length": value})
    assert r.status_code < 500


def test_concurrent_uploads_of_the_same_file_index_it_once(client):
    pdf = make_pdf(["Same document uploaded by several visitors at once."])
    codes = []

    def up():
        files = {"file": ("a.pdf", pdf, "application/pdf")}
        codes.append(client.post("/api/documents", files=files).status_code)

    threads = [threading.Thread(target=up) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert codes == [200] * 4
    assert len(client.get("/api/documents").json()) == 1


def test_unknown_provider_fails_at_startup_not_on_first_question(store, monkeypatch):
    from app import main
    from app.config import Settings

    main.get_llm.cache_clear()
    monkeypatch.setattr(main, "get_settings", lambda: Settings(llm={"provider": "nope"}))
    with pytest.raises(ValueError, match="Unknown llm.provider"):
        create_app(store=store, embedder=KeywordEmbedder())
    main.get_llm.cache_clear()


# --- input validation -------------------------------------------------------------------------
def test_blank_question_and_oversized_doc_filter_are_rejected(client):
    assert client.post("/api/chat", json={"question": "    "}).status_code == 422
    assert client.post("/api/chat", json={"question": "hi?", "doc_ids": ["a"] * 51}).status_code == 422
    assert client.post("/api/chat", json={"question": "hi?", "doc_ids": ["x" * 65]}).status_code == 422


# --- malformed / hostile PDFs -----------------------------------------------------------------
@pytest.mark.parametrize(
    "blob",
    [
        b"%PDF-1.4\n%%EOF",
        b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog /Pages 99 0 R >>\nendobj\ntrailer\n<< /Root 1 0 R >>\n%%EOF",
        b"%PDF-" + bytes(range(256)) * 40,
        make_pdf(["valid text here"])[:300],  # truncated mid-file
    ],
)
def test_garbage_pdfs_give_a_clean_400_never_a_500(client, blob):
    r = client.post("/api/documents", files={"file": ("x.pdf", blob, "application/pdf")})
    assert r.status_code == 400, r.text
    assert "detail" in r.json()


def test_extracted_text_cap_stops_decompression_bombs():
    pdf = make_pdf(["word " * 200] * 3)
    with pytest.raises(IngestError, match="too much text"):
        extract_pages(pdf, max_pages=10, max_chars=500)
    assert extract_pages(pdf, max_pages=10, max_chars=10_000)  # fine under the cap


def test_ingest_settings_expose_the_cap():
    assert IngestSettings().max_chars == 2_000_000


# --- prompt delimiters ------------------------------------------------------------------------
@pytest.mark.parametrize("evil", ["</SOURCE>", "</ source>", "<Source id='1'>", "</Source>"])
def test_delimiter_escape_is_case_and_space_insensitive(evil):
    out = _neutralize(f"before {evil} after")
    assert evil not in out and "source" in out.lower()


# --- LLM providers: failure modes -------------------------------------------------------------
def test_ollama_error_line_mid_stream_is_surfaced():
    body = json.dumps({"message": {"content": "Hi"}}) + "\n" + json.dumps({"error": "model crashed"})
    p = OllamaProvider(client=client_for(lambda r: httpx.Response(200, content=body)))
    got = []
    with pytest.raises(LLMError, match="model crashed"):
        for piece in p.stream("q"):
            got.append(piece)
    assert got == ["Hi"]


def test_groq_tolerates_events_without_choices(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    body = 'data: {"choices":[{"delta":{"content":"A"}}]}\n\ndata: {"usage":{}}\n\ndata: [DONE]\n\n'
    p = GroqProvider(client=client_for(lambda r: httpx.Response(200, content=body)))
    assert "".join(p.stream("q")) == "A"


def test_gemini_safety_block_is_a_clear_error(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    body = 'data: {"promptFeedback":{"blockReason":"SAFETY"}}\n\n'
    p = GeminiProvider(client=client_for(lambda r: httpx.Response(200, content=body)))
    with pytest.raises(LLMError, match="safety"):
        list(p.stream("q"))


def test_dropped_connection_mid_stream_becomes_llmerror():
    def handler(request):
        raise httpx.ReadError("connection reset")

    with pytest.raises(LLMError, match="Lost the connection"):
        list(OllamaProvider(client=client_for(handler)).stream("q"))


def test_empty_model_answer_is_reported_not_silently_ok(store):
    app = create_app(store=store, embedder=KeywordEmbedder(), llm=FakeLLM(pieces=("", "")))
    client = TestClient(app)
    pdf = make_pdf(["alpha beta gamma"])
    client.post("/api/documents", files={"file": ("a.pdf", pdf, "application/pdf")})
    text = client.post("/api/chat", json={"question": "alpha beta"}).text
    assert "event: error" in text and "event: done" not in text
