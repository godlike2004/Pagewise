import json

import httpx
import pytest

from app.llm import LLMError, get_provider
from app.llm.gemini import GeminiProvider
from app.llm.groq import GroqProvider
from app.llm.ollama import OllamaProvider


def client_for(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_ollama_streams_json_lines():
    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        lines = [{"message": {"content": "He"}}, {"message": {"content": "llo"}}, {"done": True}]
        return httpx.Response(200, content="\n".join(json.dumps(x) for x in lines))

    p = OllamaProvider(client=client_for(handler))
    assert "".join(p.stream("hi", "be nice")) == "Hello"
    assert seen["body"]["messages"][0] == {"role": "system", "content": "be nice"}
    assert seen["body"]["stream"] is True


def test_ollama_unreachable_gives_friendly_error():
    def handler(req):
        raise httpx.ConnectError("boom")

    with pytest.raises(LLMError, match="Cannot reach Ollama"):
        list(OllamaProvider(client=client_for(handler)).stream("hi"))


def test_groq_sse_and_key_header(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "secret-key")
    seen = {}

    def handler(req):
        seen["auth"] = req.headers["authorization"]
        chunks = ['{"choices":[{"delta":{"content":"A"}}]}', '{"choices":[{"delta":{}}]}', "[DONE]"]
        body = "".join(f"data: {c}\n\n" for c in chunks)
        return httpx.Response(200, content=body)

    assert "".join(GroqProvider(client=client_for(handler)).stream("q")) == "A"
    assert seen["auth"] == "Bearer secret-key"


def test_gemini_sse_key_in_header_not_url(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "secret-key")
    seen = {}

    def handler(req):
        seen["url"], seen["key"] = str(req.url), req.headers["x-goog-api-key"]
        ev = {"candidates": [{"content": {"parts": [{"text": "Hi"}]}}]}
        return httpx.Response(200, content=f"data: {json.dumps(ev)}\n\n")

    assert "".join(GeminiProvider(client=client_for(handler)).stream("q")) == "Hi"
    assert "secret-key" not in seen["url"] and seen["key"] == "secret-key"


@pytest.mark.parametrize("cls,var", [(GroqProvider, "GROQ_API_KEY"), (GeminiProvider, "GEMINI_API_KEY")])
def test_missing_key_is_reported_without_network(monkeypatch, cls, var):
    monkeypatch.delenv(var, raising=False)
    with pytest.raises(LLMError, match=var):
        list(cls().stream("q"))


def test_http_error_surfaces():
    p = OllamaProvider(client=client_for(lambda r: httpx.Response(404, text="model not found")))
    with pytest.raises(LLMError, match="404"):
        list(p.stream("q"))


def test_factory_selects_provider_and_rejects_unknown():
    assert isinstance(get_provider({"provider": "ollama", "ollama": {"model": "x"}}), OllamaProvider)
    assert isinstance(get_provider({"provider": "groq"}), GroqProvider)
    with pytest.raises(ValueError):
        get_provider({"provider": "nope"})
