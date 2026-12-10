"""Local Ollama backend (default): free and private."""
from __future__ import annotations

import json

import httpx

from app.llm.base import TIMEOUT, LLMError, LLMProvider, stream_lines


class OllamaProvider(LLMProvider):
    def __init__(self, model="llama3.1:8b", host="http://localhost:11434", client=None):
        self.model = model
        self.url = host.rstrip("/") + "/api/chat"
        self.client = client or httpx.Client(timeout=TIMEOUT)

    def stream(self, prompt, system=""):
        body = {
            "model": self.model,
            "stream": True,
            "options": {"temperature": 0.1},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        }
        for line in stream_lines(self.client, self.url, body, who="Ollama"):
            if not line:
                continue
            obj = json.loads(line)
            if "error" in obj:  # Ollama can fail mid-stream while still answering HTTP 200
                raise LLMError(f"Ollama error: {str(obj['error'])[:200]}")
            yield obj.get("message", {}).get("content", "")
