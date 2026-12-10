"""Groq free-tier backend (OpenAI-compatible streaming API). Key: GROQ_API_KEY."""
from __future__ import annotations

import os

import httpx

from app.llm.base import TIMEOUT, LLMError, LLMProvider, sse_json, stream_lines

URL = "https://api.groq.com/openai/v1/chat/completions"


class GroqProvider(LLMProvider):
    def __init__(self, model="llama-3.1-8b-instant", client=None):
        self.model = model
        self.client = client or httpx.Client(timeout=TIMEOUT)

    def stream(self, prompt, system=""):
        key = os.getenv("GROQ_API_KEY")
        if not key:
            raise LLMError("GROQ_API_KEY is not set (see .env.example).")
        body = {
            "model": self.model,
            "stream": True,
            "temperature": 0.1,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        }
        lines = stream_lines(self.client, URL, body, {"Authorization": f"Bearer {key}"}, "Groq")
        for event in sse_json(lines):
            for choice in event.get("choices", []):  # final usage chunks have no choices
                yield choice.get("delta", {}).get("content") or ""
