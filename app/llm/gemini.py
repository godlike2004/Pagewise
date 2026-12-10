"""Google Gemini free-tier backend. Key: GEMINI_API_KEY (sent in a header, never in the URL)."""
from __future__ import annotations

import os

import httpx

from app.llm.base import TIMEOUT, LLMError, LLMProvider, sse_json, stream_lines

BASE = "https://generativelanguage.googleapis.com/v1beta/models"


class GeminiProvider(LLMProvider):
    def __init__(self, model="gemini-3.5-flash-lite", client=None):
        self.url = f"{BASE}/{model}:streamGenerateContent?alt=sse"
        self.client = client or httpx.Client(timeout=TIMEOUT)

    def stream(self, prompt, system=""):
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise LLMError("GEMINI_API_KEY is not set (see .env.example).")
        body = {
            "system_instruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.1},
        }
        lines = stream_lines(self.client, self.url, body, {"x-goog-api-key": key}, "Gemini")
        for event in sse_json(lines):
            if event.get("promptFeedback", {}).get("blockReason"):
                raise LLMError("Gemini declined to answer this request (safety filter).")
            for cand in event.get("candidates", []):
                for part in cand.get("content", {}).get("parts", []):
                    yield part.get("text", "")
