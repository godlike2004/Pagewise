"""The one interface every LLM backend implements, plus shared HTTP streaming helpers."""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Iterator

import httpx

TIMEOUT = httpx.Timeout(120.0, connect=5.0)  # local models can be slow to load


class LLMError(RuntimeError):
    """Provider failure with a message that is safe to show to the user (never contains keys)."""


class LLMProvider(ABC):
    @abstractmethod
    def stream(self, prompt: str, system: str = "") -> Iterator[str]:
        """Yield the answer as text fragments as the model produces them."""


def stream_lines(
    client: httpx.Client, url: str, body: dict, headers: dict | None = None, who: str = "LLM"
) -> Iterator[str]:
    """POST `body` and yield response lines, turning transport/HTTP failures into LLMError."""
    try:
        with client.stream("POST", url, json=body, headers=headers) as resp:
            if resp.status_code != 200:
                resp.read()
                raise LLMError(f"{who} returned HTTP {resp.status_code}: {resp.text[:200]}")
            yield from resp.iter_lines()
    except httpx.ConnectError as exc:
        raise LLMError(f"Cannot reach {who}. Is it running / reachable?") from exc
    except httpx.TimeoutException as exc:
        raise LLMError(f"{who} timed out.") from exc
    except httpx.TransportError as exc:  # connection dropped mid-stream, protocol errors...
        raise LLMError(f"Lost the connection to {who}.") from exc


def sse_json(lines: Iterator[str]) -> Iterator[dict]:
    """Decode Server-Sent-Events `data: {...}` lines into dicts."""
    for line in lines:
        if line.startswith("data:"):
            payload = line[5:].strip()
            if payload and payload != "[DONE]":
                yield json.loads(payload)
