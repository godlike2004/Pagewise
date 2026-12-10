"""Local embedding model (fastembed / ONNX: no torch, no API key). Loaded lazily."""
from __future__ import annotations

import threading
from typing import Protocol


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class FastEmbedder:
    def __init__(self, model_name: str):
        self._name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:  # requests run in threads: load the model exactly once
            if self._model is None:  # first call downloads the ~90 MB model once
                from fastembed import TextEmbedding

                self._model = TextEmbedding(model_name=self._name)
        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        model = self._model or self._load()
        return [v.tolist() for v in model.embed(texts)]
