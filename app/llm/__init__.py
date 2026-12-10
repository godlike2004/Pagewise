"""Provider registry. To add a backend: subclass LLMProvider, add it to PROVIDERS."""
from __future__ import annotations

from app.llm.base import LLMError, LLMProvider
from app.llm.gemini import GeminiProvider
from app.llm.groq import GroqProvider
from app.llm.ollama import OllamaProvider

PROVIDERS: dict[str, type[LLMProvider]] = {
    "ollama": OllamaProvider,
    "groq": GroqProvider,
    "gemini": GeminiProvider,
}


def get_provider(llm_cfg: dict) -> LLMProvider:
    """Build the provider named by `llm.provider`, passing its sub-section as kwargs."""
    name = llm_cfg.get("provider", "ollama")
    if name not in PROVIDERS:
        raise ValueError(f"Unknown llm.provider '{name}'. Choose from: {', '.join(PROVIDERS)}")
    return PROVIDERS[name](**(llm_cfg.get(name) or {}))


__all__ = ["LLMError", "LLMProvider", "get_provider", "PROVIDERS"]
