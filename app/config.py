"""Typed settings loaded from config.yaml; secrets come only from the environment / .env."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent


class IngestSettings(BaseModel):
    chunk_size: int = Field(800, ge=100)
    chunk_overlap: int = Field(120, ge=0)
    max_file_mb: int = 10
    max_pages: int = 200
    max_chars: int = 2_000_000  # cap on total extracted text per PDF


class EmbeddingSettings(BaseModel):
    model: str = "sentence-transformers/all-MiniLM-L6-v2"


class StorageSettings(BaseModel):
    data_dir: str = "data/chroma"


class RetrievalSettings(BaseModel):
    top_k: int = Field(5, ge=1, le=20)
    max_distance: float = 0.74# hits farther than this are treated as irrelevant


class LimitSettings(BaseModel):
    rate_per_minute: int = 20   # chat requests per IP per minute
    upload_per_minute: int = 5  # uploads per IP per minute
    daily_cap: int = 500        # total chat requests per UTC day, all users (0 = unlimited)
    trust_proxy: bool = False   # true behind a single reverse proxy (HF Spaces, Render)


class Settings(BaseModel):
    app_name: str = "Pagewise"
    ingest: IngestSettings = IngestSettings()
    embeddings: EmbeddingSettings = EmbeddingSettings()
    storage: StorageSettings = StorageSettings()
    retrieval: RetrievalSettings = RetrievalSettings()
    llm: dict = {}
    limits: LimitSettings = LimitSettings()
    demo_mode: bool = False
    demo_dir: str = "eval/corpus"  # PDFs preloaded (read-only) when demo_mode is on
    debug: bool = False  # log retrieved chunks per question; local diagnosis only (see debug_active)

    @property
    def debug_active(self) -> bool:
        """Debug logging prints question and chunk text, so it never runs in demo mode (the
        public-deployment setting), whatever the flag says."""
        return self.debug and not self.demo_mode

    @property
    def demo_path(self) -> Path:
        p = Path(self.demo_dir)
        return p if p.is_absolute() else ROOT / p

    @property
    def data_path(self) -> Path:
        p = Path(self.storage.data_dir)
        return p if p.is_absolute() else ROOT / p


def _apply_env_overrides(raw: dict) -> dict:
    """Deployment knobs that platforms set as env vars, so config.yaml needs no editing."""
    env = os.environ
    if v := env.get("PAGEWISE_DEMO_MODE"):
        raw["demo_mode"] = v.strip().lower() in ("1", "true", "yes", "on")
    if v := env.get("PAGEWISE_DEBUG"):
        raw["debug"] = v.strip().lower() in ("1", "true", "yes", "on")
    if v := env.get("PAGEWISE_LLM_PROVIDER"):
        raw.setdefault("llm", {})["provider"] = v
    if v := env.get("PAGEWISE_GEMINI_MODEL"):
        raw.setdefault("llm", {}).setdefault("gemini", {})["model"] = v
    if v := env.get("PAGEWISE_OLLAMA_HOST"):
        raw.setdefault("llm", {}).setdefault("ollama", {})["host"] = v
    if v := env.get("PAGEWISE_DATA_DIR"):
        raw.setdefault("storage", {})["data_dir"] = v
    if v := env.get("PAGEWISE_TRUST_PROXY"):
        raw.setdefault("limits", {})["trust_proxy"] = v.strip().lower() in ("1", "true", "yes", "on")
    return raw


@lru_cache
def get_settings() -> Settings:
    load_dotenv(ROOT / ".env")
    path = Path(os.getenv("PAGEWISE_CONFIG", ROOT / "config.yaml"))
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    s = Settings(**_apply_env_overrides(raw))
    if s.ingest.chunk_overlap >= s.ingest.chunk_size:
        raise ValueError("ingest.chunk_overlap must be smaller than ingest.chunk_size")
    return s
