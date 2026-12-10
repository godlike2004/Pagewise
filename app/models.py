"""Pydantic schemas shared by the API and the pipeline."""
from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, Field, field_validator


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    filename: str
    page: int
    text: str


class Hit(BaseModel):
    chunk: Chunk
    distance: float  # cosine distance: 0 = identical, lower is closer


class Source(BaseModel):
    """A citation shown to the user. `ns` lists every [n] marker that points at this page."""

    n: int
    ns: list[int]
    filename: str
    page: int
    chunk_id: str
    snippet: str
    distance: float


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    doc_ids: list[Annotated[str, Field(max_length=64)]] | None = Field(None, max_length=50)

    @field_validator("question")
    @classmethod
    def not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("question must not be blank")
        return v


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    pages: int
    chunks: int
