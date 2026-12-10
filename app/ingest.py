"""PDF -> per-page text -> overlapping chunks -> embeddings -> vector store."""
from __future__ import annotations

import hashlib
import io
import re

from pypdf import PdfReader

from app.config import IngestSettings
from app.embeddings import Embedder
from app.models import Chunk, DocumentInfo
from app.store import VectorStore


class IngestError(ValueError):
    """Raised for user-correctable problems (bad file, too big, empty...)."""


def sanitize_filename(name: str) -> str:
    """Strip any path, keep a conservative character set, force a .pdf suffix."""
    base = re.split(r"[\\/]", name or "")[-1]
    base = re.sub(r"[^A-Za-z0-9._ -]", "_", base).strip(" .")[:100] or "document"
    return base if base.lower().endswith(".pdf") else base + ".pdf"


def extract_pages(
    data: bytes, max_pages: int, max_chars: int = 2_000_000
) -> list[tuple[int, str]]:
    """Return [(page_number, text)] (1-based), skipping pages with no text.

    `max_chars` bounds total extracted text so a small, highly compressed PDF cannot expand
    into gigabytes of text (a "decompression bomb") and exhaust memory or embedding time.
    """
    if not data.startswith(b"%PDF-"):
        raise IngestError("Only PDF files are accepted.")
    pages: list[tuple[int, str]] = []
    total = 0
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise IngestError("Encrypted PDFs are not supported.")
        if len(reader.pages) > max_pages:
            raise IngestError(f"PDF has more than {max_pages} pages.")
        for number, page in enumerate(reader.pages, 1):
            text = (page.extract_text() or "").strip()
            total += len(text)
            if total > max_chars:
                raise IngestError("PDF contains too much text to index.")
            if text:
                pages.append((number, re.sub(r"[ \t]+", " ", text)))
    except IngestError:
        raise
    except Exception as exc:  # malformed PDFs make pypdf raise many types, not just PyPdfError
        raise IngestError("Could not read this PDF (corrupt or unsupported).") from exc
    if not pages:
        raise IngestError("No extractable text found (scanned PDFs need OCR, not supported).")
    return pages


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Greedy windows of ~`size` chars, cut at whitespace, sharing `overlap` chars."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    text = text.strip()
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(" ", start + size // 2, end)  # avoid splitting mid-word
            end = cut if cut != -1 else end
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def build_chunks(
    doc_id: str, filename: str, pages: list[tuple[int, str]], cfg: IngestSettings
) -> list[Chunk]:
    """Chunk page by page so every chunk keeps an exact page number."""
    out: list[Chunk] = []
    for page_no, text in pages:
        for i, piece in enumerate(chunk_text(text, cfg.chunk_size, cfg.chunk_overlap)):
            out.append(
                Chunk(
                    chunk_id=f"{doc_id}-p{page_no}-c{i}",
                    doc_id=doc_id,
                    filename=filename,
                    page=page_no,
                    text=piece,
                )
            )
    return out


def ingest_pdf(
    data: bytes, filename: str, cfg: IngestSettings, embedder: Embedder, store: VectorStore
) -> DocumentInfo:
    if len(data) > cfg.max_file_mb * 1024 * 1024:
        raise IngestError(f"File exceeds {cfg.max_file_mb} MB.")
    filename = sanitize_filename(filename)
    doc_id = hashlib.sha256(data).hexdigest()[:16]  # same content => same id (idempotent)
    if store.has_document(doc_id):  # already indexed (so already validated): skip all the work
        return next(d for d in store.list_documents() if d.doc_id == doc_id)
    pages = extract_pages(data, cfg.max_pages, cfg.max_chars)
    chunks = build_chunks(doc_id, filename, pages, cfg)
    store.add(chunks, embedder.embed([c.text for c in chunks]))
    return DocumentInfo(doc_id=doc_id, filename=filename, pages=len(pages), chunks=len(chunks))
