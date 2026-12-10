"""Demo mode: preload bundled PDFs so a public instance has content but accepts no uploads."""
from __future__ import annotations

import logging

from app.config import Settings
from app.embeddings import Embedder
from app.ingest import IngestError, ingest_pdf
from app.store import VectorStore

log = logging.getLogger("pagewise.demo")


def preload_demo_docs(settings: Settings, embedder: Embedder, store: VectorStore) -> int:
    """Ingest every PDF in `demo_dir`. Idempotent: content already indexed is skipped."""
    count = 0
    for pdf in sorted(settings.demo_path.glob("*.pdf")):
        try:
            ingest_pdf(pdf.read_bytes(), pdf.name, settings.ingest, embedder, store)
            count += 1
        except IngestError as exc:
            log.warning("skipping demo file %s: %s", pdf.name, exc)
    log.info("demo documents ready: %d", count)
    return count
