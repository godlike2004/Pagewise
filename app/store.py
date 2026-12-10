"""ChromaDB persistence: one collection, cosine similarity, metadata per chunk."""
from __future__ import annotations

import os

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")  # privacy by default: no usage pings

import chromadb  # noqa: E402

from app.models import Chunk, DocumentInfo, Hit


class VectorStore:
    def __init__(self, path: str):
        self._client = chromadb.PersistentClient(path=str(path))
        self._col = self._client.get_or_create_collection(
            "pagewise", metadata={"hnsw:space": "cosine"}
        )

    def has_document(self, doc_id: str) -> bool:
        return bool(self._col.get(where={"doc_id": doc_id}, limit=1)["ids"])

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        self._col.add(
            ids=[c.chunk_id for c in chunks],
            embeddings=vectors,
            documents=[c.text for c in chunks],
            metadatas=[
                {"doc_id": c.doc_id, "filename": c.filename, "page": c.page} for c in chunks
            ],
        )

    def query(self, vector: list[float], k: int, doc_ids: list[str] | None = None) -> list[Hit]:
        where = {"doc_id": {"$in": doc_ids}} if doc_ids else None
        count = self._col.count()
        if count == 0:
            return []
        res = self._col.query(
            query_embeddings=[vector],
            n_results=min(k, count),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for cid, text, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0],
            strict=True,
        ):
            chunk = Chunk(chunk_id=cid, doc_id=meta["doc_id"], filename=meta["filename"],
                          page=meta["page"], text=text)
            hits.append(Hit(chunk=chunk, distance=dist))
        return hits

    def list_documents(self) -> list[DocumentInfo]:
        metas = self._col.get(include=["metadatas"])["metadatas"]
        docs: dict[str, dict] = {}
        for m in metas:
            d = docs.setdefault(
                m["doc_id"], {"filename": m["filename"], "pages": set(), "chunks": 0}
            )
            d["pages"].add(m["page"])
            d["chunks"] += 1
        return [
            DocumentInfo(doc_id=k, filename=v["filename"], pages=len(v["pages"]), chunks=v["chunks"])
            for k, v in sorted(docs.items(), key=lambda kv: kv[1]["filename"])
        ]

    def delete_document(self, doc_id: str) -> bool:
        existed = self.has_document(doc_id)
        if existed:
            self._col.delete(where={"doc_id": doc_id})
        return existed
