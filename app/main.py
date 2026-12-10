"""FastAPI entrypoint: documents API, streaming chat, rate limiting, demo mode, health."""
from __future__ import annotations

import json
import logging
import threading
from contextlib import asynccontextmanager
from functools import lru_cache

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.config import ROOT, Settings, get_settings
from app.demo import preload_demo_docs
from app.embeddings import Embedder, FastEmbedder
from app.ingest import IngestError, ingest_pdf
from app.limits import RateLimited, RateLimiter, client_ip
from app.llm import LLMError, LLMProvider, get_provider
from app.models import ChatRequest, DocumentInfo
from app.retrieve import NOT_FOUND, SYSTEM_PROMPT, Retriever, build_prompt, cited_sources
from app.store import VectorStore

# Logs carry ids and counts only: never document text, questions, answers or API keys.
log = logging.getLogger("pagewise")


@lru_cache
def get_store() -> VectorStore:
    path = get_settings().data_path
    path.mkdir(parents=True, exist_ok=True)
    return VectorStore(str(path))


@lru_cache
def get_embedder() -> Embedder:
    return FastEmbedder(get_settings().embeddings.model)


@lru_cache
def get_llm() -> LLMProvider:
    return get_provider(get_settings().llm)


def sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


SECURITY_HEADERS = {"X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer"}
# The UI loads only its own files. (No frame-ancestors rule: HF Spaces embeds apps in an iframe.)
CSP = "default-src 'self'"
API_DOC_PATHS = {"/docs", "/redoc", "/docs/oauth2-redirect"}


def create_app(
    store: VectorStore | None = None,
    embedder: Embedder | None = None,
    llm: LLMProvider | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    """App factory: tests inject a temp store, a fake embedder, a fake LLM and settings."""
    settings = settings or get_settings()

    def _store() -> VectorStore:
        return store or get_store()

    def _embed() -> Embedder:
        return embedder or get_embedder()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if settings.demo_mode:
            await run_in_threadpool(preload_demo_docs, settings, _embed(), _store())
        yield

    if settings.debug_active:
        log.warning("DEBUG MODE ON: questions and chunk text will be logged. Never use in production.")
    elif settings.debug:
        log.warning("debug=true ignored because demo_mode is on (it would log visitors' questions)")

    if llm is None:
        get_llm()  # fail at startup on a bad `llm.provider`, not on the first question

    app = FastAPI(title=settings.app_name, lifespan=lifespan)
    ingest_lock = threading.Lock()  # one ingest at a time: bounds CPU/RAM, avoids duplicate-add races

    lim = settings.limits
    limiters = {
        ("POST", "/api/chat"): RateLimiter(lim.rate_per_minute, lim.daily_cap),
        ("POST", "/api/documents"): RateLimiter(lim.upload_per_minute),
    }

    @app.middleware("http")
    async def guard(request: Request, call_next):
        """Rate-limit the expensive endpoints before the request body is read; add headers."""
        limiter = limiters.get((request.method, request.url.path))
        response = None
        if limiter:
            peer = request.client.host if request.client else None
            try:
                limiter.check(client_ip(request.headers, peer, lim.trust_proxy))
            except RateLimited as exc:
                response = JSONResponse(
                    {"detail": str(exc)}, status_code=429, headers={"Retry-After": str(exc.retry_after)}
                )
        if response is None and request.method == "POST" and request.url.path == "/api/documents":
            declared = request.headers.get("content-length", "0")
            if not declared.isdigit():
                response = JSONResponse({"detail": "Invalid Content-Length."}, status_code=400)
            elif int(declared) > (settings.ingest.max_file_mb + 1) * 1024 * 1024:  # +1 MB multipart overhead
                response = JSONResponse({"detail": "File too large."}, status_code=413)
        response = response or await call_next(request)
        # Swagger/ReDoc load scripts from a CDN, so the strict CSP would blank them out.
        if request.url.path not in API_DOC_PATHS:
            response.headers.setdefault("Content-Security-Policy", CSP)
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        return response

    @app.get("/api/config")
    def public_config():
        """Only what the UI needs; never secrets."""
        return {
            "app_name": settings.app_name,
            "demo_mode": settings.demo_mode,
            "max_file_mb": settings.ingest.max_file_mb,
        }

    @app.post("/api/chat")
    def chat(req: ChatRequest):
        """Server-Sent Events: `sources` once, many `token`s, then `done` (or `error`)."""
        r = settings.retrieval
        hits = Retriever(
            _store(), _embed(), r.top_k, r.max_distance, debug=settings.debug_active
        ).retrieve(req.question, req.doc_ids)

        log.info("chat: %d relevant chunks", len(hits))  # counts only, never the question

        def events():
            # Event order: token*, sources, done. Sources come last because only the ones the
            # finished answer actually cites are shown (none at all for a not-found answer).
            if not hits:  # nothing relevant: skip the LLM entirely (saves quota, can't hallucinate)
                yield sse("token", NOT_FOUND)
                yield sse("sources", [])
                yield sse("done", {})
                return
            try:
                provider = llm or get_llm()
                pieces: list[str] = []
                for piece in provider.stream(build_prompt(req.question, hits), SYSTEM_PROMPT):
                    if piece:
                        pieces.append(piece)
                        yield sse("token", piece)
                if not pieces:  # e.g. a provider safety filter returned nothing
                    yield sse("error", "The model returned an empty answer. Please try again.")
                else:
                    shown = cited_sources("".join(pieces), hits)
                    yield sse("sources", [s.model_dump() for s in shown])
                    yield sse("done", {})
            except LLMError as exc:
                yield sse("error", str(exc))
            except Exception:  # never leak internals or document text
                log.exception("llm stream failed")  # traceback only; no prompt is attached
                yield sse("error", "The language model failed unexpectedly.")

        return StreamingResponse(
            events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "demo_mode": settings.demo_mode,
            "provider": settings.llm.get("provider", "ollama"),
        }

    @app.post("/api/documents", response_model=DocumentInfo)
    async def upload(file: UploadFile = File(...)):
        if settings.demo_mode:
            raise HTTPException(403, "Uploads are disabled in demo mode.")
        limit = settings.ingest.max_file_mb * 1024 * 1024
        data = await file.read(limit + 1)  # never buffer more than limit+1 bytes

        def work() -> DocumentInfo:
            with ingest_lock:
                return ingest_pdf(data, file.filename or "", settings.ingest, _embed(), _store())

        try:
            # Parsing + embedding is slow and CPU-bound: keep it off the event loop so /health
            # and in-flight chat streams stay responsive during an upload.
            info = await run_in_threadpool(work)
            log.info("ingested doc %s: %d pages, %d chunks", info.doc_id, info.pages, info.chunks)
            return info
        except IngestError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/documents", response_model=list[DocumentInfo])
    def list_documents():
        return _store().list_documents()

    @app.delete("/api/documents/{doc_id}", status_code=204)
    def delete_document(doc_id: str):
        if settings.demo_mode:
            raise HTTPException(403, "Deleting is disabled in demo mode.")
        if not _store().delete_document(doc_id):
            raise HTTPException(404, "Document not found.")

    static = ROOT / "static"
    if static.exists():
        app.mount("/", StaticFiles(directory=static, html=True), name="static")
    return app


def app_factory() -> FastAPI:
    """Run with: uvicorn app.main:app_factory --factory"""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return create_app()
