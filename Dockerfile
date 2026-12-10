# syntax=docker/dockerfile:1
# Two stages: build the venv and pre-download the embedding model, then copy only those
# into a clean slim image (no pip cache, no compilers). Runs as non-root uid 1000, which is
# what Hugging Face Spaces expects.

ARG PYTHON_VERSION=3.12

FROM python:${PYTHON_VERSION}-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 FASTEMBED_CACHE_PATH=/opt/models
ARG EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY requirements.txt .
RUN pip install -r requirements.txt
# Bake the embedding model into the image so cold starts need no download.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('${EMBED_MODEL}')"


FROM python:${PYTHON_VERSION}-slim
RUN useradd --create-home --uid 1000 user
ENV PATH=/opt/venv/bin:$PATH \
    FASTEMBED_CACHE_PATH=/opt/models \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    ANONYMIZED_TELEMETRY=False \
    HF_HUB_DISABLE_TELEMETRY=1 \
    PAGEWISE_DATA_DIR=/app/data \
    PAGEWISE_TRUST_PROXY=true
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/models /opt/models
WORKDIR /app
COPY app ./app
COPY static ./static
COPY config.yaml ./
COPY eval/corpus ./eval/corpus
RUN mkdir -p /app/data && chown -R user:user /app/data
USER user

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
  CMD python -c "import os,urllib.request as u; u.urlopen('http://127.0.0.1:%s/health' % os.getenv('PORT','7860'))"
# One worker on purpose: low memory, and the in-memory rate limiter is per-process.
# $PORT is set by Render; Hugging Face Spaces uses the default 7860.
CMD ["sh", "-c", "exec uvicorn app.main:app_factory --factory --host 0.0.0.0 --port ${PORT:-7860}"]
