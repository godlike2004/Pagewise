# Deployment

Pagewise ships as one Docker image. Three ways to run it, from private to public:

| Where | LLM | Mode | Cost |
|---|---|---|---|
| Your machine (`docker compose`) | Ollama (local, private) | normal (uploads on) | free |
| Hugging Face Spaces | Groq or Gemini free tier | **demo mode** | free |
| Render | Groq or Gemini free tier | **demo mode** | free |

A public instance should always run in **demo mode**: uploads and deletes are disabled, five bundled
sample PDFs are preloaded, and rate limits protect your free-tier LLM quota.

## Environment variables

Set these on the platform instead of editing `config.yaml`.

| Variable | Example | Purpose |
|---|---|---|
| `PAGEWISE_DEMO_MODE` | `true` | Disable uploads/deletes, preload `demo_dir` PDFs |
| `PAGEWISE_LLM_PROVIDER` | `groq` | `ollama`, `groq` or `gemini` |
| `GROQ_API_KEY` / `GEMINI_API_KEY` | (secret) | Provider key. **Secret**, never a plain variable |
| `PAGEWISE_TRUST_PROXY` | `true` | Use the proxy's client IP for rate limiting (already `true` in the image) |
| `PAGEWISE_OLLAMA_HOST` | `http://ollama:11434` | Where Ollama is reachable |
| `PAGEWISE_DATA_DIR` | `/app/data` | Vector store location |

Limits live in `config.yaml` under `limits:` (`rate_per_minute`, `upload_per_minute`, `daily_cap`).
**Set `daily_cap` below your provider's free quota** (Groq and Gemini change their free limits
over time, so check their current docs).

> **Only enable `PAGEWISE_TRUST_PROXY` behind a reverse proxy** that appends the real client
> address to `X-Forwarded-For` (HF Spaces and Render both do). On a bare server it would let
> clients forge their IP and dodge the rate limit.

## Local Docker (Ollama)

```bash
cp .env.example .env
docker compose up --build            # http://localhost:8000
```

This talks to the Ollama already running on your host (`host.docker.internal`). To run Ollama
in a container as well:

```bash
export PAGEWISE_OLLAMA_HOST=http://ollama:11434
docker compose --profile ollama up --build
docker compose exec ollama ollama pull llama3.1:8b
```

Data persists in the `pagewise-data` volume.

## Hugging Face Spaces (recommended for the public demo)

1. Get a free Groq key at <https://console.groq.com> (or a Gemini key at <https://aistudio.google.com>).
2. Create a new Space at <https://huggingface.co/new-space>: **SDK: Docker**, hardware: CPU basic (free).
3. In the Space's **Settings → Variables and secrets** add:
   - Secret `GROQ_API_KEY`
   - Variables `PAGEWISE_DEMO_MODE=true` and `PAGEWISE_LLM_PROVIDER=groq`
4. Spaces reads its config from YAML front matter at the top of `README.md` **in the Space repo**.
   Add this block there (keep your GitHub README without it if you prefer):

   ```yaml
   ---
   title: Pagewise
   emoji: 📄
   colorFrom: blue
   colorTo: indigo
   sdk: docker
   app_port: 7860
   pinned: false
   ---
   ```
5. Push the code to the Space:

   ```bash
   git remote add space https://huggingface.co/spaces/<your-user>/pagewise
   git push space main
   ```

The first build downloads dependencies and bakes the embedding model into the image (a few
minutes). Free Spaces sleep when idle and wake on the next visit; startup re-indexes the sample
PDFs in a few seconds because the model is already in the image.

## Render

1. Push the repo to GitHub.
2. In Render: **New → Blueprint**, select the repo. `render.yaml` configures a free Docker web
   service in demo mode with Groq and `/health` as the health check.
3. When prompted, enter `GROQ_API_KEY`.

Render's free instances have 512 MB of RAM and spin down after inactivity (the first request
afterwards is slow). The app used roughly 270 MB resident in a local measurement (Windows, demo
mode, after answering questions), so it should fit, but measure on the actual platform. If it
runs out of memory, use Hugging Face Spaces instead.

## Keeping memory low

- One uvicorn worker (the rate limiter is in-process, so more workers would multiply the limits).
- Embeddings use fastembed (ONNX), not PyTorch: no multi-GB image.
- `top_k`, `chunk_size` and `max_pages` in `config.yaml` bound per-request work.

## Operational notes

- Logs contain ids and counts only, never document text, questions, answers or API keys.
- `GET /health` returns `{"status": "ok", "demo_mode": ..., "provider": ...}`; it does not call the LLM.
- Free-tier disks are ephemeral. Demo mode doesn't care (it re-indexes at boot); for a private
  non-demo deployment, mount a persistent volume at `/app/data`.
