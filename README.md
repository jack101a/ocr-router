# OCR Router v4.0

Universal, API-first OCR gateway: a lightweight FastAPI server bound strictly
to `127.0.0.1:8787` supporting single- and multi-image extraction (up to 6
images per call).

- **Default local engine:** **Indra OCR** (`threads=1`, pinned to 1 CPU core)
  — fast unified Hindi + English OCR with layout/Markdown & auto-orientation.
- **On-demand fallback local engines:** **RapidOCR PP-OCRv5** (`local_en` &
  `local` Devanagari) — stay completely unloaded (`0 MB`) unless explicitly
  requested or Indra fails/is unavailable.
- **Single-worker RAM guarantee:** Local OCR runs inside **at most one isolated
  OS subprocess** at a time (never stacks engines). When swapping or unloading,
  the old worker exits first so the Linux kernel reclaims 100% of its RAM.
- **Warm-hours schedule (IST):** Keeps the active worker warm **10:00 AM – 8:00 PM IST**;
  outside those hours it spawns on-demand and stops after **30 minutes** (`1800s`)
  of inactivity.
- **Cloud providers (optional):** Gemini, Gemma, NVIDIA NIM, Mistral, OpenRouter.

API reference: [`docs/OCR_GATEWAY.md`](docs/OCR_GATEWAY.md).

## Repository Layout

```text
pyproject.toml              Package metadata & `ocr-router` console entrypoint
requirements.txt            Pinned runtime + optional local engine dependencies
ruff.toml / .editorconfig   Lint & formatting baseline
docs/OCR_GATEWAY.md         REST API documentation
src/ocr_router/
  server.py                 FastAPI app, routing, SQLite, auth, admin API
  security.py               Fernet enc:v1: key encryption & SSRF URL guard
  engines/
    worker.py               Isolated 1-CPU subprocess worker (Indra / Paddle)
    registry.py             Single-worker lease, swap, warm-hours & idle TTL
  vision/
    triage.py               Quality analysis, auto-orient, deskew, QR/barcode
    spatial.py              0..1000 boxes, reading order, entities, merge modes
  static/admin/
    index.html              Admin dashboard UI (strict CSP, anti-CSRF)
    app.js                  Admin dashboard logic
scripts/
  sandbox_runner.py         bubblewrap least-privilege launcher
  bootstrap_tunnel.sh       Cloudflare quick tunnel bootstrap
  hold_tunnel.sh            Tunnel keepalive loop
  stop.sh                   Stop server + tunnel cleanly
tests/                      Unit & integration test suites
benchmarks/                 Local OCR benchmarks
```

## Setup

```bash
python3 -m venv venv
venv/bin/pip install -r requirements.txt
venv/bin/pip install --no-deps -e .
cp .env.example .env   # fill in real secrets; chmod 600 .env
```

## Running

```bash
# Direct (development)
PYTHONPATH=src venv/bin/python -m ocr_router.server

# Sandboxed (preferred on VPS, requires bubblewrap)
venv/bin/python scripts/sandbox_runner.py server
venv/bin/python scripts/sandbox_runner.py tunnel
./scripts/stop.sh
```

## Testing & Verification

```bash
curl http://127.0.0.1:8787/health
PYTHONPATH=src venv/bin/python -m unittest tests/test_engine_registry.py
ruff check .
```

## Docker & Permanent Cloudflare Tunnel

Indra OCR weights are **baked directly into the Docker image** (`/opt/hf-cache`) so cold starts are instant and pulling a newer image refreshes models cleanly (no named-volume shadowing). Persistent state (`router.db`) lives in the `ocr_data` named volume, and temporary uploads (`.spool/`) use a capped `tmpfs`.

```bash
# Build & run (no host ports exposed by default)
cp .env.example .env   # fill in secrets
docker compose up -d --build

# Enable permanent Cloudflare Named Tunnel sidecar
# Add CLOUDFLARE_TUNNEL_TOKEN=... to .env, pointing hostname -> http://ocr-router:8787
docker compose --profile tunnel up -d
```

- **Weekly auto-updated images:** `.github/workflows/docker.yml` rebuilds and publishes `ghcr.io/jack101a/ocr-router:latest` every Sunday (`02:00 UTC` / `07:30 IST`). Update on your VPS with:
  ```bash
  docker compose pull && docker compose up -d
  ```
- **Optional PP-OCRv5 fallback:** Mount your local `models/` folder read-only in `docker-compose.yml` (`./models:/app/models:ro`).
