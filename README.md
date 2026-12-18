# OCR Router (OCR Gateway)

API-first OCR gateway: a FastAPI server bound strictly to `127.0.0.1:8787`
that extracts text from images using local offline OCR (RapidOCR
PP-OCRv5, Devanagari + English, CPU-only ONNX) with automatic fallback to
cloud models (Gemini, NVIDIA NIM, Mistral, OpenRouter). Includes a basic
admin dashboard, SQLite-backed state, API-key management, and an optional
Cloudflare quick tunnel for public access.

Full API documentation: [`docs/OCR_GATEWAY.md`](docs/OCR_GATEWAY.md).

## Layout

| Path | Purpose |
|---|---|
| `ocr_router_server.py` | The server: routing, local ONNX engines, cloud providers, admin API, dashboard serving |
| `admin_dashboard.html` / `admin_dashboard.js` | Admin dashboard (served by the server) |
| `sandbox_runner.py` | Least-privilege launcher (bubblewrap): runs server/tunnel in sandboxes, converts secrets to one-way verifiers |
| `bootstrap_tunnel.sh`, `hold_tunnel.sh`, `stop.sh` | Process management helpers |
| `test_ocr_router.py`, `test_ocr_router_v2.py` | Test suites (v2 is the current one) |
| `bench_hi.py`, `bench_quality.py`, `bench_v5.py` | Local-engine benchmarks |
| `docs/OCR_GATEWAY.md` | Gateway API reference |
| `ruff.toml` | Code style / lint baseline |
| `requirements.txt` | Pinned Python dependencies |

Not in git (rebuildable or machine-specific): `venv/`, `bin/` (cloudflared,
uv), `python/` (project-local CPython), `models/` (ONNX weights + dicts),
`.uv-cache/`, `logs/`, `backups/`, `.spool/`, `router.db*`, `*.pid`, `.env`.

## Setup

Requires Python 3.12 (a project-local CPython lives in `python/`; any 3.12
works) and the model files in `models/` (PP-OCRv5 mobile det/rec ONNX graphs,
language dicts, Noto Sans Devanagari font).

```bash
python3.12 -m venv venv
venv/bin/pip install -r requirements.txt
cp .env.example .env   # then fill in real secrets; chmod 600 .env
```

## Running

Preferred (sandboxed, least privilege — reads `.env` host-side and passes
only hash/HMAC verifiers into the sandbox):

```bash
venv/bin/python sandbox_runner.py server    # OCR server on 127.0.0.1:8787
venv/bin/python sandbox_runner.py tunnel    # optional Cloudflare quick tunnel
./stop.sh                                   # stop both
```

Direct (development): `venv/bin/python ocr_router_server.py`.

Helper scripts: `bootstrap_tunnel.sh` (start tunnel + keepalive),
`hold_tunnel.sh` (tunnel keepalive loop).

## Health / smoke test

```bash
curl http://127.0.0.1:8787/health
```

## Code style

Standardized with [ruff](https://docs.astral.sh/ruff/) (config in
`ruff.toml`: line length 100, rules E/F/W/I/UP/B, formatter-owned line
width). Run:

```bash
bin/uv tool run ruff format .
bin/uv tool run ruff check .
```

The standardization pass was non-behavioral: formatting + safe lint autofixes
only. The `ocr_router_server.py` monolith was intentionally **not** split
into modules yet.