# OCR Router (OCR Gateway)

Universal, API-first OCR gateway: a FastAPI server bound strictly to
`127.0.0.1:8787` that extracts text from single or multi-image requests
(up to 6 images per call) using on-demand offline OCR (RapidOCR PP-OCRv5,
English and Devanagari+English, CPU-only ONNX) with automatic fallback to
cloud vision/OCR models (Gemini, Gemma, NVIDIA NIM, Mistral, OpenRouter).
Includes a hardened admin dashboard, SQLite-backed state with optional
Fernet encryption at rest, API-key management, preset sync, and an
optional Cloudflare quick tunnel helper.

Full API documentation: [`docs/OCR_GATEWAY.md`](docs/OCR_GATEWAY.md).

## Layout

| Path | Purpose |
|---|---|
| `ocr_router_server.py` | FastAPI server: routing, local ONNX engines, cloud providers, multi-image `/ocr`, `/capabilities`, `/presets`, admin API |
| `security_utils.py` | Fernet `enc:v1:` provider-key encryption at rest and SSRF validation for custom provider base URLs |
| `triage.py` | Pre-flight image quality analysis, auto-orientation, deskew, soft/xerox cleanup, ignore-region masking, QR/barcode decoding |
| `spatial.py` | Unified `0..1000` box normalization, reading-order sort, Gemini box JSON helper, regex entity detectors, merge modes |
| `admin_dashboard.html` / `admin_dashboard.js` | Admin dashboard (strict CSP, anti-CSRF header, local model toggles & routing controls) |
| `sandbox_runner.py` | Least-privilege launcher (bubblewrap): runs server/tunnel in sandboxes, passes one-way secret verifiers |
| `bootstrap_tunnel.sh`, `hold_tunnel.sh`, `stop.sh` | Process management helpers |
| `test_ocr_router.py`, `test_ocr_router_v2.py` | Test suites (v2 is the current one) |
| `bench_hi.py`, `bench_quality.py`, `bench_v5.py` | Local-engine benchmarks |
| `docs/OCR_GATEWAY.md` | Gateway API reference |
| `ruff.toml`, `.editorconfig` | Code style / lint / formatting baseline |
| `requirements.txt` | Pinned Python dependencies |

Not in git (see `.gitignore`): `venv/`, `.venv/`, `bin/`, `python/`,
`models/`, `.uv-cache/`, `logs/`, `backups/`, `.spool/`, `router.db*`,
`*.pid`, `*.log`, `.env`, `.env.*` (except `.env.example`).

## Setup

Requires Python 3.11+ (3.12 recommended) and ONNX model files in `models/`
(`det_ch_PP-OCRv5_mobile.onnx`, `cls_mobile.onnx`, `rec_en_v5_mobile.onnx`,
`en_v5_dict.txt`, `rec_devanagari_v5_mobile.onnx`,
`ppocrv5_devanagari_dict.txt`).

```bash
python3 -m venv venv
venv/bin/pip install -r requirements.txt
cp .env.example .env   # then fill in real secrets; chmod 600 .env
```

## Running

Preferred (sandboxed, least privilege):

```bash
venv/bin/python sandbox_runner.py server    # OCR server on 127.0.0.1:8787
venv/bin/python sandbox_runner.py tunnel    # optional Cloudflare quick tunnel
./stop.sh                                   # stop both
```

Direct (development):

```bash
venv/bin/python ocr_router_server.py
```

## Local Model Controls (On-Demand RAM)

In `/admin` → **Routing & Prompt** (or `PATCH /admin/api/settings`):

- `default_local_lang`: `"en"` (default — higher English accuracy, lower RAM) or `"hi"`
- `local_en_enabled`: enable/disable `ppocr_v5_en`
- `local_hi_enabled`: enable/disable `ppocr_v5_devanagari` (stays unloaded at 0 MB until explicitly requested via `engine=local` or `language=hi`; disabling immediately unloads it)

## Tests & Verification

```bash
curl http://127.0.0.1:8787/health
venv/bin/python -m py_compile ocr_router_server.py security_utils.py triage.py spatial.py sandbox_runner.py
venv/bin/python -m unittest test_ocr_router_v2.py
```

## Code Style

```bash
ruff format --check .
ruff check .
```
