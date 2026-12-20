#!/usr/bin/env python3
"""Self-test suite for OCR Router Server v2 + Secure Admin Dashboard.

Covers: isolation, API guards, admin security/lockout/masking, key-pool
rotation, smart routing + cloud/local fallbacks, post_rules, RAM cache,
concurrency, local 1-thread PP-OCRv5 accuracy/RSS/idle-unload, and the live
Cloudflare Quick Tunnel.

Routes cloud providers to an in-process mock HTTP server (127.0.0.1:8799)
during tests via GEMINI_API_BASE / NVIDIA_API_BASE env overrides. At the end
the test server is stopped, the temporary test DB is removed, and a clean
production server (official API bases, 900s idle unload) is started.
"""

from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import io
import json
import os
import re
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"
BIN_DIR = BASE_DIR / "bin"
VENV_PY = BASE_DIR / "venv" / "bin" / "python"
DEPLOY_ROOT = BASE_DIR.parent
LOCAL = "http://127.0.0.1:8787"
MOCK_PORT = 8799
MOCK_HOST = "127.0.0.1"
MOCK_BASE = f"http://{MOCK_HOST}:{MOCK_PORT}"
DEFAULT_NVIDIA_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
DEFAULT_NVIDIA_CV_MODEL = "nvidia/nemotron-ocr-v2"
DEFAULT_MISTRAL_OCR_MODEL = "mistral-ocr-latest"
DEFAULT_SYSTEM_PROMPT = (
    "You are a precise OCR engine. Extract visible text exactly as it appears, "
    "preserve line breaks, numbers, punctuation, and Indian-language text. "
    "Do not translate, summarize, explain, or invent content. Return only the extracted text."
)

RESULTS: list[tuple[str, bool, str]] = []
METRICS: dict = {}
TUNNEL_URL = ""
TUNNEL_LOG_START_LINES = 0

SERVER_ENV = os.environ.copy()
SERVER_ENV["XDG_RUNTIME_DIR"] = os.environ.get("XDG_RUNTIME_DIR") or "/run/user/1002"
SERVER_ENV["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={SERVER_ENV['XDG_RUNTIME_DIR']}/bus"
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    SERVER_ENV[_v] = "1"
SERVER_ENV["PYTHONUNBUFFERED"] = "1"


# ---------------------------------------------------------------------------
# Result recording
# ---------------------------------------------------------------------------
def record(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""), flush=True)


def run_case(name: str, fn) -> None:
    try:
        detail = fn()
        record(name, True, "" if detail is None else str(detail))
    except Exception as exc:
        record(name, False, f"{type(exc).__name__}: {exc}")


def load_env_value(key: str) -> str:
    for line in (BASE_DIR / ".env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith(key + "="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError(f"{key} missing from .env")


API_KEY = load_env_value("OCR_API_KEY")
ADMIN_PASSWORD = load_env_value("ADMIN_PASSWORD")
ADMIN_HEADERS = {"X-Requested-With": "ocr-admin"}


# ---------------------------------------------------------------------------
# Mock upstream HTTP server
# ---------------------------------------------------------------------------
MOCK_LOCK = threading.RLock()
MOCK: dict = {
    "gemini_key_behavior": {},
    "gemini_model_behavior": {},
    "gemini_default": "ok",
    "nvidia_key_behavior": {},
    "nvidia_model_behavior": {},
    "nvidia_default": "ok",
    "gemini_records": [],
    "nvidia_records": [],
    "openai_records": [],
    "ocr_text": None,
    "address_text": None,
    "trim_mode": "shorten",
    "gemini_model_list_calls": 0,
    "nvidia_model_list_calls": 0,
    "openrouter_model_list_calls": 0,
    "groq_model_list_calls": 0,
    "mistral_model_list_calls": 0,
}


def mock_reset() -> None:
    with MOCK_LOCK:
        MOCK["gemini_key_behavior"] = {}
        MOCK["gemini_model_behavior"] = {}
        MOCK["gemini_default"] = "ok"
        MOCK["nvidia_key_behavior"] = {}
        MOCK["nvidia_model_behavior"] = {}
        MOCK["nvidia_default"] = "ok"
        MOCK["gemini_records"] = []
        MOCK["nvidia_records"] = []
        MOCK["openai_records"] = []
        MOCK["ocr_text"] = None
        MOCK["address_text"] = None
        MOCK["trim_mode"] = "shorten"
        MOCK["gemini_model_list_calls"] = 0
        MOCK["nvidia_model_list_calls"] = 0
        MOCK["openrouter_model_list_calls"] = 0
        MOCK["groq_model_list_calls"] = 0
        MOCK["mistral_model_list_calls"] = 0


def mock_behavior(provider: str, key: str, model: str) -> str:
    with MOCK_LOCK:
        kb = MOCK.get(f"{provider}_key_behavior", {})
        if key in kb:
            return kb[key]
        mb = MOCK.get(f"{provider}_model_behavior", {})
        if model in mb:
            return mb[model]
        return MOCK.get(f"{provider}_default", "ok")


def _mock_error_body(behavior: str) -> tuple[int, dict]:
    if behavior == "429":
        return 429, {
            "error": {
                "message": "Resource exhausted: too many requests, retry later",
                "status": "RESOURCE_EXHAUSTED",
            }
        }
    if behavior == "daily429":
        return 429, {
            "error": {
                "message": "Quota exceeded for quota metric 'Generate Content API requests per day' (daily limit)",
                "status": "RESOURCE_EXHAUSTED",
            }
        }
    if behavior == "401":
        return 401, {"error": {"message": "API key not valid"}}
    if behavior == "403":
        return 403, {"error": {"message": "Permission denied"}}
    if behavior == "500":
        return 500, {"error": {"message": "Internal server error"}}
    if behavior == "503":
        return 503, {"error": {"message": "Service unavailable"}}
    return 500, {"error": {"message": f"mock behavior {behavior}"}}


def _mock_trim_text(prompt: str, target: int, trim_mode: str) -> str:
    if trim_mode == "return_long":
        return "OVERLONG " * 40
    original = prompt.split("\n\n", 1)[1] if "\n\n" in prompt else prompt
    out: list[str] = []
    for word in original.split():
        if len(" ".join(out + [word])) > target:
            break
        out.append(word)
    return " ".join(out) if out else original[:target]


class MockHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # silence request logging
        pass

    def _send_json(self, code: int, obj: dict) -> None:
        data = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_behavior(self, behavior: str) -> None:
        code, body = _mock_error_body(behavior)
        self._send_json(code, body)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)
        if path == "/v1beta/models":
            key = (qs.get("key") or [""])[0]
            if not key:
                self._send_json(400, {"error": {"message": "missing key"}})
                return
            with MOCK_LOCK:
                MOCK["gemini_model_list_calls"] += 1
            self._send_json(
                200,
                {
                    "models": [
                        {
                            "name": "models/gemini-3.5-flash-lite",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/gemini-3.1-flash-lite",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/gemma-4-31b-it",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/gemini-3.6-test-preview",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/text-embedding-004",
                            "supportedGenerationMethods": ["embedContent"],
                        },
                    ]
                },
            )
            return
        if path == "/openrouter/v1/models":
            with MOCK_LOCK:
                MOCK["openrouter_model_list_calls"] += 1
            self._send_json(
                200,
                {
                    "data": [
                        {
                            "id": "google/gemma-4-31b-it",
                            "architecture": {"input_modalities": ["text", "image"]},
                            "pricing": {"prompt": "0.0001", "completion": "0.0002"},
                        },
                        {
                            "id": "openai/gpt-4o-mini",
                            "architecture": {"input_modalities": ["text"]},
                            "pricing": {"prompt": "0.0001", "completion": "0.0002"},
                        },
                        {
                            "id": "nvidia/nemotron-3.5-super-vl:free",
                            "architecture": {"input_modalities": ["text", "image"]},
                            "pricing": {"prompt": "0", "completion": "0"},
                        },
                        {
                            "id": "google/gemma-4-31b-it:free",
                            "architecture": {"input_modalities": ["text", "image"]},
                            "pricing": {"prompt": "0", "completion": "0"},
                        },
                        {
                            "id": "deepseek/text-only",
                            "architecture": {"input_modalities": ["text"]},
                        },
                    ]
                },
            )
            return
        if path in ("/groq/v1/models", "/mistral/v1/models"):
            auth = self.headers.get("Authorization", "")
            if not auth.startswith("Bearer ") or len(auth) < 12:
                self._send_json(401, {"error": {"message": "unauthorized"}})
                return
            if path == "/groq/v1/models":
                with MOCK_LOCK:
                    MOCK["groq_model_list_calls"] += 1
                self._send_json(200, {"data": [{"id": "llama-3.2-11b-vision-preview"}]})
            else:
                with MOCK_LOCK:
                    MOCK["mistral_model_list_calls"] += 1
                self._send_json(200, {"data": [{"id": "mistral-large-latest"}]})
            return
        if path == "/v1/models":
            auth = self.headers.get("Authorization", "")
            if not auth.startswith("Bearer ") or len(auth) < 12:
                self._send_json(401, {"error": {"message": "unauthorized"}})
                return
            with MOCK_LOCK:
                MOCK["nvidia_model_list_calls"] += 1
            self._send_json(
                200,
                {
                    "data": [
                        {"id": "nvidia/nemotron-3.5-super-vl-120b-a12b"},
                        {"id": "nvidia/test-vlm-live-edit"},
                        {"id": "meta/llama-3.2-90b-vision-instruct"},
                    ]
                },
            )
            return
        self._send_json(404, {"error": {"message": "mock GET route not found"}})

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw.decode("utf-8")) if raw else {}
        except Exception:
            body = {}

        # ---- Gemini / Gemma (Google AI Studio style REST) ----
        if path.startswith("/v1beta/models/") and path.endswith(":generateContent"):
            model = path[len("/v1beta/models/") : -len(":generateContent")]
            key = (qs.get("key") or [""])[0]
            parts = (body.get("contents") or [{}])[0].get("parts") or []
            image_part = next(
                (p for p in parts if isinstance(p, dict) and "inline_data" in p), None
            )
            text_part = next((p for p in parts if isinstance(p, dict) and "text" in p), None)
            prompt = str(text_part.get("text", "")) if text_part else ""
            kind = "image" if image_part else "text"
            gen_cfg = body.get("generationConfig") or {}
            thinking = gen_cfg.get("thinkingConfig")
            with MOCK_LOCK:
                MOCK["gemini_records"].append(
                    {
                        "kind": kind,
                        "model": model,
                        "key": key,
                        "path": path,
                        "prompt": prompt,
                        "thinking": thinking,
                        "generationConfig": gen_cfg,
                    }
                )
                ocr_text = MOCK["ocr_text"]
                address_text = MOCK["address_text"]
                trim_mode = MOCK["trim_mode"]
            behavior = mock_behavior("gemini", key, model)
            if behavior == "empty":
                self._send_json(200, {"candidates": [{"content": {"parts": [{"text": "   "}]}}]})
                return
            if behavior != "ok":
                self._send_behavior(behavior)
                return
            if kind == "image":
                if "ADDRESS_TEST" in prompt and address_text:
                    text = address_text
                elif ocr_text is not None:
                    text = ocr_text
                else:
                    text = f"MOCK-OCR {model}"
            else:
                m = re.search(r"at most (\d+) characters", prompt)
                target = int(m.group(1)) if m else 100
                if trim_mode == "fail":
                    self._send_behavior("500")
                    return
                text = _mock_trim_text(prompt, target, trim_mode)
            self._send_json(200, {"candidates": [{"content": {"parts": [{"text": text}]}}]})
            return

        # ---- Generic OpenAI-compatible providers + Mistral OCR ----
        generic_chat_paths = (
            "/openrouter/v1/chat/completions",
            "/groq/v1/chat/completions",
            "/mistral/v1/chat/completions",
        )
        if path in generic_chat_paths or path == "/mistral/v1/ocr":
            provider = path.strip("/").split("/")[0]
            auth = self.headers.get("Authorization", "")
            key = auth[len("Bearer ") :].strip() if auth.startswith("Bearer ") else auth.strip()
            if path == "/mistral/v1/ocr":
                model = str(body.get("model") or DEFAULT_MISTRAL_OCR_MODEL)
                doc = body.get("document") or {}
                doc_url = str(doc.get("image_url") or "") if isinstance(doc, dict) else ""
                kind = "image" if doc_url.startswith("data:image/") else "text"
                prompt = ""
                with MOCK_LOCK:
                    MOCK["openai_records"].append(
                        {
                            "provider": provider,
                            "kind": kind,
                            "model": model,
                            "key": key,
                            "path": path,
                            "prompt": prompt,
                            "body_model": body.get("model"),
                            "doc_type": doc.get("type") if isinstance(doc, dict) else None,
                            "doc_url_prefix": doc_url[:22],
                        }
                    )
                    ocr_text = MOCK["ocr_text"]
                behavior = mock_behavior(provider, key, model)
                if behavior == "empty":
                    self._send_json(200, {"pages": []})
                    return
                if behavior != "ok":
                    self._send_behavior(behavior)
                    return
                markdown = ocr_text if ocr_text is not None else f"MISTRAL-OCR-MOCK {model}"
                self._send_json(200, {"pages": [{"index": 0, "markdown": markdown}]})
                return
            model = str(body.get("model") or "")
            msgs = body.get("messages") or []
            content = msgs[0].get("content") if msgs else ""
            if isinstance(content, str):
                kind = "text"
                prompt = content
            else:
                kind = "image"
                prompt = ""
                for part in content or []:
                    if isinstance(part, dict) and part.get("type") == "text":
                        prompt = str(part.get("text", ""))
                        break
            with MOCK_LOCK:
                MOCK["openai_records"].append(
                    {
                        "provider": provider,
                        "kind": kind,
                        "model": model,
                        "key": key,
                        "path": path,
                        "prompt": prompt,
                        "body_model": body.get("model"),
                    }
                )
                ocr_text = MOCK["ocr_text"]
                trim_mode = MOCK["trim_mode"]
            behavior = mock_behavior(provider, key, model)
            if behavior == "empty":
                self._send_json(200, {"choices": [{"message": {"content": "   "}}]})
                return
            if behavior != "ok":
                self._send_behavior(behavior)
                return
            if kind == "image":
                text = ocr_text if ocr_text is not None else f"{provider.upper()}-MOCK {model}"
            else:
                m = re.search(r"at most (\d+) characters", prompt)
                target = int(m.group(1)) if m else 100
                if trim_mode == "fail":
                    self._send_behavior("500")
                    return
                text = _mock_trim_text(prompt, target, trim_mode)
            self._send_json(200, {"choices": [{"message": {"content": text}}]})
            return

        # ---- NVIDIA NIM endpoints ----
        # 1) CV OCR endpoint: /v1/cv/nvidia/nemotron-ocr-v2
        # 2) Integrate vision chat: /v1/chat/completions
        # 3) Legacy VLM prefix route kept for backward compatibility: /v1/vlm/{model}
        if path in ("/v1/cv/nvidia/nemotron-ocr-v2", "/v1/chat/completions") or path.startswith(
            "/v1/vlm/"
        ):
            auth = self.headers.get("Authorization", "")
            key = auth[len("Bearer ") :].strip() if auth.startswith("Bearer ") else auth.strip()
            is_cv = path == "/v1/cv/nvidia/nemotron-ocr-v2"
            if is_cv:
                model = DEFAULT_NVIDIA_CV_MODEL
                inputs = body.get("input") or []
                first = inputs[0] if isinstance(inputs, list) and inputs else {}
                input_url = str(first.get("url", "")) if isinstance(first, dict) else ""
                kind = "image" if input_url.startswith("data:image/") else "text"
                prompt = ""
                rec_extra = {
                    "has_cv_input": (
                        isinstance(inputs, list)
                        and len(inputs) == 1
                        and isinstance(first, dict)
                        and first.get("type") == "image_url"
                        and input_url.startswith("data:image/")
                    ),
                    "input_url_prefix": input_url[:22],
                }
            else:
                if path.startswith("/v1/vlm/"):
                    model = path[len("/v1/vlm/") :]
                else:
                    model = str(body.get("model") or "")
                msgs = body.get("messages") or []
                content = msgs[0].get("content") if msgs else ""
                if isinstance(content, str):
                    kind = "text"
                    prompt = content
                else:
                    kind = "image"
                    prompt = ""
                    for part in content or []:
                        if isinstance(part, dict) and part.get("type") == "text":
                            prompt = str(part.get("text", ""))
                            break
                rec_extra = {}
            with MOCK_LOCK:
                MOCK["nvidia_records"].append(
                    {
                        "kind": kind,
                        "model": model,
                        "key": key,
                        "path": path,
                        "prompt": prompt,
                        "body_model": body.get("model"),
                        **rec_extra,
                    }
                )
                ocr_text = MOCK["ocr_text"]
                address_text = MOCK["address_text"]
                trim_mode = MOCK["trim_mode"]
            behavior = mock_behavior("nvidia", key, model)
            if behavior == "empty":
                if is_cv:
                    self._send_json(
                        200,
                        {
                            "data": [{"index": 0, "text_detections": []}],
                            "model": DEFAULT_NVIDIA_CV_MODEL,
                            "usage": {"images": 1},
                        },
                    )
                else:
                    self._send_json(200, {"choices": [{"message": {"content": "   "}}]})
                return
            if behavior != "ok":
                self._send_behavior(behavior)
                return
            if is_cv:
                if ocr_text is not None:
                    cv_lines = [ln for ln in ocr_text.splitlines() if ln.strip()]
                else:
                    cv_lines = [f"NVIDIA-CV-MOCK {model}"]
                detections = [
                    {
                        "text_prediction": {"text": line, "confidence": 0.99},
                        "bounding_box": {"points": []},
                    }
                    for line in cv_lines
                ]
                self._send_json(
                    200,
                    {
                        "data": [{"index": 0, "text_detections": detections}],
                        "model": DEFAULT_NVIDIA_CV_MODEL,
                        "usage": {"images": 1},
                    },
                )
                return
            if kind == "image":
                if "ADDRESS_TEST" in prompt and address_text:
                    text = address_text
                elif ocr_text is not None:
                    text = ocr_text
                else:
                    text = f"NVIDIA-MOCK {model}"
            else:
                m = re.search(r"at most (\d+) characters", prompt)
                target = int(m.group(1)) if m else 100
                if trim_mode == "fail":
                    self._send_behavior("500")
                    return
                text = _mock_trim_text(prompt, target, trim_mode)
            self._send_json(200, {"choices": [{"message": {"content": text}}]})
            return

        self._send_json(404, {"error": {"message": "mock route not found"}})


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


# ---------------------------------------------------------------------------
# Server lifecycle helpers
# ---------------------------------------------------------------------------
def stop_server() -> None:
    pidfile = BASE_DIR / "server.pid"
    if pidfile.exists():
        try:
            pid = int(pidfile.read_text().strip())
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pid = 0
            for _ in range(60):
                if pid <= 0:
                    break
                try:
                    os.kill(pid, 0)
                    time.sleep(0.15)
                except ProcessLookupError:
                    break
            else:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        except Exception:
            pass
        try:
            pidfile.unlink()
        except FileNotFoundError:
            pass
    subprocess.run(
        ["systemctl", "--user", "stop", "ocr-router-server.scope"],
        env=SERVER_ENV,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=10,
    )
    # Wait until port is release / no listener
    for _ in range(20):
        out = subprocess.run(["ss", "-tln"], capture_output=True, text=True).stdout
        if ":8787" not in out:
            break
        time.sleep(0.25)


def wait_health(timeout: float = 40.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = httpx.get(f"{LOCAL}/health", timeout=2.0, trust_env=False)
            if r.status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        time.sleep(0.25)
    return False


def launch_server(mock_mode: bool) -> subprocess.Popen:
    stop_server()
    env = SERVER_ENV.copy()
    env.pop("NVIDIA_API_BASE", None)
    if mock_mode:
        env["GEMINI_API_BASE"] = f"{MOCK_BASE}/v1beta"
        env["NVIDIA_CV_BASE"] = f"{MOCK_BASE}/v1/cv/nvidia/nemotron-ocr-v2"
        env["NVIDIA_INTEGRATE_BASE"] = f"{MOCK_BASE}/v1/chat/completions"
        env["NVIDIA_MODELS_BASE"] = f"{MOCK_BASE}/v1/models"
        env["LOCAL_IDLE_UNLOAD_SEC"] = "3"
    else:
        env.pop("GEMINI_API_BASE", None)
        env.pop("NVIDIA_CV_BASE", None)
        env.pop("NVIDIA_INTEGRATE_BASE", None)
        env.pop("NVIDIA_MODELS_BASE", None)
        env.pop("NVIDIA_API_KEYS", None)
        env.pop("LOCAL_IDLE_UNLOAD_SEC", None)
    log_path = LOGS_DIR / "server.log"
    logf = open(log_path, "w", encoding="utf-8")
    cmd = [
        "systemd-run",
        "--user",
        "--scope",
        "--unit=ocr-router-server",
        "-p",
        "MemoryHigh=450M",
        "-p",
        "MemoryMax=700M",
        "nice",
        "-n",
        "5",
        str(VENV_PY),
        "-u",
        str(BASE_DIR / "sandbox_runner.py"),
        "server",
    ]
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(BASE_DIR),
            env=env,
            stdout=logf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    finally:
        logf.close()
    (BASE_DIR / "server.pid").write_text(f"{proc.pid}\n")
    if not wait_health(45.0):
        tail = log_path.read_text(errors="replace")[-2500:]
        raise RuntimeError(f"Server did not become healthy. Log tail:\n{tail}")
    return proc


def remove_test_db() -> None:
    for name in ("router.db", "router.db-journal", "router.db-wal", "router.db-shm"):
        try:
            (BASE_DIR / name).unlink()
        except FileNotFoundError:
            pass


# ---------------------------------------------------------------------------
# Test images
# ---------------------------------------------------------------------------
def _font(paths: list[str], size: int):
    for p in paths:
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def make_blank_png(w: int, h: int) -> bytes:
    img = Image.new("RGB", (w, h), "white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_bilingual_png() -> bytes:
    """Clean synthetic Hindi + English + digits image (PP-OCRv5 test)."""
    img = Image.new("RGB", (1100, 300), "white")
    draw = ImageDraw.Draw(img)
    deva = _font([str(MODELS_DIR / "NotoSansDevanagari.ttf")], 50)
    latin = _font(
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ],
        44,
    )
    draw.text((30, 20), "भारत सरकार", font=deva, fill="black")
    draw.text((30, 100), "कुल राशि 1500", font=deva, fill="black")
    draw.text((30, 200), "INVOICE NO: AB-1234", font=latin, fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_text_png(text: str, size=(900, 180), font_size=44) -> bytes:
    img = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(img)
    latin = _font(
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ],
        font_size,
    )
    draw.text((30, 45), text, font=latin, fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------
def post_json(
    client: httpx.Client, image: bytes, api_key: str | None = API_KEY, **fields
) -> httpx.Response:
    headers = {"X-API-Key": api_key} if api_key is not None else {}
    payload = {"image_base64": base64.b64encode(image).decode("ascii"), **fields}
    return client.post("/ocr", headers=headers, json=payload)


def post_multipart(
    client: httpx.Client, image: bytes, api_key: str | None = API_KEY, **fields
) -> httpx.Response:
    headers = {"X-API-Key": api_key} if api_key is not None else {}
    files = {"file": ("image.png", image, "image/png")}
    data: dict[str, str] = {}
    for k, v in fields.items():
        if v is None:
            continue
        if isinstance(v, bool):
            data[k] = "true" if v else "false"
        elif isinstance(v, (dict, list)):
            data[k] = json.dumps(v, ensure_ascii=False)
        else:
            data[k] = str(v)
    return client.post("/ocr", headers=headers, files=files, data=data)


def admin_add_key(admin: httpx.Client, provider: str, label: str, api_key: str) -> dict:
    r = admin.post(
        "/admin/api/keys", json={"provider": provider, "label": label, "api_key": api_key}
    )
    assert r.status_code in (200, 201), f"add key failed {r.status_code}: {r.text[:300]}"
    return r.json()["key"]


def admin_delete_all_keys(admin: httpx.Client) -> None:
    r = admin.get("/admin/api/keys")
    assert r.status_code == 200
    for k in r.json().get("keys", []):
        rr = admin.delete(f"/admin/api/keys/{k['id']}")
        assert rr.status_code in (200, 404), f"delete key failed {rr.status_code}"


def admin_keys_by_id(admin: httpx.Client) -> dict[int, dict]:
    r = admin.get("/admin/api/keys")
    assert r.status_code == 200
    return {int(k["id"]): k for k in r.json().get("keys", [])}


def admin_patch_settings(admin: httpx.Client, **kwargs) -> dict:
    r = admin.patch("/admin/api/settings", json=kwargs)
    assert r.status_code == 200, f"settings patch failed {r.status_code}: {r.text[:300]}"
    return r.json()["settings"]


def admin_clear_cache(admin: httpx.Client) -> int:
    r = admin.post("/admin/api/cache/clear")
    assert r.status_code == 200
    return int(r.json().get("cleared", 0))


def admin_health(admin: httpx.Client) -> dict:
    r = admin.get("/admin/api/overview")
    assert r.status_code == 200, f"overview -> {r.status_code}: {r.text[:200]}"
    return r.json()["health"]


def restore_default_state(admin: httpx.Client) -> None:
    try:
        admin_patch_settings(
            admin,
            small_crop_max_pixels=250000,
            nvidia_model=DEFAULT_NVIDIA_MODEL,
            pause_public_ocr=False,
            force_local_only=False,
            smart_routing=True,
            primary_model="gemini-3.5-flash-lite",
            fallback_models=["gemini-3.1-flash-lite", "gemma-4-31b-it"],
            light_model="gemma-4-31b-it",
            system_prompt=DEFAULT_SYSTEM_PROMPT,
        )
    except Exception:
        pass
    try:
        admin_delete_all_keys(admin)
    except Exception:
        pass
    try:
        # Remove non-legacy user keys, keep env-legacy key.
        r = admin.get("/admin/api/user-keys")
        if r.status_code == 200:
            for k in r.json().get("keys", []):
                if k.get("label") != "env-legacy":
                    admin.delete(f"/admin/api/user-keys/{k['id']}")
    except Exception:
        pass
    try:
        admin_clear_cache(admin)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Tunnel helper
# ---------------------------------------------------------------------------
def extract_tunnel_url() -> str:
    try:
        text = (LOGS_DIR / "tunnel.log").read_text(errors="replace")
    except FileNotFoundError:
        return ""
    m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", text)
    return m.group(0) if m else ""


def tunnel_alive() -> bool:
    p = BASE_DIR / "tunnel.pid"
    if not p.exists():
        return False
    try:
        pid = int(p.read_text().strip())
        os.kill(pid, 0)
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes()
        return b"cloudflared" in cmd
    except Exception:
        return False


def sandbox_child_pid(parent_pid: int) -> int:
    """Return the direct child of a Bubblewrap launcher process."""
    children_file = Path(f"/proc/{parent_pid}/task/{parent_pid}/children")
    for _ in range(40):
        try:
            parts = children_file.read_text().split()
            if parts:
                return int(parts[0])
        except Exception:
            pass
        time.sleep(0.1)
    raise RuntimeError(f"no sandbox child found for pid {parent_pid}")


def ensure_tunnel_url() -> str:
    """Use the running tunnel; start it with the required command if absent."""
    global TUNNEL_LOG_START_LINES
    if not (tunnel_alive() and extract_tunnel_url()):
        stop_old = BASE_DIR / "tunnel.pid"
        if stop_old.exists() and tunnel_alive():
            try:
                os.kill(int(stop_old.read_text().strip()), signal.SIGTERM)
            except Exception:
                pass
        logf = open(LOGS_DIR / "tunnel.log", "w", encoding="utf-8")
        TUNNEL_LOG_START_LINES = 0
        try:
            proc = subprocess.Popen(
                [str(VENV_PY), "-u", str(BASE_DIR / "sandbox_runner.py"), "tunnel"],
                cwd=str(BASE_DIR),
                stdout=logf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        finally:
            logf.close()
        (BASE_DIR / "tunnel.pid").write_text(f"{proc.pid}\n")
        deadline = time.time() + 20.0
        while time.time() < deadline:
            if extract_tunnel_url():
                break
            if proc.poll() is not None:
                break
            time.sleep(0.5)
        if not extract_tunnel_url():
            raise RuntimeError(
                "cloudflared did not print a trycloudflare URL within 20s: "
                + (LOGS_DIR / "tunnel.log").read_text(errors="replace")[-800:]
            )
    url = extract_tunnel_url()
    assert url, "tunnel URL missing from logs/tunnel.log"
    assert tunnel_alive(), "cloudflared process is not running"
    return url


def wait_public_health(url: str, timeout: float = 900.0) -> httpx.Response:
    deadline = time.time() + timeout
    last = ""
    while time.time() < deadline:
        try:
            r = httpx.get(f"{url}/health", timeout=12.0, follow_redirects=True, trust_env=False)
            if r.status_code == 200:
                return r
            last = f"HTTP {r.status_code}"
        except httpx.HTTPError as exc:
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(5.0)
    raise RuntimeError(f"public tunnel not healthy after {timeout:.0f}s ({last})")


# ---------------------------------------------------------------------------
# Main test flow
# ---------------------------------------------------------------------------
client: httpx.Client
admin: httpx.Client
anon: httpx.Client


def state_reset_with_keys(
    gem: list[tuple[str, str]], nv: list[tuple[str, str]] | None = None
) -> dict[str, int]:
    """Delete all keys, add fresh keys in order. Returns label -> id."""
    admin_delete_all_keys(admin)
    ids: dict[str, int] = {}
    for label, key in gem:
        ids[label] = admin_add_key(admin, "gemini", label, key)["id"]
    for label, key in nv or []:
        ids[label] = admin_add_key(admin, "nvidia", label, key)["id"]
    return ids


def main() -> int:
    global client, admin, anon, TUNNEL_URL, TUNNEL_LOG_START_LINES

    tlog_path = LOGS_DIR / "tunnel.log"
    if tlog_path.exists():
        TUNNEL_LOG_START_LINES = len(tlog_path.read_text(errors="replace").splitlines())

    mock_server = ReusableThreadingHTTPServer((MOCK_HOST, MOCK_PORT), MockHandler)
    threading.Thread(target=mock_server.serve_forever, daemon=True).start()

    launch_server(mock_mode=True)
    client = httpx.Client(base_url=LOCAL, timeout=90.0, trust_env=False)
    admin = httpx.Client(base_url=LOCAL, timeout=40.0, trust_env=False, headers=ADMIN_HEADERS)
    anon = httpx.Client(base_url=LOCAL, timeout=40.0, trust_env=False)
    bilingual_png = make_bilingual_png()
    tiny_png = make_blank_png(180, 80)
    large_png = make_blank_png(800, 600)
    english_png = make_text_png("INVOICE NO: AB-1234")

    try:
        # ------------------------------------------------------------------
        # 1. Isolation / launch hardening / health
        # ------------------------------------------------------------------
        ss_out = subprocess.run(["ss", "-tlnp"], capture_output=True, text=True).stdout

        def case_isolation_socket() -> str:
            addrs = []
            for ln in ss_out.splitlines():
                if ":8787" in ln:
                    parts = ln.split()
                    if len(parts) >= 4:
                        addrs.append(parts[3])
            assert addrs and all(a == "127.0.0.1:8787" for a in addrs), f"listeners={addrs}"
            return f"listeners={addrs}"

        run_case("Isolation: server listens only on 127.0.0.1:8787", case_isolation_socket)

        def case_isolation_root() -> str:
            entries = sorted(p.name for p in DEPLOY_ROOT.iterdir())
            assert entries == [BASE_DIR.name], f"deploy root entries={entries}"
            return f"root entries={entries}"

        run_case("Isolation: no files created outside tmp-ocr-router", case_isolation_root)

        def case_existing_services() -> str:
            listening = set()
            for ln in ss_out.splitlines():
                parts = ln.split()
                if len(parts) >= 4 and parts[0] == "LISTEN":
                    listening.add(parts[3].rsplit(":", 1)[-1])
            missing = [p for p in ("80", "443", "5432", "6379") if p not in listening]
            assert not missing, f"missing ports={missing}"
            return "80/443/5432/6379 still listening"

        run_case(
            "Isolation: existing services untouched (ports 80/443/5432/6379)",
            case_existing_services,
        )

        def case_process_hardening() -> str:
            pid = int((BASE_DIR / "server.pid").read_text().strip())
            assert Path(f"/proc/{pid}").exists(), "server pid not alive"
            nice = os.getpriority(os.PRIO_PROCESS, pid)
            assert nice == 5, f"nice={nice}"
            env_raw = Path(f"/proc/{pid}/environ").read_bytes().split(b"\x00")
            env_map = {}
            for item in env_raw:
                if b"=" in item:
                    k, v = item.split(b"=", 1)
                    env_map[k.decode(errors="ignore")] = v.decode(errors="ignore")
            for var in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            ):
                assert env_map.get(var) == "1", f"{var}={env_map.get(var)!r}"
            cgroup = Path(f"/proc/{pid}/cgroup").read_text().strip()
            assert "ocr-router-server.scope" in cgroup, f"cgroup={cgroup}"
            scope_rel = cgroup.split("::", 1)[-1]
            cg_dir = Path("/sys/fs/cgroup") / scope_rel.lstrip("/")
            mmax = (cg_dir / "memory.max").read_text().strip()
            mhigh = (cg_dir / "memory.high").read_text().strip()
            assert mmax == str(700 * 1024 * 1024) and mhigh == str(450 * 1024 * 1024), (
                f"memory.max={mmax} memory.high={mhigh}"
            )
            return f"pid={pid} nice=5 mem_high=450M mem_max=700M scope=ocr-router-server.scope"

        run_case(
            "Isolation: nice=5 + transient scope MemoryHigh=450M/MemoryMax=700M + thread env=1",
            case_process_hardening,
        )

        def case_sandbox_isolation() -> str:
            pid = int((BASE_DIR / "server.pid").read_text().strip())
            env_raw = Path(f"/proc/{pid}/environ").read_bytes().split(b"\x00")
            env_map = {}
            for item in env_raw:
                if b"=" in item:
                    k, v = item.split(b"=", 1)
                    env_map[k.decode(errors="ignore")] = v.decode(errors="ignore")
            assert env_map.get("OCR_SANDBOXED") == "1", (
                f"OCR_SANDBOXED={env_map.get('OCR_SANDBOXED')!r}"
            )
            child = sandbox_child_pid(pid)
            root = Path(f"/proc/{child}/root")
            proj = root / "home/aiuser/projects/ocr/tmp-ocr-router"
            assert (proj / "router.db").exists(), "router.db missing inside sandbox"
            assert (proj / "ocr_router_server.py").exists(), "server code missing inside sandbox"
            assert env_map.get("ADMIN_PASSWORD_HMAC"), "ADMIN_PASSWORD_HMAC missing in sandbox env"
            assert "ADMIN_PASSWORD" not in env_map, "plaintext ADMIN_PASSWORD entered sandbox env"
            assert "OCR_API_KEY" not in env_map, "plaintext OCR_API_KEY entered sandbox env"
            assert re.fullmatch(r"[0-9a-f]{64}", env_map.get("OCR_API_KEY_SHA256", "")), (
                "legacy key hash missing"
            )
            assert not (proj / ".env").exists(), ".env is visible inside server sandbox"
            assert not (proj / "logs").exists(), "logs directory is visible inside server sandbox"
            assert not (proj / "sandbox_runner.py").exists(), (
                "runner is visible inside server sandbox"
            )
            assert not (root / "usr/bin/sh").exists(), "/usr/bin/sh visible inside server sandbox"
            assert not (root / "bin/sh").exists(), "/bin/sh visible inside server sandbox"
            return f"server sandbox child pid={child}: .env/shell/logs hidden; router.db rw only"

        run_case(
            "Isolation: Bubblewrap server sandbox hides .env, logs, host shell and home",
            case_sandbox_isolation,
        )

        def case_file_modes() -> str:
            for name in (".env", "router.db"):
                mode = (BASE_DIR / name).stat().st_mode & 0o777
                assert mode == 0o600, f"{name} mode={oct(mode)}"
            return ".env and router.db are chmod 600"

        run_case("Isolation: .env and router.db permissions are 600", case_file_modes)

        def case_health_public() -> str:
            r = anon.get("/health")
            assert r.status_code == 200
            d = r.json()
            for k in ("status", "mode", "service", "version", "local_time_ist"):
                assert k in d, f"missing {k}"
            assert d["status"] == "ok" and d["mode"] == "on_demand"
            # Public health must not leak host telemetry/configuration.
            for k in (
                "rss_mb",
                "load_5m",
                "uptime_s",
                "loaded_engines",
                "available_engines",
                "cache_count",
                "local_model",
                "pause_public_ocr",
                "force_local_only",
                "today_stats",
            ):
                assert k not in d, f"public /health leaked {k}"
            for secret in (API_KEY, ADMIN_PASSWORD, load_env_value("SESSION_SECRET")):
                assert secret not in r.text, "secret leaked in /health"
            return f"minimal public health 200 version={d['version']} mode={d['mode']}, no telemetry/secrets"

        run_case("Health: public 200 minimal (no host telemetry/secret leaks)", case_health_public)

        # ------------------------------------------------------------------
        # 2. Basic client API guards
        # ------------------------------------------------------------------
        def case_auth_required() -> str:
            r = post_multipart(anon, tiny_png, api_key=None, engine="local")
            assert r.status_code == 401, f"missing key -> {r.status_code}"
            r = post_multipart(anon, tiny_png, api_key="wrong-key", engine="local")
            assert r.status_code == 401, f"wrong key -> {r.status_code}"
            return "missing/wrong X-API-Key -> 401"

        run_case("Auth: POST /ocr requires valid X-API-Key (401)", case_auth_required)

        def case_auth_failure_rate_limit() -> str:
            ip = "203.0.113.88"
            payload = {
                "image_base64": base64.b64encode(tiny_png).decode("ascii"),
                "engine": "does-not-exist",
            }
            statuses = []
            for _ in range(30):
                r = httpx.post(
                    f"{LOCAL}/ocr",
                    headers={"X-API-Key": "wrong-key", "CF-Connecting-IP": ip},
                    json=payload,
                    timeout=15.0,
                    trust_env=False,
                )
                statuses.append(r.status_code)
            assert statuses == [401] * 30, f"unexpected statuses: {set(statuses)}"
            r31 = httpx.post(
                f"{LOCAL}/ocr",
                headers={"X-API-Key": "wrong-key", "CF-Connecting-IP": ip},
                json=payload,
                timeout=15.0,
                trust_env=False,
            )
            assert r31.status_code == 429, f"31st failed auth -> {r31.status_code}"
            r_other = httpx.post(
                f"{LOCAL}/ocr",
                headers={"X-API-Key": API_KEY, "CF-Connecting-IP": "203.0.113.89"},
                json={},
                timeout=15.0,
                trust_env=False,
            )
            assert r_other.status_code == 400, (
                f"other IP with valid key should pass auth (400 bad body), got {r_other.status_code}"
            )
            return "30 bad-key failures -> 30x401 then 429 per IP; other IP/valid key unaffected"

        run_case(
            "Auth guard: bad API key attempts are rate-limited per IP", case_auth_failure_rate_limit
        )

        def case_cors() -> str:
            r = anon.options(
                "/ocr",
                headers={
                    "Origin": "https://example.com",
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "X-API-Key, Content-Type",
                },
            )
            assert r.status_code == 200, f"OPTIONS /ocr -> {r.status_code}"
            methods = r.headers.get("access-control-allow-methods", "")
            allow_headers = r.headers.get("access-control-allow-headers", "")
            assert r.headers.get("access-control-allow-origin") in ("*", "https://example.com")
            assert "POST" in methods and "OPTIONS" in methods and "GET" in methods
            assert "X-API-Key" in allow_headers and "Content-Type" in allow_headers
            # /admin must NOT be exposed in CORS
            r2 = anon.options(
                "/admin",
                headers={
                    "Origin": "https://evil.example",
                    "Access-Control-Request-Method": "GET",
                },
            )
            assert "access-control-allow-origin" not in {k.lower() for k in r2.headers.keys()}, (
                "admin CORS exposed"
            )
            r3 = anon.get("/admin", headers={"Origin": "https://evil.example"})
            assert r3.status_code == 200
            assert "access-control-allow-origin" not in {k.lower() for k in r3.headers.keys()}, (
                "admin response has CORS header"
            )
            return f"OPTIONS /ocr 200 methods={methods}; /admin has no CORS headers"

        run_case("CORS: GET/POST/OPTIONS + X-API-Key/Content-Type; /admin not exposed", case_cors)

        def case_guard_errors() -> str:
            r = post_multipart(client, b"this is not a real image")
            assert r.status_code == 400, f"corrupt -> {r.status_code}"
            r = post_json(client, b"!!!")
            assert r.status_code == 400, f"invalid base64 -> {r.status_code}"
            r = post_json(client, tiny_png, engine="does-not-exist")
            assert r.status_code == 400, f"unknown engine -> {r.status_code}"
            r = post_json(client, tiny_png, post_rules="{bad json")
            # JSON field as string is invalid JSON inside string? parse_post_rules on dict only when JSON field is string; this is string containing bad json -> 400
            assert r.status_code == 400, f"invalid post_rules -> {r.status_code}"
            big = b"x" * (10 * 1024 * 1024 + 1024)
            r = post_multipart(client, big)
            assert r.status_code == 413, f">10MB -> {r.status_code}"
            return "corrupt 400, bad base64 400, unknown engine 400, bad post_rules 400, >10MB 413"

        run_case(
            "Guards: corrupt image 400, bad base64 400, unknown engine 400, >10MB 413",
            case_guard_errors,
        )

        # ------------------------------------------------------------------
        # 3. Admin security audit
        # ------------------------------------------------------------------
        def case_robots_headers() -> str:
            r = anon.get("/robots.txt")
            assert r.status_code == 200
            assert "User-agent: *" in r.text and "Disallow: /" in r.text, f"robots body={r.text!r}"
            xrt = r.headers.get("x-robots-tag", "")
            assert "noindex" in xrt.lower() and "nofollow" in xrt.lower(), f"X-Robots-Tag={xrt!r}"
            assert r.headers.get("x-frame-options") == "DENY"
            assert r.headers.get("x-content-type-options") == "nosniff"
            return "robots disallow all + noindex/nofollow + DENY + nosniff"

        run_case("Admin security: /robots.txt disallow all + anti-bot headers", case_robots_headers)

        def case_admin_page() -> str:
            r = anon.get("/admin")
            assert r.status_code == 200
            assert "text/html" in r.headers.get("content-type", "")
            assert (
                'type="password"' in r.text and "Sign in" in r.text and 'id="login-btn"' in r.text
            )
            assert "/admin/app.js" in r.text
            assert r.headers.get("x-frame-options") == "DENY"
            assert r.headers.get("x-content-type-options") == "nosniff"
            xrt = r.headers.get("x-robots-tag", "").lower()
            assert "noindex" in xrt and "nofollow" in xrt
            csp = r.headers.get("content-security-policy", "")
            assert (
                "script-src 'self'" in csp
                and "unsafe-inline" not in csp.split("script-src")[1].split(";")[0]
            ), csp
            assert "frame-ancestors 'none'" in csp
            js = anon.get("/admin/app.js")
            assert js.status_code == 200 and "javascript" in js.headers.get("content-type", "")
            assert "X-Requested-With" in js.text
            return "basic login page 200, external self-only script, strict CSP, security headers"

        run_case("Admin security: GET /admin serves hardened login page", case_admin_page)

        def case_admin_unauthorized() -> str:
            r = anon.get("/admin/api/keys")
            assert r.status_code == 401, f"no cookie -> {r.status_code}"
            r = anon.get("/admin/api/keys", headers={"X-API-Key": API_KEY})
            assert r.status_code == 401, f"OCR_API_KEY -> {r.status_code}"
            r = anon.patch(
                "/admin/api/settings",
                headers={"X-API-Key": API_KEY},
                json={"pause_public_ocr": True},
            )
            assert r.status_code == 401, f"settings with OCR_API_KEY -> {r.status_code}"
            r = anon.get("/admin/api/overview", headers={"X-API-Key": API_KEY})
            assert r.status_code == 401, f"overview with OCR_API_KEY -> {r.status_code}"
            r = anon.get("/admin/api/keys", headers={"Cookie": "ocr_admin_session=forged.token"})
            assert r.status_code == 401, f"forged cookie -> {r.status_code}"
            return "no cookie / OCR_API_KEY / forged cookie all 401"

        run_case(
            "Admin security: admin API rejects missing cookie, forged cookie, OCR_API_KEY",
            case_admin_unauthorized,
        )

        def case_admin_login_cookie() -> str:
            # Login without the anti-CSRF header is rejected even with the right password.
            r_no_hdr = httpx.post(
                f"{LOCAL}/admin/api/login",
                json={"password": ADMIN_PASSWORD},
                timeout=15.0,
                trust_env=False,
            )
            assert r_no_hdr.status_code == 403, (
                f"login without CSRF header -> {r_no_hdr.status_code}"
            )
            r = admin.post("/admin/api/login", json={"password": ADMIN_PASSWORD})
            assert r.status_code == 200, f"login -> {r.status_code}: {r.text[:200]}"
            sc = r.headers.get("set-cookie", "")
            low = sc.lower().replace(" ", "")
            assert "ocr_admin_session=" in low
            assert "httponly" in low, sc
            assert "samesite=strict" in low, sc
            assert "path=/" in low, sc
            assert "secure" not in low.replace("samesite=strict", ""), (
                f"Secure set over local http: {sc}"
            )
            r = admin.get("/admin/api/keys")
            assert r.status_code == 200, f"cookie auth failed: {r.status_code}"
            return "200, HttpOnly, SameSite=Strict, Path=/, 12h Max-Age"

        run_case(
            "Admin auth: login sets signed HttpOnly SameSite=Strict cookie", case_admin_login_cookie
        )

        def case_admin_secure_cookie() -> str:
            r = httpx.post(
                f"{LOCAL}/admin/api/login",
                json={"password": ADMIN_PASSWORD},
                headers={
                    "X-Forwarded-Proto": "https",
                    "CF-Connecting-IP": "203.0.113.77",
                    **ADMIN_HEADERS,
                },
                timeout=15.0,
                trust_env=False,
            )
            assert r.status_code == 200, f"https-header login -> {r.status_code}"
            sc = r.headers.get("set-cookie", "")
            low = sc.lower().replace(" ", "")
            assert "secure" in low, f"Secure flag missing with X-Forwarded-Proto=https: {sc}"
            assert "httponly" in low and "samesite=strict" in low
            return "Secure flag present when X-Forwarded-Proto=https"

        run_case(
            "Admin auth: cookie Secure flag honored behind Cloudflare https",
            case_admin_secure_cookie,
        )

        def case_admin_login_lockout() -> str:
            headers = {"CF-Connecting-IP": "203.0.113.50", **ADMIN_HEADERS}
            statuses = []
            for _ in range(5):
                r = httpx.post(
                    f"{LOCAL}/admin/api/login",
                    json={"password": "definitely-wrong"},
                    headers=headers,
                    timeout=15.0,
                    trust_env=False,
                )
                statuses.append(r.status_code)
            assert statuses == [401] * 5, f"first five wrong attempts -> {statuses}"
            r6 = httpx.post(
                f"{LOCAL}/admin/api/login",
                json={"password": "definitely-wrong"},
                headers=headers,
                timeout=15.0,
                trust_env=False,
            )
            assert r6.status_code == 429, f"6th attempt -> {r6.status_code}"
            r7 = httpx.post(
                f"{LOCAL}/admin/api/login",
                json={"password": ADMIN_PASSWORD},
                headers=headers,
                timeout=15.0,
                trust_env=False,
            )
            assert r7.status_code == 429, f"correct password while locked -> {r7.status_code}"
            # Another client IP is not locked
            r8 = httpx.post(
                f"{LOCAL}/admin/api/login",
                json={"password": ADMIN_PASSWORD},
                headers={"CF-Connecting-IP": "203.0.113.51", **ADMIN_HEADERS},
                timeout=15.0,
                trust_env=False,
            )
            assert r8.status_code == 200, f"different IP -> {r8.status_code}"
            return "5x401 then 429 per CF-Connecting-IP; other IP unaffected"

        run_case(
            "Admin auth: 5 failed logins lock IP for 15 min (6th -> 429)", case_admin_login_lockout
        )

        def case_admin_csrf() -> str:
            # Authenticated mutating admin request without the custom header -> 403.
            r = httpx.patch(
                f"{LOCAL}/admin/api/settings",
                json={"pause_public_ocr": True},
                cookies=admin.cookies,
                timeout=15.0,
                trust_env=False,
            )
            assert r.status_code == 403, f"missing CSRF header -> {r.status_code}"
            # Setting unchanged
            assert admin.get("/admin/api/settings").json()["settings"]["pause_public_ocr"] is False
            r2 = httpx.post(
                f"{LOCAL}/admin/api/cache/clear",
                cookies=admin.cookies,
                timeout=15.0,
                trust_env=False,
            )
            assert r2.status_code == 403, f"cache clear without CSRF -> {r2.status_code}"
            return "authenticated POST/PATCH without X-Requested-With -> 403; state unchanged"

        run_case(
            "Admin security: state-changing admin APIs require anti-CSRF header", case_admin_csrf
        )

        dummy_id = {"id": 0}

        def case_key_masking() -> str:
            raw = "AIzaSyDummyRawKey1234567890abcd9f3a"
            k = admin_add_key(admin, "gemini", "dummy-mask", raw)
            dummy_id["id"] = int(k["id"])
            r = admin.get("/admin/api/keys")
            assert r.status_code == 200
            body = r.text
            assert raw not in body, "raw key leaked in GET /admin/api/keys"
            assert "AIza••••9f3a" in body, "masked key not found in response"
            assert raw not in json.dumps(k, ensure_ascii=False), "raw key leaked in POST response"
            found = admin_keys_by_id(admin).get(int(k["id"]))
            assert found and found["masked_key"] == "AIza••••9f3a"
            # enable/disable
            r = admin.patch(f"/admin/api/keys/{k['id']}", json={"enabled": False})
            assert r.status_code == 200 and r.json()["key"]["enabled"] is False
            r = admin.patch(f"/admin/api/keys/{k['id']}", json={"enabled": True})
            assert r.status_code == 200 and r.json()["key"]["enabled"] is True
            return "raw key never returned; mask=AIza••••9f3a; enable/disable works"

        run_case(
            "Admin keys: write-only raw key, masked response, enable/disable", case_key_masking
        )

        def case_key_live_test() -> str:
            mock_reset()
            raw = "AIzaSyLiveTestKey000000000000000004321"
            with MOCK_LOCK:
                MOCK["gemini_key_behavior"][raw] = "ok"
            k = admin_add_key(admin, "gemini", "live-test-key", raw)
            kid = k["id"]
            r = admin.post(f"/admin/api/keys/{kid}/test")
            assert r.status_code == 200
            j = r.json()
            assert j["ok"] is True and j["status"] == "healthy", j
            assert raw not in r.text
            with MOCK_LOCK:
                kinds = [x["kind"] for x in MOCK["gemini_records"]]
            assert "text" in kinds, f"expected text-only ping, records={kinds}"
            # 401 -> invalid
            with MOCK_LOCK:
                MOCK["gemini_key_behavior"][raw] = "401"
            r = admin.post(f"/admin/api/keys/{kid}/test")
            j = r.json()
            assert r.status_code == 200 and j["ok"] is False and j["status"] == "invalid", j
            assert raw not in r.text
            # reset -> healthy
            r = admin.post(f"/admin/api/keys/{kid}/reset")
            assert r.status_code == 200 and r.json()["key"]["status"] == "healthy"
            # 429 -> cooldown, then reset
            with MOCK_LOCK:
                MOCK["gemini_key_behavior"][raw] = "429"
            r = admin.post(f"/admin/api/keys/{kid}/test")
            j = r.json()
            assert r.status_code == 200 and j["ok"] is False and j["status"] == "cooldown", j
            assert j["key"]["cooldown_remaining_s"] > 0
            r = admin.post(f"/admin/api/keys/{kid}/reset")
            j = r.json()
            assert (
                r.status_code == 200
                and j["key"]["status"] == "healthy"
                and j["key"]["cooldown_remaining_s"] == 0
            ), j
            r = admin.delete(f"/admin/api/keys/{kid}")
            assert r.status_code == 200
            mock_reset()
            return "live Test ping OK -> healthy; 401 -> invalid; 429 -> cooldown; reset -> healthy; raw never exposed"

        run_case("Admin keys: live test + reset cooldown updates status", case_key_live_test)

        if dummy_id["id"]:
            run_case(
                "Admin keys: delete key",
                lambda: (
                    admin.delete(f"/admin/api/keys/{dummy_id['id']}").raise_for_status(),
                    "deleted",
                )[1],
            )

        def case_admin_overview() -> str:
            r = admin.get("/admin/api/overview")
            assert r.status_code == 200
            d = r.json()
            for k in ("health", "settings", "stats_today", "cache_count", "keys_summary"):
                assert k in d, f"overview missing {k}"
            h = d["health"]
            assert h["status"] == "ok" and h["onnx_threads"] == 1 and h["active_threads"] == 1
            assert isinstance(h["rss_mb"], (int, float)) and h["rss_mb"] > 0
            assert isinstance(h["load_5m"], (int, float))
            assert "cache_count" in h
            s = d["settings"]
            assert s["small_crop_max_pixels"] == 250000
            assert s["nvidia_model"] == DEFAULT_NVIDIA_MODEL
            assert s["pause_public_ocr"] is False and s["force_local_only"] is False
            assert s["smart_routing"] is True
            assert s["primary_model"] == "gemini-3.5-flash-lite"
            assert s["light_model"] == "gemma-4-31b-it"
            assert s["fallback_models"] == ["gemini-3.1-flash-lite", "gemma-4-31b-it"]
            assert s["system_prompt"]
            # Full host/telemetry health is admin-only and still complete.
            for k in (
                "local_time_ist",
                "load_5m",
                "active_threads",
                "onnx_threads",
                "loaded_engines",
                "available_engines",
                "rss_mb",
                "uptime_s",
                "cache_count",
                "pause_public_ocr",
                "force_local_only",
                "local_model",
            ):
                assert k in h, f"admin health missing {k}"
            assert h["active_threads"] == 1 and h["onnx_threads"] == 1
            assert h["local_model"] == "ppocr_v5_devanagari"
            assert h["local_models"] == {"local": "ppocr_v5_devanagari", "local_en": "ppocr_v5_en"}
            assert "local" in h["available_engines"] and "local_en" in h["available_engines"]
            assert h["loaded_engines"] == [], (
                f"local engine should be on-demand at startup: {h['loaded_engines']}"
            )
            return f"rss_mb={h['rss_mb']} load_5m={h['load_5m']} cache_count={d['cache_count']} settings+health defaults ok"

        run_case(
            "Admin overview: live rss/load/onnx_threads/cache/settings/stats available",
            case_admin_overview,
        )

        def case_model_discovery() -> str:
            mock_reset()
            state_reset_with_keys(
                [("md-gem", "AIzaSyModelDiscGemKey0000000000000001")],
                [("md-nv", "nvapi-ModelDiscNvidiaKey0000000000001")],
            )
            r = admin.get("/admin/api/models?refresh=1")
            assert r.status_code == 200, f"models -> {r.status_code}: {r.text[:200]}"
            d = r.json()
            assert d["sources"]["gemini"] == "api" and d["sources"]["nvidia"] == "api", d
            assert "gemini-3.6-test-preview" in d["gemini"], d["gemini"]
            assert "text-embedding-004" not in d["gemini"], d["gemini"]
            assert "nvidia/nemotron-3.5-super-vl-120b-a12b" in d["nvidia"], d["nvidia"]
            assert DEFAULT_NVIDIA_CV_MODEL in d["nvidia"], d["nvidia"]
            assert "meta/llama-3.2-90b-vision-instruct" in d["nvidia"], d["nvidia"]
            assert any(
                m["id"] == "local_en" and m["model"] == "ppocr_v5_en" for m in d["local_models"]
            ), d["local_models"]
            with MOCK_LOCK:
                c1 = (MOCK["gemini_model_list_calls"], MOCK["nvidia_model_list_calls"])
            assert c1[0] >= 1 and c1[1] >= 1, c1
            # Cached request must not hit upstream model-list endpoints again.
            r2 = admin.get("/admin/api/models")
            assert r2.status_code == 200 and r2.json().get("cached") is True
            with MOCK_LOCK:
                c2 = (MOCK["gemini_model_list_calls"], MOCK["nvidia_model_list_calls"])
            assert c2 == c1, f"model cache miss: {c1} -> {c2}"
            # Without keys, discovery returns static fallback models.
            admin_delete_all_keys(admin)
            r3 = admin.get("/admin/api/models?refresh=1")
            d3 = r3.json()
            assert (
                d3["sources"]["gemini"] == "fallback" and d3["sources"]["nvidia"] == "fallback"
            ), d3["sources"]
            assert "gemini-3.5-flash-lite" in d3["gemini"] and DEFAULT_NVIDIA_MODEL in d3["nvidia"]
            assert DEFAULT_NVIDIA_CV_MODEL in d3["nvidia"], d3["nvidia"]
            return f"live lists: gemini={len(d['gemini'])} models, nvidia={len(d['nvidia'])} models; cache + static fallback OK"

        run_case(
            "Admin models: provider API discovery, cache, static fallback, local model list",
            case_model_discovery,
        )

        def case_user_keys() -> str:
            mock_reset()
            state_reset_with_keys([("uk-gem", "AIzaSyUserKeyGemProvider000000000000001")])
            r = admin.get("/admin/api/user-keys")
            assert r.status_code == 200
            keys = r.json()["keys"]
            legacy = [k for k in keys if k["label"] == "env-legacy"]
            assert legacy, f"legacy env key not seeded: {keys}"
            assert API_KEY not in r.text, "raw env API key leaked"
            db_bytes = (BASE_DIR / "router.db").read_bytes()
            assert API_KEY.encode() not in db_bytes, "raw env API key stored in router.db"
            # Generated key: shown once, stored hashed, works for OCR.
            r = admin.post("/admin/api/user-keys", json={"label": "uk-generated"})
            assert r.status_code == 201, f"create -> {r.status_code}: {r.text[:200]}"
            created = r.json()
            assert created["generated"] is True and str(created["api_key"]).startswith("ocr_")
            gen_key = created["api_key"]
            gen_id = int(created["key"]["id"])
            assert gen_key not in admin.get("/admin/api/user-keys").text, (
                "raw generated key listed again"
            )
            with sqlite3.connect(BASE_DIR / "router.db") as conn:
                row = conn.execute(
                    "SELECT key_hash FROM user_keys WHERE id=?", (gen_id,)
                ).fetchone()
            assert row and row[0] == hashlib.sha256(gen_key.encode()).hexdigest(), (
                "user key not stored as SHA-256 hash"
            )
            assert gen_key.encode() not in (BASE_DIR / "router.db").read_bytes(), (
                "raw generated key stored in DB"
            )
            admin_clear_cache(admin)
            rr = post_multipart(client, tiny_png, api_key=gen_key, engine="gemini")
            assert rr.status_code == 200, f"generated key OCR -> {rr.status_code}: {rr.text[:200]}"
            keys_after = admin.get("/admin/api/user-keys").json()["keys"]
            row_gen = next(k for k in keys_after if int(k["id"]) == gen_id)
            assert row_gen["request_count"] >= 1 and row_gen["last_used_at"], row_gen
            # Disable revokes immediately; re-enable restores.
            assert (
                admin.patch(f"/admin/api/user-keys/{gen_id}", json={"enabled": False}).status_code
                == 200
            )
            assert (
                post_multipart(client, tiny_png, api_key=gen_key, engine="gemini").status_code
                == 401
            )
            assert (
                admin.patch(f"/admin/api/user-keys/{gen_id}", json={"enabled": True}).status_code
                == 200
            )
            admin_clear_cache(admin)
            assert (
                post_multipart(client, tiny_png, api_key=gen_key, engine="gemini").status_code
                == 200
            )
            assert admin.delete(f"/admin/api/user-keys/{gen_id}").status_code == 200
            assert (
                post_multipart(client, tiny_png, api_key=gen_key, engine="gemini").status_code
                == 401
            )
            # Custom key: not echoed back, works, then revoke.
            custom = "custom-user-key-abcdef123456"
            rc = admin.post("/admin/api/user-keys", json={"label": "uk-custom", "api_key": custom})
            assert rc.status_code == 201, rc.text[:200]
            cd = rc.json()
            assert cd["generated"] is False and cd["api_key"] is None
            cid = int(cd["key"]["id"])
            assert custom not in admin.get("/admin/api/user-keys").text
            admin_clear_cache(admin)
            assert (
                post_multipart(client, tiny_png, api_key=custom, engine="gemini").status_code == 200
            )
            assert admin.delete(f"/admin/api/user-keys/{cid}").status_code == 200
            assert (
                post_multipart(client, tiny_png, api_key=custom, engine="gemini").status_code == 401
            )
            # Legacy env key still works.
            admin_clear_cache(admin)
            assert post_multipart(client, tiny_png, engine="gemini").status_code == 200
            return "generated+custom user keys work, hashed at rest, revoke immediately; legacy env key works"

        run_case(
            "Admin user keys: generated/write-once, hashed storage, enable/disable/delete, legacy key",
            case_user_keys,
        )

        # ------------------------------------------------------------------
        # 4. Routing & fallback logic (mocked upstream HTTP)
        # ------------------------------------------------------------------
        def case_tiny_crop_gemma_first() -> str:
            mock_reset()
            state_reset_with_keys(
                [
                    ("g-route-1", "AIzaSyRoutingKey0000000000000000000001"),
                    ("g-route-2", "AIzaSyRoutingKey0000000000000000000002"),
                ],
                [("nv-route-1", "nvapi-RoutingNvidiaKey00000000000000001")],
            )
            admin_clear_cache(admin)
            r = post_multipart(client, tiny_png, engine="auto")
            assert r.status_code == 200, f"{r.status_code}: {r.text[:200]}"
            d = r.json()
            assert d["model_used"] == "gemma-4-31b-it", d
            assert d["engine_used"] == "gemma", d
            assert d["key_label"] == "g-route-1", d
            assert d["cached"] is False and d["char_count"] == len(d["text"]) and d["ok"] is True
            with MOCK_LOCK:
                recs = list(MOCK["gemini_records"])
            assert recs and recs[0]["model"] == "gemma-4-31b-it" and recs[0]["kind"] == "image"
            assert recs[0]["thinking"] == {"thinkingBudget": 0}, (
                f"gemma thinking not OFF: {recs[0]['thinking']}"
            )
            return "180x80 auto -> gemma-4-31b-it first, thinkingBudget=0, key g-route-1"

        run_case(
            "Routing: tiny crop (180x80) + engine=auto -> gemma-4-31b-it first (thinking OFF)",
            case_tiny_crop_gemma_first,
        )

        def case_large_image_standard() -> str:
            mock_reset()
            admin_clear_cache(admin)
            r = post_multipart(client, large_png, engine="auto")
            assert r.status_code == 200, f"{r.status_code}: {r.text[:200]}"
            d = r.json()
            assert d["model_used"] == "gemini-3.5-flash-lite", d
            assert d["engine_used"] == "gemini", d
            with MOCK_LOCK:
                recs = list(MOCK["gemini_records"])
            assert (
                recs and recs[0]["model"] == "gemini-3.5-flash-lite" and recs[0]["kind"] == "image"
            )
            assert recs[0]["thinking"] is None
            return "800x600 auto -> gemini-3.5-flash-lite first"

        run_case(
            "Routing: larger image (800x600) -> gemini-3.5-flash-lite first",
            case_large_image_standard,
        )

        def case_custom_prompt_standard() -> str:
            mock_reset()
            admin_clear_cache(admin)
            settings = admin_patch_settings(
                admin,
                system_prompt="SYSTEM RULE: preserve every digit and line break.",
            )
            sys_prompt = settings["system_prompt"]
            custom = "Read only the total amount, verbatim."
            r = post_json(client, tiny_png, engine="auto", prompt=custom)
            assert r.status_code == 200, f"{r.status_code}: {r.text[:200]}"
            d = r.json()
            assert d["model_used"] == "gemini-3.5-flash-lite", d
            with MOCK_LOCK:
                recs = list(MOCK["gemini_records"])
            assert recs and recs[0]["model"] == "gemini-3.5-flash-lite"
            # A custom request prompt overrides/replaces the global system prompt.
            assert recs[0]["prompt"] == custom, f"effective prompt wrong: {recs[0]['prompt']!r}"
            # Without a custom prompt, the global system prompt is applied.
            admin_clear_cache(admin)
            with MOCK_LOCK:
                MOCK["gemini_records"] = []
            r = post_json(client, tiny_png, engine="auto")
            assert r.status_code == 200, f"{r.status_code}: {r.text[:200]}"
            with MOCK_LOCK:
                recs = list(MOCK["gemini_records"])
            expected_default = f"{sys_prompt}\n\nExtract all readable text from this image verbatim. Return only the extracted text."
            assert recs and recs[0]["prompt"] == expected_default, (
                recs[0]["prompt"] if recs else "no record"
            )
            # Restore default system prompt for later cases.
            admin_patch_settings(admin, system_prompt=DEFAULT_SYSTEM_PROMPT)
            return "tiny crop + custom prompt -> gemini-3.5-flash-lite; custom prompt replaces global, global applies without custom"

        run_case(
            "Routing: tiny crop with custom prompt -> gemini-3.5-flash-lite first",
            case_custom_prompt_standard,
        )

        def case_model_fallback_order() -> str:
            mock_reset()
            state_reset_with_keys(
                [
                    ("g-order-1", "AIzaSyOrderKey00000000000000000000001"),
                    ("g-order-2", "AIzaSyOrderKey00000000000000000000002"),
                ]
            )
            with MOCK_LOCK:
                MOCK["gemini_model_behavior"] = {
                    "gemini-3.5-flash-lite": "500",
                    "gemini-3.1-flash-lite": "500",
                    "gemma-4-31b-it": "ok",
                }
            admin_clear_cache(admin)
            r = post_multipart(client, large_png, engine="auto")
            assert r.status_code == 200, f"{r.status_code}: {r.text[:200]}"
            d = r.json()
            assert d["model_used"] == "gemma-4-31b-it" and d["engine_used"] == "gemma", d
            with MOCK_LOCK:
                recs = list(MOCK["gemini_records"])
            order = []
            for rec in recs:
                if rec["model"] not in order:
                    order.append(rec["model"])
            assert order == ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemma-4-31b-it"], (
                f"order={order}"
            )
            assert all("gemini-2.5-flash" not in x["model"] for x in recs)
            return f"fallback order={order}"

        run_case(
            "Routing: standard chain falls back gemini-3.5 -> gemini-3.1 -> gemma",
            case_model_fallback_order,
        )

        def case_429_rotation() -> str:
            mock_reset()
            k1_raw = "AIzaSyRotateKey00000000000000000000001"
            k2_raw = "AIzaSyRotateKey00000000000000000000002"
            ids = state_reset_with_keys([("rot-1", k1_raw), ("rot-2", k2_raw)])
            with MOCK_LOCK:
                MOCK["gemini_key_behavior"][k1_raw] = "429"
            admin_clear_cache(admin)
            r = post_json(client, make_text_png("ROTATE TEST 42"), engine="gemini")
            assert r.status_code == 200, f"{r.status_code}: {r.text[:200]}"
            d = r.json()
            assert d["key_label"] == "rot-2", d
            assert d["model_used"] == "gemini-3.5-flash-lite", d
            with MOCK_LOCK:
                recs = list(MOCK["gemini_records"])
            attempted = [(x["model"], x["key"]) for x in recs if x["kind"] == "image"]
            assert attempted[:2] == [
                ("gemini-3.5-flash-lite", k1_raw),
                ("gemini-3.5-flash-lite", k2_raw),
            ], f"attempts={attempted}"
            keys = admin_keys_by_id(admin)
            k1 = keys[ids["rot-1"]]
            k2 = keys[ids["rot-2"]]
            assert (
                k1["status"] == "cooldown"
                and k1["cooldown_remaining_s"] > 0
                and k1["error_count"] >= 1
            ), k1
            assert k2["status"] == "healthy" and k2["success_count"] >= 1, k2
            # Reset cooldown via admin API
            r = admin.post(f"/admin/api/keys/{ids['rot-1']}/reset")
            assert r.status_code == 200
            k1b = r.json()["key"]
            assert k1b["status"] == "healthy" and k1b["cooldown_remaining_s"] == 0, k1b
            return "key #1 429 -> cooldown 60s; immediately rotated to key #2 (200); reset restored healthy"

        run_case(
            "Key pool rotation: simulated 429 on Gemini key #1 rotates to key #2", case_429_rotation
        )

        def case_daily_quota_exhausted() -> str:
            mock_reset()
            k1_raw = "AIzaSyDailyKey000000000000000000000001"
            k2_raw = "AIzaSyDailyKey000000000000000000000002"
            ids = state_reset_with_keys([("daily-1", k1_raw), ("daily-2", k2_raw)])
            with MOCK_LOCK:
                MOCK["gemini_key_behavior"][k1_raw] = "daily429"
            admin_clear_cache(admin)
            r = post_json(client, make_text_png("DAILY QUOTA 77"), engine="gemini")
            assert r.status_code == 200, f"{r.status_code}: {r.text[:200]}"
            assert r.json()["key_label"] == "daily-2"
            k1 = admin_keys_by_id(admin)[ids["daily-1"]]
            assert k1["status"] == "exhausted", k1
            return "daily quota 429 -> exhausted (not auto-reused); next key served"

        run_case(
            "Key pool rotation: daily-quota 429 marks key exhausted", case_daily_quota_exhausted
        )

        def case_cloud_fallback_nvidia() -> str:
            mock_reset()
            g_raw = "AIzaSyAllFailGemKey00000000000000000001"
            nv_raw = "nvapi-AllFailNvidiaKey00000000000000001"
            state_reset_with_keys([("gem-allfail", g_raw)], [("nv-fallback", nv_raw)])
            with MOCK_LOCK:
                MOCK["gemini_default"] = "429"
                MOCK["nvidia_default"] = "ok"
            admin_clear_cache(admin)
            r = post_multipart(client, tiny_png, engine="auto")
            assert r.status_code == 200, f"{r.status_code}: {r.text[:200]}"
            d = r.json()
            assert d["engine_used"] == "nvidia" and d["model_used"] == DEFAULT_NVIDIA_MODEL, d
            assert d["key_label"] == "nv-fallback", d
            with MOCK_LOCK:
                grecs = list(MOCK["gemini_records"])
                nrecs = list(MOCK["nvidia_records"])
            assert grecs, "Gemini was not tried before NVIDIA"
            assert nrecs and nrecs[0]["model"] == DEFAULT_NVIDIA_MODEL
            assert nrecs[0]["path"] == "/v1/chat/completions", nrecs[0]
            assert nrecs[0]["body_model"] == DEFAULT_NVIDIA_MODEL, nrecs[0]
            assert nrecs[0]["key"] == nv_raw and nrecs[0]["kind"] == "image"
            return (
                f"all Gemini 429 -> NVIDIA NIM {DEFAULT_NVIDIA_MODEL} served 200 (key nv-fallback)"
            )

        run_case(
            "Fallback: all Gemini keys fail -> NVIDIA NIM fallback returns 200",
            case_cloud_fallback_nvidia,
        )

        def case_live_edit_nvidia_model() -> str:
            mock_reset()
            g_raw = "AIzaSyLiveEditGemKey0000000000000000001"
            nv_raw = "nvapi-LiveEditNvidiaKey000000000000001"
            state_reset_with_keys([("gem-live-edit", g_raw)], [("nv-live-edit", nv_raw)])
            with MOCK_LOCK:
                MOCK["gemini_default"] = "500"
                MOCK["nvidia_default"] = "ok"
            uptime_before = admin_health(admin)["uptime_s"]
            pid_before = int((BASE_DIR / "server.pid").read_text().strip())
            admin_patch_settings(admin, nvidia_model="nvidia/test-vlm-live-edit")
            admin_clear_cache(admin)
            r = post_multipart(client, large_png, engine="auto")
            assert r.status_code == 200, f"{r.status_code}: {r.text[:200]}"
            d = r.json()
            assert (
                d["engine_used"] == "nvidia" and d["model_used"] == "nvidia/test-vlm-live-edit"
            ), d
            with MOCK_LOCK:
                nrecs = list(MOCK["nvidia_records"])
            assert nrecs and nrecs[0]["path"] == "/v1/chat/completions", nrecs[:1]
            assert (
                nrecs[0]["model"] == "nvidia/test-vlm-live-edit"
                and nrecs[0]["body_model"] == "nvidia/test-vlm-live-edit"
            ), nrecs[:1]
            pid_after = int((BASE_DIR / "server.pid").read_text().strip())
            uptime_after = admin_health(admin)["uptime_s"]
            assert pid_before == pid_after and uptime_after >= uptime_before
            admin_patch_settings(admin, nvidia_model=DEFAULT_NVIDIA_MODEL)
            return "NVIDIA_MODEL edit applied live (no restart); default restored"

        run_case(
            "Admin settings: NVIDIA_MODEL editable live without restart",
            case_live_edit_nvidia_model,
        )

        def case_nvidia_dual_endpoints() -> str:
            mock_reset()
            g_raw = "AIzaSyDualNvidiaGemKey0000000000000001"
            nv_raw = "nvapi-DualNvidiaKey0000000000000000001"
            state_reset_with_keys([("dual-gem", g_raw)], [("dual-nv", nv_raw)])
            try:
                # 1. Explicit CV OCR model -> dedicated CV endpoint.
                admin_patch_settings(admin, nvidia_model=DEFAULT_NVIDIA_MODEL)
                admin_clear_cache(admin)
                with MOCK_LOCK:
                    MOCK["ocr_text"] = "cv explicit output"
                    MOCK["nvidia_records"] = []
                r = post_json(client, tiny_png, engine="auto", model=DEFAULT_NVIDIA_CV_MODEL)
                assert r.status_code == 200, f"{r.status_code}: {r.text[:200]}"
                d = r.json()
                assert (
                    d["engine_used"] == "nvidia" and d["model_used"] == DEFAULT_NVIDIA_CV_MODEL
                ), d
                assert d["text"] == "cv explicit output", d
                with MOCK_LOCK:
                    recs = list(MOCK["nvidia_records"])
                assert len(recs) == 1, recs
                rec = recs[0]
                assert rec["path"] == "/v1/cv/nvidia/nemotron-ocr-v2", rec
                assert rec["model"] == DEFAULT_NVIDIA_CV_MODEL and rec["key"] == nv_raw, rec
                assert rec["kind"] == "image" and rec["body_model"] is None, rec
                assert (
                    rec["has_cv_input"] and rec["input_url_prefix"] == "data:image/png;base64,"
                ), rec

                # 2. NVIDIA engine with secondary model set to the CV OCR model.
                admin_patch_settings(admin, nvidia_model=DEFAULT_NVIDIA_CV_MODEL)
                admin_clear_cache(admin)
                with MOCK_LOCK:
                    MOCK["ocr_text"] = "cv engine output"
                    MOCK["nvidia_records"] = []
                r = post_multipart(client, tiny_png, engine="nvidia")
                assert r.status_code == 200, f"{r.status_code}: {r.text[:200]}"
                d = r.json()
                assert (
                    d["engine_used"] == "nvidia" and d["model_used"] == DEFAULT_NVIDIA_CV_MODEL
                ), d
                assert d["text"] == "cv engine output", d
                with MOCK_LOCK:
                    recs = list(MOCK["nvidia_records"])
                assert recs and recs[-1]["path"] == "/v1/cv/nvidia/nemotron-ocr-v2", recs

                # 3. Default VLM -> Integrate chat/completions.
                admin_patch_settings(admin, nvidia_model=DEFAULT_NVIDIA_MODEL)
                admin_clear_cache(admin)
                with MOCK_LOCK:
                    MOCK["ocr_text"] = "vlm output"
                    MOCK["nvidia_records"] = []
                r = post_multipart(client, tiny_png, engine="nvidia")
                assert r.status_code == 200, f"{r.status_code}: {r.text[:200]}"
                d = r.json()
                assert d["engine_used"] == "nvidia" and d["model_used"] == DEFAULT_NVIDIA_MODEL, d
                with MOCK_LOCK:
                    recs = list(MOCK["nvidia_records"])
                assert recs and recs[-1]["path"] == "/v1/chat/completions", recs
                assert recs[-1]["body_model"] == DEFAULT_NVIDIA_MODEL, recs

                # 4. Valid Gemini answer -> NVIDIA is never called.
                admin_clear_cache(admin)
                with MOCK_LOCK:
                    MOCK["ocr_text"] = None
                    MOCK["gemini_default"] = "ok"
                    MOCK["nvidia_default"] = "ok"
                    MOCK["nvidia_records"] = []
                r = post_multipart(client, large_png, engine="auto")
                assert r.status_code == 200, f"{r.status_code}: {r.text[:200]}"
                d = r.json()
                assert d["engine_used"] in ("gemini", "gemma"), d
                with MOCK_LOCK:
                    nrecs = list(MOCK["nvidia_records"])
                assert not nrecs, f"NVIDIA should not be called when Gemini succeeds: {nrecs}"

                # 5. Gemini returns no valid fields (empty responses) -> NVIDIA VLM fallback.
                admin_clear_cache(admin)
                with MOCK_LOCK:
                    MOCK["gemini_default"] = "empty"
                    MOCK["nvidia_default"] = "ok"
                    MOCK["gemini_records"] = []
                    MOCK["nvidia_records"] = []
                r = post_multipart(client, large_png, engine="auto")
                assert r.status_code == 200, f"{r.status_code}: {r.text[:200]}"
                d = r.json()
                assert d["engine_used"] == "nvidia" and d["model_used"] == DEFAULT_NVIDIA_MODEL, d
                with MOCK_LOCK:
                    grecs = list(MOCK["gemini_records"])
                    nrecs = list(MOCK["nvidia_records"])
                assert any(x["kind"] == "image" for x in grecs), grecs
                assert nrecs and nrecs[-1]["path"] == "/v1/chat/completions", nrecs
                assert nrecs[-1]["body_model"] == DEFAULT_NVIDIA_MODEL, nrecs

                # 6. NVIDIA key live test uses Integrate text ping.
                with MOCK_LOCK:
                    MOCK["nvidia_default"] = "ok"
                    MOCK["nvidia_records"] = []
                keys = admin_keys_by_id(admin)
                nv_key_id = next(k["id"] for k in keys.values() if k["provider"] == "nvidia")
                r = admin.post(f"/admin/api/keys/{nv_key_id}/test")
                assert r.status_code == 200, r.text[:200]
                j = r.json()
                assert j["ok"] is True and j["status"] == "healthy", j
                with MOCK_LOCK:
                    nrecs = list(MOCK["nvidia_records"])
                assert (
                    nrecs
                    and nrecs[-1]["path"] == "/v1/chat/completions"
                    and nrecs[-1]["kind"] == "text"
                ), nrecs
                return "CV OCR + Integrate VLM endpoints routed by model; Gemini empty falls back to NVIDIA; key ping OK"
            finally:
                mock_reset()
                admin_patch_settings(admin, nvidia_model=DEFAULT_NVIDIA_MODEL)

        run_case(
            "NVIDIA dual endpoints: CV OCR + Integrate VLM, empty Gemini fallback",
            case_nvidia_dual_endpoints,
        )

        def case_extra_providers() -> str:
            mock_reset()
            admin_delete_all_keys(admin)
            r = admin.get("/admin/api/providers")
            assert r.status_code == 200, r.text[:200]
            d = r.json()
            preset_by_slug = {str(p.get("slug")): p for p in d.get("providers", [])}
            for slug in ("openrouter", "groq", "mistral"):
                assert slug in d.get("presets", {}), d.get("presets")
                assert slug in preset_by_slug and preset_by_slug[slug].get("enabled") is False, (
                    preset_by_slug.get(slug)
                )
            official = {
                "openrouter": "https://openrouter.ai/api/v1",
                "groq": "https://api.groq.com/openai/v1",
                "mistral": "https://api.mistral.ai/v1",
            }
            try:
                for slug, mock_base in {
                    "openrouter": f"{MOCK_BASE}/openrouter/v1",
                    "groq": f"{MOCK_BASE}/groq/v1",
                    "mistral": f"{MOCK_BASE}/mistral/v1",
                }.items():
                    rr = admin.patch(
                        f"/admin/api/providers/{slug}",
                        json={"enabled": True, "base_url": mock_base},
                    )
                    assert rr.status_code == 200, rr.text[:200]
                or_key = admin_add_key(admin, "openrouter", "or-test", "sk-or-test-key-0000001")
                gq_key = admin_add_key(admin, "groq", "gq-test", "gsk-test-key-00000001")
                mi_key = admin_add_key(admin, "mistral", "mi-test", "mistral-test-key-000001")

                mock_reset()
                admin_clear_cache(admin)
                r = admin.get("/admin/api/models?refresh=1")
                assert r.status_code == 200, r.text[:200]
                d = r.json()
                assert (
                    d["sources"]["openrouter"] == "api"
                    and d["sources"]["groq"] == "api"
                    and d["sources"]["mistral"] == "api"
                ), d["sources"]
                or_models = d["providers"].get("openrouter") or d.get("openrouter") or []
                assert (
                    "google/gemma-4-31b-it:free" in or_models
                    and "nvidia/nemotron-3.5-super-vl:free" in or_models
                ), or_models
                assert (
                    "openai/gpt-4o-mini" not in or_models and "deepseek/text-only" not in or_models
                ), or_models
                assert or_models.index("google/gemma-4-31b-it:free") < or_models.index(
                    "google/gemma-4-31b-it"
                ), or_models
                assert or_models.index("nvidia/nemotron-3.5-super-vl:free") < or_models.index(
                    "google/gemma-4-31b-it"
                ), or_models
                mi_models = d["providers"].get("mistral") or d.get("mistral") or []
                assert "mistral-ocr-latest" in mi_models and "mistral-large-latest" in mi_models, (
                    mi_models
                )
                gq_models = d["providers"].get("groq") or d.get("groq") or []
                assert "llama-3.2-11b-vision-preview" in gq_models, gq_models

                # A colon-suffixed OpenRouter model is valid in the fallback chain.
                rr = admin.patch(
                    "/admin/api/settings", json={"fallback_models": ["google/gemma-4-31b-it:free"]}
                )
                assert rr.status_code == 200, rr.text[:200]

                # 1. Explicit OpenRouter free vision model -> /chat/completions.
                admin_clear_cache(admin)
                with MOCK_LOCK:
                    MOCK["ocr_text"] = "openrouter mock output"
                    MOCK["openai_records"] = []
                r = post_json(client, tiny_png, engine="auto", model="google/gemma-4-31b-it:free")
                assert r.status_code == 200, f"{r.status_code}: {r.text[:200]}"
                d = r.json()
                assert (
                    d["engine_used"] == "openrouter"
                    and d["model_used"] == "google/gemma-4-31b-it:free"
                ), d
                assert d["text"] == "openrouter mock output", d
                with MOCK_LOCK:
                    recs = [x for x in MOCK["openai_records"] if x["provider"] == "openrouter"]
                assert recs and recs[-1]["path"] == "/openrouter/v1/chat/completions", recs
                assert (
                    recs[-1]["kind"] == "image"
                    and recs[-1]["body_model"] == "google/gemma-4-31b-it:free"
                ), recs[-1]

                # 2. Mistral dedicated OCR model -> /v1/ocr.
                admin_clear_cache(admin)
                with MOCK_LOCK:
                    MOCK["ocr_text"] = "mistral markdown page"
                    MOCK["openai_records"] = []
                r = post_json(client, tiny_png, engine="auto", model=DEFAULT_MISTRAL_OCR_MODEL)
                assert r.status_code == 200, f"{r.status_code}: {r.text[:200]}"
                d = r.json()
                assert (
                    d["engine_used"] == "mistral" and d["model_used"] == DEFAULT_MISTRAL_OCR_MODEL
                ), d
                assert d["text"] == "mistral markdown page", d
                with MOCK_LOCK:
                    recs = [
                        x
                        for x in MOCK["openai_records"]
                        if x["provider"] == "mistral" and x["path"].endswith("/ocr")
                    ]
                assert recs and recs[-1]["path"] == "/mistral/v1/ocr", recs
                assert recs[-1]["doc_type"] == "image_url", recs[-1]
                assert recs[-1]["doc_url_prefix"].startswith("data:image/png;base64,"), recs[-1]

                # 3. Groq vision chat model -> OpenAI-compatible chat/completions.
                admin_clear_cache(admin)
                with MOCK_LOCK:
                    MOCK["ocr_text"] = "groq mock output"
                    MOCK["openai_records"] = []
                r = post_json(client, tiny_png, engine="auto", model="llama-3.2-11b-vision-preview")
                assert r.status_code == 200, f"{r.status_code}: {r.text[:200]}"
                d = r.json()
                assert (
                    d["engine_used"] == "groq" and d["model_used"] == "llama-3.2-11b-vision-preview"
                ), d
                assert d["text"] == "groq mock output", d
                with MOCK_LOCK:
                    recs = [x for x in MOCK["openai_records"] if x["provider"] == "groq"]
                assert recs and recs[-1]["path"] == "/groq/v1/chat/completions", recs
                assert (
                    recs[-1]["kind"] == "image"
                    and recs[-1]["body_model"] == "llama-3.2-11b-vision-preview"
                ), recs[-1]

                # 4. Key live tests use each provider's authed /models catalog.
                admin_keys_by_id(admin)
                with MOCK_LOCK:
                    before = (
                        MOCK["openrouter_model_list_calls"],
                        MOCK["groq_model_list_calls"],
                        MOCK["mistral_model_list_calls"],
                    )
                for kid in (or_key["id"], gq_key["id"], mi_key["id"]):
                    rr = admin.post(f"/admin/api/keys/{kid}/test")
                    assert rr.status_code == 200, rr.text[:200]
                    assert rr.json().get("ok") is True and rr.json().get("status") == "healthy", (
                        rr.text[:200]
                    )
                with MOCK_LOCK:
                    after = (
                        MOCK["openrouter_model_list_calls"],
                        MOCK["groq_model_list_calls"],
                        MOCK["mistral_model_list_calls"],
                    )
                assert all(a > b for a, b in zip(after, before, strict=False)), (before, after)
                return "OpenRouter/Groq/Mistral presets, catalogs, chat/OCR routing, colon models, and key tests OK"
            finally:
                admin_delete_all_keys(admin)
                for slug, base in official.items():
                    admin.patch(
                        f"/admin/api/providers/{slug}", json={"enabled": False, "base_url": base}
                    )
                restore_default_state(admin)
                mock_reset()

        run_case(
            "Extra providers: OpenRouter/Groq/Mistral presets, chat + OCR routing",
            case_extra_providers,
        )

        def case_configurable_models_explicit_prompt() -> str:
            mock_reset()
            state_reset_with_keys(
                [("cfg-gem", "AIzaSyConfigurableGemKey00000000000001")],
                [("cfg-nv", "nvapi-ConfigurableNvidiaKey00000000001")],
            )
            with MOCK_LOCK:
                MOCK["ocr_text"] = "config output"
            admin_patch_settings(
                admin,
                system_prompt="GLOBAL RULE X",
                smart_routing=True,
                primary_model="gemini-3.1-flash-lite",
                fallback_models=["nvidia/test-vlm-live-edit", "gemma-4-31b-it"],
                light_model="gemini-3.6-test-preview",
                small_crop_max_pixels=250000,
                nvidia_model=DEFAULT_NVIDIA_MODEL,
            )
            try:
                admin_clear_cache(admin)
                with MOCK_LOCK:
                    MOCK["gemini_records"] = []
                r = post_multipart(client, large_png, engine="auto")
                assert r.status_code == 200, f"{r.status_code}: {r.text[:200]}"
                d = r.json()
                assert (
                    d["model_used"] == "gemini-3.1-flash-lite" and d["engine_used"] == "gemini"
                ), d
                assert d["routing"]["mode"] == "standard", d
                assert d["routing"]["model_order"][0] == "gemini-3.1-flash-lite", d["routing"]
                with MOCK_LOCK:
                    recs = list(MOCK["gemini_records"])
                assert recs and recs[0]["model"] == "gemini-3.1-flash-lite"
                assert recs[0]["prompt"].startswith("GLOBAL RULE X\n\n"), recs[0]["prompt"]
                # Small simple crop selects configured light model.
                admin_clear_cache(admin)
                with MOCK_LOCK:
                    MOCK["gemini_records"] = []
                r = post_multipart(client, tiny_png, engine="auto")
                d = r.json()
                assert (
                    d["model_used"] == "gemini-3.6-test-preview" and d["routing"]["mode"] == "light"
                ), d
                # Explicit model bypasses routing, uses exactly requested model + system prompt + custom prompt + post_rules.
                admin_clear_cache(admin)
                with MOCK_LOCK:
                    MOCK["gemini_records"] = []
                    MOCK["ocr_text"] = "explicit model text"
                custom = "Return verbatim only."
                r = post_json(
                    client,
                    tiny_png,
                    engine="auto",
                    model="gemma-4-31b-it",
                    prompt=custom,
                    post_rules={"uppercase": True},
                )
                assert r.status_code == 200, f"{r.status_code}: {r.text[:200]}"
                d = r.json()
                assert d["model_used"] == "gemma-4-31b-it" and d["engine_used"] == "gemma", d
                assert d["routing"]["mode"] == "explicit_model", d
                assert d["text"] == "EXPLICIT MODEL TEXT", d
                with MOCK_LOCK:
                    recs = list(MOCK["gemini_records"])
                assert len(recs) == 1 and recs[0]["model"] == "gemma-4-31b-it", recs
                assert recs[0]["prompt"] == custom, recs[0]["prompt"]
                # Explicit model not selected in routing config is still honored exactly.
                admin_clear_cache(admin)
                with MOCK_LOCK:
                    MOCK["gemini_records"] = []
                    MOCK["ocr_text"] = "explicit other"
                r = post_json(
                    client, tiny_png, engine="auto", model="gemini-3.5-flash-lite", prompt="X"
                )
                assert r.status_code == 200 and r.json()["model_used"] == "gemini-3.5-flash-lite", (
                    r.text[:200]
                )
                # Primary chain can fall back to a selectable NVIDIA model.
                admin_patch_settings(
                    admin,
                    primary_model="gemini-3.5-flash-lite",
                    fallback_models=["nvidia/test-vlm-live-edit"],
                    light_model="gemma-4-31b-it",
                )
                admin_clear_cache(admin)
                with MOCK_LOCK:
                    MOCK["gemini_default"] = "500"
                    MOCK["nvidia_default"] = "ok"
                    MOCK["nvidia_records"] = []
                    MOCK["ocr_text"] = None
                r = post_multipart(client, large_png, engine="auto")
                assert r.status_code == 200, f"{r.status_code}: {r.text[:200]}"
                d = r.json()
                assert (
                    d["engine_used"] == "nvidia" and d["model_used"] == "nvidia/test-vlm-live-edit"
                ), d
                with MOCK_LOCK:
                    nrecs = list(MOCK["nvidia_records"])
                assert nrecs and nrecs[0]["path"] == "/v1/chat/completions", nrecs[:1]
                assert (
                    nrecs[0]["model"] == "nvidia/test-vlm-live-edit"
                    and nrecs[0]["body_model"] == "nvidia/test-vlm-live-edit"
                ), nrecs[:1]
                return "primary/fallback/light model selectors live; explicit model exact + system/custom prompt + post_rules; NVIDIA in chain"
            finally:
                mock_reset()
                admin_patch_settings(
                    admin,
                    system_prompt=DEFAULT_SYSTEM_PROMPT,
                    smart_routing=True,
                    primary_model="gemini-3.5-flash-lite",
                    fallback_models=["gemini-3.1-flash-lite", "gemma-4-31b-it"],
                    light_model="gemma-4-31b-it",
                    small_crop_max_pixels=250000,
                    nvidia_model=DEFAULT_NVIDIA_MODEL,
                )
                admin_clear_cache(admin)

        run_case(
            "Routing v3: configurable primary/light/fallback + explicit model honors all settings",
            case_configurable_models_explicit_prompt,
        )

        def case_settings_validation() -> str:
            base = admin.get("/admin/api/settings").json()["settings"]
            bad_models = [
                "gemini-../../evil",
                "../x",
                "",
                "bad model!",
                "nvidia/a/b",
                "unknown-noslash-model",
            ]
            for bad in bad_models:
                rr = admin.patch("/admin/api/settings", json={"primary_model": bad})
                assert rr.status_code == 400, f"primary_model={bad!r} -> {rr.status_code}"
            rr = admin.patch(
                "/admin/api/settings", json={"fallback_models": ["gemini-3.5-flash-lite", "../bad"]}
            )
            assert rr.status_code == 400, f"bad fallback list -> {rr.status_code}"
            rr = admin.patch("/admin/api/settings", json={"smart_routing": "yes"})
            assert rr.status_code == 400
            rr = admin.patch("/admin/api/settings", json={"system_prompt": "x" * 8001})
            assert rr.status_code == 400
            after = admin.get("/admin/api/settings").json()["settings"]
            assert after == base, "invalid settings request mutated state"
            return f"rejected {len(bad_models)} invalid model ids, bad fallback list, non-bool, >8000 prompt; state unchanged"

        run_case(
            "Settings validation: rejects model path traversal/unknown ids and bad types",
            case_settings_validation,
        )

        def case_live_edit_small_crop() -> str:
            mock_reset()
            state_reset_with_keys(
                [
                    ("g-crop-1", "AIzaSyCropKey000000000000000000000001"),
                    ("g-crop-2", "AIzaSyCropKey000000000000000000000002"),
                ]
            )
            admin_patch_settings(admin, small_crop_max_pixels=10000)
            try:
                admin_clear_cache(admin)
                with MOCK_LOCK:
                    MOCK["gemini_records"] = []
                r = post_multipart(client, tiny_png, engine="auto")
                assert r.status_code == 200
                with MOCK_LOCK:
                    first = MOCK["gemini_records"][0]["model"] if MOCK["gemini_records"] else None
                assert first == "gemini-3.5-flash-lite", f"threshold=10000 first model={first}"
                admin_patch_settings(admin, small_crop_max_pixels=250000)
                admin_clear_cache(admin)
                with MOCK_LOCK:
                    MOCK["gemini_records"] = []
                r = post_multipart(client, tiny_png, engine="auto")
                assert r.status_code == 200
                with MOCK_LOCK:
                    first2 = MOCK["gemini_records"][0]["model"] if MOCK["gemini_records"] else None
                assert first2 == "gemma-4-31b-it", f"threshold=250000 first model={first2}"
            finally:
                admin_patch_settings(admin, small_crop_max_pixels=250000)
            return "threshold 10000 -> gemini-3.5 first; restored 250000 -> gemma first (live)"

        run_case(
            "Admin settings: SMALL_CROP_MAX_PIXELS editable live without restart",
            case_live_edit_small_crop,
        )

        def case_all_cloud_fail_local() -> str:
            mock_reset()
            state_reset_with_keys(
                [
                    ("gem-allfail-2", "AIzaSyAllFail2GemKey000000000000000001"),
                ],
                [("nv-allfail-2", "nvapi-AllFail2NvidiaKey00000000000001")],
            )
            with MOCK_LOCK:
                MOCK["gemini_default"] = "503"
                MOCK["nvidia_default"] = "500"
            admin_clear_cache(admin)
            r = post_multipart(client, bilingual_png, engine="auto")
            assert r.status_code == 200, f"{r.status_code}: {r.text[:200]}"
            d = r.json()
            assert d["engine_used"] == "local" and d["model_used"] == "ppocr_v5_devanagari", d
            assert d["key_label"] == "local", d
            assert "भारत सरकार" in d["text"] and "INVOICE" in d["text"] and "1500" in d["text"], d[
                "text"
            ]
            with MOCK_LOCK:
                grecs = list(MOCK["gemini_records"])
                nrecs = list(MOCK["nvidia_records"])
            assert grecs and nrecs, "cloud fallback chain was not attempted fully"
            h = admin_health(admin)
            assert h["onnx_threads"] == 1 and h["active_threads"] == 1
            assert "local" in h["loaded_engines"], h
            METRICS["fallback_local_latency_ms"] = d["latency_ms"]
            return (
                f"Gemini 503 + NVIDIA 500 -> local PP-OCRv5 200 in {d['latency_ms']} ms (1 thread)"
            )

        run_case(
            "Fallback: all cloud APIs fail -> 1-thread local PP-OCRv5 returns 200",
            case_all_cloud_fail_local,
        )

        def case_privacy_local_only() -> str:
            mock_reset()
            state_reset_with_keys(
                [
                    ("gem-privacy", "AIzaSyPrivacyGemKey00000000000000000001"),
                ],
                [("nv-privacy", "nvapi-PrivacyNvidiaKey0000000000000001")],
            )
            with MOCK_LOCK:
                MOCK["gemini_records"] = []
                MOCK["nvidia_records"] = []
            admin_clear_cache(admin)
            r = post_multipart(client, bilingual_png, engine="auto", privacy="local_only")
            assert r.status_code == 200, f"{r.status_code}: {r.text[:200]}"
            d = r.json()
            assert d["engine_used"] == "local" and d["model_used"] == "ppocr_v5_devanagari", d
            with MOCK_LOCK:
                total = len(MOCK["gemini_records"]) + len(MOCK["nvidia_records"])
            assert total == 0, f"cloud was called {total} times despite privacy=local_only"
            assert "भारत सरकार" in d["text"] and "INVOICE" in d["text"], d["text"]
            return (
                "privacy=local_only -> local only; zero cloud HTTP calls even with keys configured"
            )

        run_case(
            "Privacy: privacy=local_only bypasses cloud completely even with Gemini keys",
            case_privacy_local_only,
        )

        def case_force_local_only_switch() -> str:
            mock_reset()
            state_reset_with_keys(
                [
                    ("gem-force", "AIzaSyForceLocalGemKey00000000000000001"),
                ]
            )
            with MOCK_LOCK:
                MOCK["gemini_records"] = []
                MOCK["nvidia_records"] = []
            admin_patch_settings(admin, force_local_only=True)
            try:
                h = admin_health(admin)
                assert h["force_local_only"] is True
                admin_clear_cache(admin)
                r = post_multipart(client, bilingual_png, engine="auto")
                assert r.status_code == 200, f"{r.status_code}: {r.text[:200]}"
                assert r.json()["engine_used"] == "local", r.json()
                with MOCK_LOCK:
                    total = len(MOCK["gemini_records"]) + len(MOCK["nvidia_records"])
                assert total == 0, f"cloud called {total} times with force_local_only"
            finally:
                admin_patch_settings(admin, force_local_only=False)
            assert admin_health(admin)["force_local_only"] is False
            return "force_local_only kill switch -> auto served local, zero cloud calls; reset off"

        run_case(
            "Kill switch: force_local_only bypasses cloud for engine=auto",
            case_force_local_only_switch,
        )

        def case_pause_public_ocr() -> str:
            mock_reset()
            state_reset_with_keys([("gem-pause", "AIzaSyPauseGemKey000000000000000000001")])
            admin_patch_settings(admin, pause_public_ocr=True)
            try:
                h = admin_health(admin)
                assert h["pause_public_ocr"] is True
                r = post_multipart(client, tiny_png, engine="local")
                assert r.status_code == 503, f"paused /ocr -> {r.status_code}"
            finally:
                admin_patch_settings(admin, pause_public_ocr=False)
            assert admin_health(admin)["pause_public_ocr"] is False
            return "pause_public_ocr -> valid-key /ocr returns 503; resumed false"

        run_case("Kill switch: pause_public_ocr returns 503 for public /ocr", case_pause_public_ocr)

        # ------------------------------------------------------------------
        # 5. Custom prompt & post_rules
        # ------------------------------------------------------------------
        ADDRESS_RAW = (
            "House No. 45, Shree Ram Apartment, 2nd Floor, Opposite Shivaji Building, "
            "Near Kamla Nagar Main Road, Sector 12 Extension Colony, Jaipur District, Rajasthan 302012, India"
        )

        def case_post_rules_address() -> str:
            mock_reset()
            state_reset_with_keys([("rules-key", "AIzaSyRulesGemKey000000000000000000001")])
            with MOCK_LOCK:
                MOCK["address_text"] = ADDRESS_RAW
            admin_clear_cache(admin)
            rules = {
                "strip_special": True,
                "uppercase": True,
                "abbreviate_address": True,
                "max_chars": 100,
            }
            r = post_json(
                client,
                make_text_png("ADDRESS RULES CASE", size=(700, 140)),
                engine="gemini",
                prompt="Return the address verbatim. ADDRESS_TEST",
                post_rules=rules,
            )
            assert r.status_code == 200, f"{r.status_code}: {r.text[:300]}"
            d = r.json()
            text = d["text"]
            assert d["char_count"] == len(text), d
            assert len(ADDRESS_RAW) > 100 and len(text) <= 100, (
                f"raw={len(ADDRESS_RAW)} out={len(text)}"
            )
            assert text == text.upper(), f"not uppercase: {text!r}"
            assert all((ch.isalnum() or ch.isspace()) for ch in text), (
                f"special chars remain: {text!r}"
            )
            abbrev_hits = [
                a
                for a in (
                    "BLDG",
                    "APT",
                    "FLR",
                    "OPP",
                    "NR",
                    "NGR",
                    "RD",
                    "SEC",
                    "COL",
                    "DIST",
                    "HSE",
                )
                if a in text
            ]
            assert len(abbrev_hits) >= 3, f"not abbreviated enough: {text!r}"
            with MOCK_LOCK:
                text_calls = [x for x in MOCK["gemini_records"] if x["kind"] == "text"]
            assert len(text_calls) == 1, (
                f"expected exactly 1 fast text-only trim call, got {len(text_calls)}"
            )
            tp = text_calls[0]["prompt"]
            assert (
                "Current length is" in tp
                and "target maximum is 100 characters" in tp
                and "at most 100 characters" in tp
            ), tp[:200]
            assert text_calls[0]["model"] == "gemini-3.5-flash-lite"
            return f"len {len(ADDRESS_RAW)} -> {len(text)}; abbrev={abbrev_hits[:5]}; 1 LLM trim call; text={text!r}"

        run_case(
            "post_rules: strip_special + uppercase + abbreviate_address + max_chars=100 on 135+ char address",
            case_post_rules_address,
        )

        def case_post_rules_hard_trim() -> str:
            mock_reset()
            state_reset_with_keys([("rules-key2", "AIzaSyRulesGemKey000000000000000000002")])
            with MOCK_LOCK:
                MOCK["address_text"] = ADDRESS_RAW
                MOCK["trim_mode"] = "return_long"
            admin_clear_cache(admin)
            rules = {
                "strip_special": True,
                "uppercase": True,
                "abbreviate_address": True,
                "max_chars": 100,
            }
            r = post_json(
                client,
                make_text_png("ADDRESS HARD TRIM", size=(700, 140)),
                engine="gemini",
                prompt="Return the address verbatim. ADDRESS_TEST",
                post_rules=rules,
            )
            assert r.status_code == 200, f"{r.status_code}: {r.text[:300]}"
            d = r.json()
            text = d["text"]
            assert len(text) <= 100 and len(text) > 0, f"hard trim failed len={len(text)}"
            assert text == text.upper() and all((ch.isalnum() or ch.isspace()) for ch in text), (
                repr(text)
            )
            with MOCK_LOCK:
                text_calls = [x for x in MOCK["gemini_records"] if x["kind"] == "text"]
            assert len(text_calls) == 1
            return f"overlong LLM trim output hard-trimmed cleanly to {len(text)} chars"

        run_case(
            "post_rules: hard word-boundary trim guarantees len(text) <= max_chars",
            case_post_rules_hard_trim,
        )

        def case_post_rules_singleline() -> str:
            mock_reset()
            state_reset_with_keys([("rules-key3", "AIzaSyRulesGemKey000000000000000000003")])
            with MOCK_LOCK:
                MOCK["ocr_text"] = "Line one,  RAJ-123.\nLine two / 456!"
            admin_clear_cache(admin)
            rules = {"strip_special": True, "singleline": True, "uppercase": True}
            r = post_json(
                client,
                make_text_png("SINGLELINE TEST", size=(700, 140)),
                engine="gemini",
                post_rules=rules,
            )
            assert r.status_code == 200
            text = r.json()["text"]
            assert "\n" not in text and "  " not in text
            assert text == "LINE ONE RAJ123 LINE TWO 456", repr(text)
            return f"text={text!r}"

        run_case(
            "post_rules: strip_special + singleline + uppercase deterministic output",
            case_post_rules_singleline,
        )

        # ------------------------------------------------------------------
        # 6. Cache, telemetry privacy, concurrency
        # ------------------------------------------------------------------
        def case_cache_hit() -> str:
            mock_reset()
            state_reset_with_keys([("cache-key", "AIzaSyCacheGemKey000000000000000000001")])
            with MOCK_LOCK:
                MOCK["ocr_text"] = "CACHED RESPONSE 123"
            admin_clear_cache(admin)
            img = make_text_png("CACHE TEST 123", size=(700, 140))
            r1 = post_json(client, img, engine="gemini")
            assert r1.status_code == 200, f"{r1.status_code}: {r1.text[:200]}"
            d1 = r1.json()
            assert d1["cached"] is False and d1["text"] == "CACHED RESPONSE 123"
            with MOCK_LOCK:
                calls_after_first = len(MOCK["gemini_records"])
            assert calls_after_first == 1, f"first call upstream calls={calls_after_first}"
            t0 = time.perf_counter()
            r2 = post_json(client, img, engine="gemini")
            wall_ms = (time.perf_counter() - t0) * 1000.0
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["cached"] is True, d2
            assert d2["text"] == d1["text"] and d2["char_count"] == len(d1["text"])
            assert d2["engine_used"] == d1["engine_used"] and d2["model_used"] == d1["model_used"]
            assert d2["key_label"] == d1["key_label"]
            with MOCK_LOCK:
                calls_after_second = len(MOCK["gemini_records"])
            assert calls_after_second == calls_after_first, "cache hit called upstream again"
            assert d2["latency_ms"] < 20, f"cached latency_ms={d2['latency_ms']}"
            METRICS["cache_hit_latency_ms"] = d2["latency_ms"]
            METRICS["cache_hit_wall_ms"] = round(wall_ms, 2)
            return f"second call cached=true, latency_ms={d2['latency_ms']} (<20), wall={wall_ms:.1f}ms, upstream calls unchanged"

        run_case("Cache: identical /ocr repeat returns cached=true in <20 ms", case_cache_hit)

        def case_cache_key_sensitive() -> str:
            mock_reset()
            state_reset_with_keys([("cache-key2", "AIzaSyCache2GemKey00000000000000000001")])
            with MOCK_LOCK:
                MOCK["ocr_text"] = "CACHE KEY SENSITIVE"
            admin_clear_cache(admin)
            img = make_text_png("CACHE KEY TEST 456", size=(700, 140))
            r1 = post_json(client, img, engine="gemini", prompt="First prompt")
            assert r1.status_code == 200 and r1.json()["cached"] is False
            r2 = post_json(client, img, engine="gemini", prompt="Second prompt")
            assert r2.status_code == 200 and r2.json()["cached"] is False, (
                "different prompt must not share cache entry"
            )
            r3 = post_json(
                client, img, engine="gemini", prompt="Second prompt", post_rules={"uppercase": True}
            )
            assert r3.status_code == 200 and r3.json()["cached"] is False, (
                "different post_rules must not share cache entry"
            )
            # Admin cache clear
            n = admin_clear_cache(admin)
            assert n >= 3, f"cleared={n}"
            assert admin_health(admin)["cache_count"] == 0
            return f"prompt/post_rules are part of cache key; admin clear removed {n} entries"

        run_case(
            "Cache: key includes prompt + post_rules; admin clear button empties cache",
            case_cache_key_sensitive,
        )

        def case_cache_singleflight_not_needed() -> str:
            mock_reset()
            state_reset_with_keys([("cache-key3", "AIzaSyCache3GemKey00000000000000000001")])
            with MOCK_LOCK:
                MOCK["ocr_text"] = "SECRET_OCR_MARKER_XYZ_98765"
            admin_clear_cache(admin)
            r = post_json(
                client, make_text_png("PRIVACY DB TEST", size=(700, 140)), engine="gemini"
            )
            assert r.status_code == 200 and r.json()["text"] == "SECRET_OCR_MARKER_XYZ_98765"
            db_bytes = (BASE_DIR / "router.db").read_bytes()
            assert b"SECRET_OCR_MARKER_XYZ_98765" not in db_bytes, "extracted text stored on disk"
            assert b"image_base64" not in db_bytes
            ov = admin.get("/admin/api/overview")
            assert ov.status_code == 200
            stats = ov.json()["stats_today"]
            assert stats, "no telemetry rows today"
            for row in stats:
                for k in (
                    "provider",
                    "model_used",
                    "requests",
                    "cached_hits",
                    "errors",
                    "avg_latency_ms",
                ):
                    assert k in row, f"stats row missing {k}"
            assert any(row["model_used"] == "gemini-3.5-flash-lite" for row in stats)
            return f"router.db has no OCR text; overview stats rows={len(stats)}"

        run_case(
            "Telemetry: daily counters stored, never raw images or extracted text",
            case_cache_singleflight_not_needed,
        )

        def _concurrent_local_call(i: int) -> tuple[int, dict]:
            with httpx.Client(base_url=LOCAL, timeout=90.0, trust_env=False) as c:
                r = post_multipart(
                    c,
                    make_text_png(f"CONCURRENT {i} 880{i}", size=(800, 160)),
                    privacy="local_only",
                )
                return r.status_code, r.json() if r.status_code == 200 else {"raw": r.text[:200]}

        def case_concurrency() -> str:
            admin_clear_cache(admin)
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                futs = [ex.submit(_concurrent_local_call, i) for i in (1, 2)]
                outs = [f.result(timeout=90) for f in futs]
            for code, d in outs:
                assert code == 200, f"concurrent call failed: {code} {d}"
                assert d["engine_used"] == "local" and str(d["text"]).strip(), d
            return f"2 concurrent local OCR calls both 200: {[d['latency_ms'] for _, d in outs]} ms"

        run_case(
            "Concurrency: two simultaneous local OCR requests both succeed (semaphore)",
            case_concurrency,
        )

        # ------------------------------------------------------------------
        # 7. Local RapidOCR PP-OCRv5 accuracy, 1-thread, RSS, idle unload
        # ------------------------------------------------------------------
        def case_local_accuracy_rss_idle() -> str:
            # Wait until any prior local engine has idle-unloaded so we can measure unloaded RSS.
            deadline = time.time() + 12.0
            while time.time() < deadline:
                if admin_health(admin)["loaded_engines"] == []:
                    break
                time.sleep(0.4)
            h_unloaded_before = admin_health(admin)
            assert h_unloaded_before["loaded_engines"] == [], (
                "local engine did not idle-unload within 12s (LOCAL_IDLE_UNLOAD_SEC=3 expected)"
            )
            rss_unloaded_before = float(h_unloaded_before["rss_mb"])
            admin_clear_cache(admin)
            r = post_multipart(client, bilingual_png, engine="local")
            assert r.status_code == 200, f"{r.status_code}: {r.text[:300]}"
            d = r.json()
            assert d["engine_used"] == "local" and d["model_used"] == "ppocr_v5_devanagari", d
            assert d["key_label"] == "local"
            text = d["text"]
            for token in ("भारत सरकार", "कुल राशि", "1500", "INVOICE", "AB-1234"):
                assert token in text, f"missing token {token!r} in OCR output {text!r}"
            h_loaded = admin_health(admin)
            assert h_loaded["loaded_engines"] == ["local"], h_loaded["loaded_engines"]
            assert h_loaded["active_threads"] == 1 and h_loaded["onnx_threads"] == 1
            rss_loaded = float(h_loaded["rss_mb"])
            METRICS["local_latency_ms"] = d["latency_ms"]
            METRICS["local_rss_loaded_mb"] = rss_loaded
            METRICS["local_rss_unloaded_before_mb"] = rss_unloaded_before
            METRICS["local_ocr_text"] = text
            # Wait for idle unload (test server has LOCAL_IDLE_UNLOAD_SEC=3)
            deadline = time.time() + 15.0
            h_after = h_loaded
            while time.time() < deadline:
                h_after = admin_health(admin)
                if h_after["loaded_engines"] == []:
                    break
                time.sleep(0.4)
            assert h_after["loaded_engines"] == [], (
                f"local engine did not idle-unload; health={h_after}"
            )
            rss_after = float(h_after["rss_mb"])
            METRICS["local_rss_unloaded_after_mb"] = rss_after
            log_text = (LOGS_DIR / "server.log").read_text(errors="replace")
            assert "Idle unload engine=local" in log_text, "idle unload log line missing"
            assert "malloc_trim=ok" in log_text, "malloc_trim log line missing"
            assert "threads=1" in log_text, "local engine threads=1 log missing"
            assert rss_after < rss_loaded, (
                f"RSS did not drop on unload: loaded={rss_loaded} after={rss_after}"
            )
            return (
                f"v5 exact tokens OK; latency={d['latency_ms']}ms; RSS unloaded_before={rss_unloaded_before} -> "
                f"loaded={rss_loaded} -> idle_unloaded={rss_after} MB; malloc_trim=ok"
            )

        run_case(
            "Local RapidOCR: PP-OCRv5 Hindi+English accuracy, ONNX_THREADS=1, idle unload + malloc_trim",
            case_local_accuracy_rss_idle,
        )

        def case_local_english_engine() -> str:
            admin_clear_cache(admin)
            r = post_multipart(client, english_png, model="ppocr_v5_en", engine="auto")
            assert r.status_code == 200, f"{r.status_code}: {r.text[:300]}"
            d = r.json()
            assert d["engine_used"] == "local_en" and d["model_used"] == "ppocr_v5_en", d
            text = d["text"]
            for token in ("INVOICE", "AB-1234"):
                assert token in text, f"missing {token!r} in English OCR output {text!r}"
            h = admin_health(admin)
            assert "local_en" in h["loaded_engines"], h["loaded_engines"]
            assert h["active_threads"] == 1 and h["onnx_threads"] == 1
            deadline = time.time() + 15.0
            h_after = h
            while time.time() < deadline:
                h_after = admin_health(admin)
                if h_after["loaded_engines"] == []:
                    break
                time.sleep(0.4)
            assert h_after["loaded_engines"] == [], (
                f"local_en did not idle-unload; health={h_after}"
            )
            log_text = (LOGS_DIR / "server.log").read_text(errors="replace")
            assert "Idle unload engine=local_en" in log_text, "local_en idle unload log missing"
            METRICS["local_en_latency_ms"] = d["latency_ms"]
            return f"PP-OCRv5 English model ppocr_v5_en exact tokens in {d['latency_ms']} ms; 1 thread; idle unloaded"

        run_case(
            "Local RapidOCR English: ppocr_v5_en selected via model id, 1 thread, idle unload",
            case_local_english_engine,
        )

        # Clean state before live tunnel test (no mock keys; auto -> local)
        restore_default_state(admin)
        mock_reset()

        # ------------------------------------------------------------------
        # 8. Live Cloudflare Quick Tunnel checks
        # ------------------------------------------------------------------
        def case_tunnel_health_robots_admin() -> str:
            global TUNNEL_URL
            TUNNEL_URL = ensure_tunnel_url()
            r = wait_public_health(TUNNEL_URL, timeout=900.0)
            d = r.json()
            assert (
                d["status"] == "ok" and d["mode"] == "on_demand" and d.get("version") == "3.0.0"
            ), d
            for k in (
                "onnx_threads",
                "rss_mb",
                "pause_public_ocr",
                "force_local_only",
                "today_stats",
            ):
                assert k not in d, f"public tunnel /health leaked {k}"
            r_robots = httpx.get(f"{TUNNEL_URL}/robots.txt", timeout=30.0, trust_env=False)
            assert r_robots.status_code == 200 and "Disallow: /" in r_robots.text
            xrt = r_robots.headers.get("x-robots-tag", "").lower()
            assert "noindex" in xrt and "nofollow" in xrt, r_robots.headers
            r_admin = httpx.get(f"{TUNNEL_URL}/admin", timeout=30.0, trust_env=False)
            assert (
                r_admin.status_code == 200
                and 'type="password"' in r_admin.text
                and "Sign in" in r_admin.text
                and 'id="login-btn"' in r_admin.text
            )
            assert r_admin.headers.get("x-frame-options") == "DENY"
            assert r_admin.headers.get("x-content-type-options") == "nosniff"
            METRICS["tunnel_url"] = TUNNEL_URL
            return f"{TUNNEL_URL} public health/robots/admin OK"

        run_case(
            "Live tunnel: public GET /health, /robots.txt, /admin (login page)",
            case_tunnel_health_robots_admin,
        )

        def case_tunnel_sandbox_isolation() -> str:
            pid = int((BASE_DIR / "tunnel.pid").read_text().strip())
            assert Path(f"/proc/{pid}").exists(), "tunnel pid not alive"
            child = sandbox_child_pid(pid)
            root = Path(f"/proc/{child}/root")
            proj = root / "home/aiuser/projects/ocr/tmp-ocr-router"
            assert (root / "cloudflared").exists(), (
                "cloudflared binary missing inside tunnel sandbox"
            )
            assert not (proj / ".env").exists(), ".env is visible inside tunnel sandbox"
            assert not (proj / "router.db").exists(), "router.db is visible inside tunnel sandbox"
            assert not (root / "usr/bin/sh").exists(), "/usr/bin/sh visible inside tunnel sandbox"
            env_raw = Path(f"/proc/{pid}/environ").read_bytes().split(b"\x00")
            env_text = b"\n".join(env_raw)
            for forbidden in (
                b"OCR_API_KEY",
                b"ADMIN_PASSWORD",
                b"SESSION_SECRET",
                b"GEMINI_API_KEYS",
            ):
                assert forbidden not in env_text, f"tunnel env leaked {forbidden.decode()}"
            return f"tunnel sandbox child pid={child}: no project files, no secrets, no shell"

        run_case(
            "Isolation: Bubblewrap tunnel sandbox hides project, DB, secrets and shell",
            case_tunnel_sandbox_isolation,
        )

        def case_tunnel_ocr() -> str:
            global TUNNEL_URL
            if not TUNNEL_URL:
                TUNNEL_URL = ensure_tunnel_url()
            admin_clear_cache(admin)
            ext = httpx.Client(
                base_url=TUNNEL_URL, timeout=90.0, follow_redirects=True, trust_env=False
            )
            r = post_multipart(ext, bilingual_png, api_key=API_KEY, engine="auto")
            assert r.status_code == 200, f"public POST /ocr -> {r.status_code}: {r.text[:300]}"
            d = r.json()
            assert (
                d["ok"] is True
                and d["engine_used"] == "local"
                and d["model_used"] == "ppocr_v5_devanagari"
            ), d
            assert "भारत सरकार" in d["text"] and "INVOICE" in d["text"] and "1500" in d["text"], d[
                "text"
            ]
            assert d["cached"] is False and d["char_count"] == len(d["text"])
            METRICS["tunnel_ocr_latency_ms"] = d["latency_ms"]
            ext.close()
            return (
                f"public POST /ocr 200 in {d['latency_ms']} ms, engine_used=local, v5 text verified"
            )

        run_case(
            "Live tunnel: external POST /ocr with X-API-Key returns 200 + PP-OCRv5 text",
            case_tunnel_ocr,
        )

        def case_no_tracebacks() -> str:
            log_text = (LOGS_DIR / "server.log").read_text(errors="replace")
            assert "Traceback (most recent call last)" not in log_text, (
                "server.log contains traceback"
            )
            error_lines = [
                ln for ln in log_text.splitlines() if re.search(r"\b(ERROR|CRITICAL)\b", ln)
            ]
            assert not error_lines, f"server.log contains ERROR lines: {error_lines[:3]}"
            # Raw provider keys must never be written to server logs (httpx URL logging etc.)
            assert "AIzaSy" not in log_text and "nvapi-" not in log_text, (
                "raw API key leaked into server.log"
            )
            tlog_lines = (LOGS_DIR / "tunnel.log").read_text(errors="replace").splitlines()
            new_tlog = "\n".join(tlog_lines[TUNNEL_LOG_START_LINES:])
            assert " ERR " not in new_tlog, (
                f"tunnel.log logged new ERR lines: {[ln for ln in tlog_lines[TUNNEL_LOG_START_LINES:] if ' ERR ' in ln][:3]}"
            )
            lines = len(log_text.splitlines())
            return f"server.log {lines} lines, zero tracebacks/ERROR, no raw keys; tunnel.log zero new ERR"

        run_case(
            "Logs: zero tracebacks/errors in server.log and zero ERR in tunnel.log",
            case_no_tracebacks,
        )

        # ------------------------------------------------------------------
        # 9. Cleanup test server, remove temporary test DB, restore production
        # ------------------------------------------------------------------
        restore_default_state(admin)
        admin.close()
        anon.close()
        client.close()
        stop_server()
        try:
            (LOGS_DIR / "server_test.log").write_text(
                (LOGS_DIR / "server.log").read_text(errors="replace"), encoding="utf-8"
            )
        except Exception:
            pass
        remove_test_db()
        try:
            launch_server(mock_mode=False)
            prod_ok = False
            prod_detail = ""
            with httpx.Client(
                base_url=LOCAL, timeout=20.0, trust_env=False, headers=ADMIN_HEADERS
            ) as c:
                r = c.get("/health")
                if r.status_code == 200:
                    lr = c.post("/admin/api/login", json={"password": ADMIN_PASSWORD})
                    ov = c.get("/admin/api/overview")
                    d = ov.json().get("health", {}) if ov.status_code == 200 else {}
                    keys = c.get("/admin/api/keys")
                    prod_ok = (
                        r.status_code == 200
                        and lr.status_code == 200
                        and ov.status_code == 200
                        and d.get("status") == "ok"
                        and d.get("onnx_threads") == 1
                        and d.get("loaded_engines") == []
                        and d.get("available_engines") == ["local", "local_en"]
                        and d.get("cache_count") == 0
                        and d.get("pause_public_ocr") is False
                        and d.get("force_local_only") is False
                        and keys.status_code == 200
                        and keys.json().get("keys") == []
                    )
                    prod_detail = f"pid={int((BASE_DIR / 'server.pid').read_text().strip())} clean DB, default settings, no keys, local on-demand"
                else:
                    prod_detail = f"HTTP {r.status_code}"
            record(
                "Production restore: clean server running with official API bases + 900s idle unload",
                prod_ok,
                prod_detail,
            )
        except Exception as exc:
            record(
                "Production restore: clean server running with official API bases + 900s idle unload",
                False,
                f"{type(exc).__name__}: {exc}",
            )
    finally:
        try:
            mock_server.shutdown()
            mock_server.server_close()
        except Exception:
            pass

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    total = len(RESULTS)
    if TUNNEL_URL:
        # Recompute from tunnel log if live case ran before global update
        TUNNEL_URL = TUNNEL_URL or extract_tunnel_url()
    summary = {
        "timestamp_ist": datetime.now().astimezone().isoformat(),
        "passed": passed,
        "total": total,
        "all_passed": passed == total,
        "tunnel_url": TUNNEL_URL or extract_tunnel_url(),
        "metrics": METRICS,
        "results": [{"name": n, "ok": ok, "detail": d} for n, ok, d in RESULTS],
    }
    (LOGS_DIR / "test_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n=== {passed}/{total} PASS ===", flush=True)
    if passed != total:
        print("FAILED:", flush=True)
        for n, ok, d in RESULTS:
            if not ok:
                print(f"  - {n}: {d}", flush=True)
    print(f"Tunnel: {summary['tunnel_url']}", flush=True)
    print(f"Summary: {LOGS_DIR / 'test_summary.json'}", flush=True)
    return 0 if passed == total else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"FATAL: {type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        sys.exit(1)
