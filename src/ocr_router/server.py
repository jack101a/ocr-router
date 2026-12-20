#!/usr/bin/env python3
"""API-First OCR Router Server v4.0 + Admin Dashboard.

Universal OCR gateway with Indra OCR (1-CPU subprocess worker) as the default
local engine, lazy PaddleOCR EN/HI fallback, and optional cloud vision routing.
"""

from __future__ import annotations

import asyncio
import base64
import ctypes
import gc
import hashlib
import hmac
import io
import json
import logging
import os
import re
import secrets
import signal
import sqlite3
import sys
import tempfile
import threading
import time
import unicodedata
from collections import OrderedDict
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

# Permanent 1-thread mode: must be set BEFORE importing numpy/onnxruntime/cv2.
for _thread_env in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_env] = "1"

BASE_DIR = Path(__file__).resolve().parents[2]
PKG_DIR = Path(__file__).resolve().parent
STATIC_ADMIN_DIR = PKG_DIR / "static" / "admin"
MODELS_DIR = Path(os.environ.get("OCR_MODELS_DIR") or (BASE_DIR / "models"))
SPOOL_DIR = Path(os.environ.get("OCR_SPOOL_DIR") or (BASE_DIR / ".spool"))
SPOOL_DIR.mkdir(parents=True, exist_ok=True)
# Never let multipart spooling touch /tmp or any path outside our folder.
tempfile.tempdir = str(SPOOL_DIR)

ENV_FILE = BASE_DIR / ".env"
DB_PATH = Path(os.environ.get("OCR_DB_PATH") or (BASE_DIR / "router.db"))
DB_PATH.parent.mkdir(parents=True, exist_ok=True)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_SIDE = 2200
CACHE_TTL_SEC = 300
CACHE_MAX_ITEMS = 50
LOCAL_IDLE_UNLOAD_DEFAULT_SEC = 900  # 15 minutes
ADMIN_SESSION_TTL_SEC = 12 * 3600
LOGIN_MAX_FAILURES = 5
LOGIN_LOCKOUT_SEC = 15 * 60
COOKIE_NAME = "ocr_admin_session"

START_TIME = time.monotonic()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("ocr-router")
# httpx logs full request URLs at INFO; Gemini passes the API key as ?key=...
# so keep httpx/httpcore quiet to avoid leaking raw keys into server.log.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# .env / configuration
# ---------------------------------------------------------------------------
def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ[key] = value


def _set_env_value(path: Path, key: str, value: str) -> None:
    """Update/append a key in .env atomically, keeping mode 600."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    out: list[str] = []
    found = False
    for line in lines:
        stripped = line.lstrip()
        if not stripped.startswith("#") and "=" in line and line.split("=", 1)[0].strip() == key:
            out.append(f"{key}={value}")
            found = True
        else:
            out.append(line)
    if not found:
        out.append(f"{key}={value}")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("\n".join(out) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)
    os.chmod(path, 0o600)


_load_dotenv(ENV_FILE)

# Auto-generate admin password / session secret on first boot if absent
# (non-sandboxed only; the sandbox never writes .env and never receives the
# plaintext admin password or legacy OCR key).
_sandboxed = os.environ.get("OCR_SANDBOXED") == "1"
_admin_pw = os.environ.get("ADMIN_PASSWORD", "").strip()
_admin_pw_hmac = os.environ.get("ADMIN_PASSWORD_HMAC", "").strip()
if _sandboxed:
    if not _admin_pw_hmac:
        raise RuntimeError("ADMIN_PASSWORD_HMAC is required in sandboxed mode")
    _admin_pw = ""
else:
    if len(_admin_pw) < 16:
        _admin_pw = secrets.token_urlsafe(24)
        _set_env_value(ENV_FILE, "ADMIN_PASSWORD", _admin_pw)
        os.environ["ADMIN_PASSWORD"] = _admin_pw

_session_secret = os.environ.get("SESSION_SECRET", "").strip()
if len(_session_secret) < 32:
    if _sandboxed:
        raise RuntimeError("SESSION_SECRET is required in sandboxed mode")
    _session_secret = secrets.token_hex(32)
    _set_env_value(ENV_FILE, "SESSION_SECRET", _session_secret)
    os.environ["SESSION_SECRET"] = _session_secret


def _legacy_key_material() -> tuple[str, str]:
    """Return (sha256 hash, hint) for the legacy env OCR key.

    In sandboxed production the launcher computes these on the host so the raw
    OCR_API_KEY never needs to enter the server process environment.
    """
    pre_hash = os.environ.get("OCR_API_KEY_SHA256", "").strip().lower()
    pre_hint = os.environ.get("OCR_API_KEY_HINT", "").strip()
    if pre_hash and re.fullmatch(r"[0-9a-f]{64}", pre_hash):
        return pre_hash, pre_hint or "••••"
    raw = os.environ.get("OCR_API_KEY", "").strip()
    if not raw:
        return "", ""
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    hint = "••••" if len(raw) <= 8 else f"{raw[:4]}••••{raw[-4:]}"
    return digest, hint


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_csv_keys(*names: str) -> list[str]:
    keys: list[str] = []
    for name in names:
        for raw in os.environ.get(name, "").split(","):
            key = raw.strip()
            if key and key not in keys:
                keys.append(key)
    return keys


@dataclass
class Config:
    legacy_key_hash: str
    legacy_key_hint: str
    admin_password: str
    admin_password_hmac: str
    session_secret: str
    local_idle_unload_sec: int
    warm_tz: str
    gemini_api_keys: list[str]
    nvidia_api_keys: list[str]
    gemini_api_base: str
    nvidia_api_base: str
    nvidia_models_base: str
    nvidia_cv_base: str
    nvidia_integrate_base: str
    nvidia_legacy_api_base: str


_legacy_hash, _legacy_hint = _legacy_key_material()
_legacy_nvidia_api_base = os.environ.get("NVIDIA_API_BASE", "").strip().rstrip("/")
_nvidia_integrate_env = os.environ.get("NVIDIA_INTEGRATE_BASE", "").strip().rstrip("/")
_nvidia_integrate_base = (
    _nvidia_integrate_env or "https://integrate.api.nvidia.com/v1/chat/completions"
).rstrip("/")
CFG = Config(
    legacy_key_hash=_legacy_hash,
    legacy_key_hint=_legacy_hint,
    admin_password=_admin_pw,
    admin_password_hmac=_admin_pw_hmac,
    session_secret=_session_secret,
    local_idle_unload_sec=max(1, _int_env("LOCAL_IDLE_UNLOAD_SEC", LOCAL_IDLE_UNLOAD_DEFAULT_SEC)),
    warm_tz=os.environ.get("WARM_TZ", "Asia/Kolkata") or "Asia/Kolkata",
    gemini_api_keys=_env_csv_keys("GEMINI_API_KEYS"),
    nvidia_api_keys=_env_csv_keys("NVIDIA_API_KEYS", "NVIDIA_API_KEY"),
    gemini_api_base=os.environ.get(
        "GEMINI_API_BASE", "https://generativelanguage.googleapis.com/v1beta"
    ).rstrip("/"),
    nvidia_api_base=(_legacy_nvidia_api_base or _nvidia_integrate_base).rstrip("/"),
    nvidia_models_base=os.environ.get(
        "NVIDIA_MODELS_BASE", "https://integrate.api.nvidia.com/v1/models"
    ).rstrip("/"),
    nvidia_cv_base=os.environ.get(
        "NVIDIA_CV_BASE", "https://ai.api.nvidia.com/v1/cv/nvidia/nemotron-ocr-v2"
    )
    .strip()
    .rstrip("/"),
    nvidia_integrate_base=_nvidia_integrate_base,
    # Legacy NVIDIA_API_BASE acted as a prefix with "/{model}" appended. Only
    # honour that behaviour when the new explicit integrate URL is absent.
    nvidia_legacy_api_base=(
        _legacy_nvidia_api_base if _legacy_nvidia_api_base and not _nvidia_integrate_env else ""
    ),
)
if not CFG.legacy_key_hash and not os.environ.get("OCR_SANDBOXED"):
    # Non-sandboxed dev fallback: key absence is tolerated only if DB already
    # has user keys; production launcher always validates .env host-side.
    pass

IST = ZoneInfo(CFG.warm_tz)
LOCAL_MODEL_NAME = "ppocr_v5_devanagari"
LOCAL_MODEL_EN = "ppocr_v5_en"
DEFAULT_NVIDIA_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
DEFAULT_NVIDIA_CV_MODEL = "nvidia/nemotron-ocr-v2"
DEFAULT_PRIMARY_MODEL = "gemini-3.5-flash-lite"
DEFAULT_FALLBACK_MODELS = ["gemini-3.1-flash-lite", "gemma-4-31b-it"]
DEFAULT_LIGHT_MODEL = "gemma-4-31b-it"
DEFAULT_SYSTEM_PROMPT = (
    "You are a precise OCR engine. Extract visible text exactly as it appears, "
    "preserve line breaks, numbers, punctuation, and Indian-language text. "
    "Do not translate, summarize, explain, or invent content. Return only the extracted text."
)
DEFAULT_PROMPT = (
    "Extract all readable text from this image verbatim. Return only the extracted text."
)
DEFAULT_GEMINI_MODELS = [
    DEFAULT_PRIMARY_MODEL,
    *DEFAULT_FALLBACK_MODELS,
    DEFAULT_LIGHT_MODEL,
]
DEFAULT_NVIDIA_MODELS = [DEFAULT_NVIDIA_MODEL, DEFAULT_NVIDIA_CV_MODEL]
DEFAULT_MISTRAL_OCR_MODEL = "mistral-ocr-latest"
DEFAULT_OPENROUTER_FREE_MODELS = [
    "nvidia/nemotron-3.5-super-vl:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "google/gemma-4-26b-a4b-it:free",
    "google/gemma-4-31b-it:free",
]
PROVIDER_PRESETS: dict[str, dict[str, Any]] = {
    "openrouter": {
        "label": "OpenRouter",
        "kind": "openai",
        "base_url": "https://openrouter.ai/api/v1",
        "description": "OpenAI-compatible router with free vision models (:free) and paid models.",
        "fallback_models": DEFAULT_OPENROUTER_FREE_MODELS,
    },
    "groq": {
        "label": "Groq",
        "kind": "openai",
        "base_url": "https://api.groq.com/openai/v1",
        "description": "Very fast OpenAI-compatible inference; requires an API key for model discovery.",
        "fallback_models": [],
    },
    "mistral": {
        "label": "Mistral AI",
        "kind": "openai",
        "base_url": "https://api.mistral.ai/v1",
        "description": "Mistral chat models plus the dedicated mistral-ocr-latest document OCR endpoint.",
        "fallback_models": [DEFAULT_MISTRAL_OCR_MODEL],
    },
}
DEFAULT_SETTINGS: dict[str, Any] = {
    "small_crop_max_pixels": 600000,
    "local_first_screenshots": False,
    "local_confidence_threshold": 0.90,
    "nvidia_model": DEFAULT_NVIDIA_MODEL,
    "secondary_model": DEFAULT_NVIDIA_MODEL,
    "pause_public_ocr": False,
    "force_local_only": False,
    "smart_routing": True,
    "cache_enabled": False,
    "indra_enabled": True,
    "local_en_enabled": True,
    "local_hi_enabled": True,
    "default_local_lang": "en",
    "primary_model": DEFAULT_PRIMARY_MODEL,
    "fallback_models": json.dumps(DEFAULT_FALLBACK_MODELS),
    "light_model": DEFAULT_LIGHT_MODEL,
    "system_prompt": DEFAULT_SYSTEM_PROMPT,
}
MODEL_ID_RE = re.compile(
    r"^(?!.*\.\.)~?[A-Za-z0-9][A-Za-z0-9._:-]{0,99}(?:/[A-Za-z0-9][A-Za-z0-9._:-]{0,99})?$"
)

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps  # noqa: E402

from ocr_router import security as security_utils  # noqa: E402
from ocr_router.engines.registry import SingleWorkerEngineManager  # noqa: E402
from ocr_router.vision import spatial, triage  # noqa: E402

KEY_CIPHER = security_utils.KeyCipher(os.environ.get('DB_ENC_KEY') or CFG.session_secret)
_SHARED_HTTP_CLIENT: Any = None
_SHARED_HTTP_LOCK = asyncio.Lock()


def _build_shared_http_client():
    import httpx

    return httpx.AsyncClient(
        timeout=httpx.Timeout(22.0, connect=8.0),
        limits=httpx.Limits(max_connections=40, max_keepalive_connections=20, keepalive_expiry=60.0),
    )


async def _get_http_client():
    global _SHARED_HTTP_CLIENT
    if _SHARED_HTTP_CLIENT is None or _SHARED_HTTP_CLIENT.is_closed:
        async with _SHARED_HTTP_LOCK:
            if _SHARED_HTTP_CLIENT is None or _SHARED_HTTP_CLIENT.is_closed:
                _SHARED_HTTP_CLIENT = _build_shared_http_client()
    return _SHARED_HTTP_CLIENT


@asynccontextmanager
async def _http_session(timeout: Any = None):
    # Reuse the shared pooled AsyncClient when running normally.
    client = await _get_http_client()
    yield client


# ---------------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------------
class BadImageError(Exception):
    pass


class CloudError(Exception):
    def __init__(self, detail: str, status_code: int = 502):
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


def now_ist() -> datetime:
    return datetime.now(IST)


def today_ist_str() -> str:
    return now_ist().strftime("%Y-%m-%d")


def current_rss_mb() -> float:
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return 0.0


def malloc_trim() -> bool:
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
        return True
    except Exception:
        return False


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def mask_key(key: str) -> str:
    if not key:
        return "••••"
    if len(key) <= 8:
        return "••••"
    return f"{key[:4]}••••{key[-4:]}"


_SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_\-]{8,}"),
    re.compile(r"nvapi-[0-9A-Za-z_\-]{8,}"),
    re.compile(r"sk-[0-9A-Za-z_\-]{8,}"),
)


def redact_secrets(text: Any) -> str:
    s = str(text)
    for pat in _SECRET_PATTERNS:
        s = pat.sub(lambda m: m.group(0)[:4] + "••••", s)
    return s[:500]


def _is_trusted_proxy(request: Request) -> bool:
    host = (request.client.host if request.client else "") or ""
    return host in ("127.0.0.1", "::1", "localhost", "testclient")


def _is_https_request(request: Request | None) -> bool:
    if request is None:
        return False
    if request.url.scheme == "https":
        return True
    if _is_trusted_proxy(request):
        proto = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
        return proto == "https"
    return False


def client_ip(request: Request) -> str:
    if _is_trusted_proxy(request):
        cf = (request.headers.get("cf-connecting-ip") or "").split(",")[0].strip()
        if cf:
            return cf
    return request.client.host if request.client else "unknown"


# ---------------------------------------------------------------------------
# Image handling / OCR cleaning
# ---------------------------------------------------------------------------
def xerox_clean_pipeline(img: Image.Image, skew_deg: float = 0.0) -> Image.Image:
    return triage.xerox_clean_pipeline(img, skew_deg=skew_deg)


def decode_and_prepare(data: bytes, xerox_clean: bool) -> Image.Image:
    if not data:
        raise BadImageError("Empty image payload")
    try:
        Image.MAX_IMAGE_PIXELS = 50_000_000
        img = Image.open(io.BytesIO(data))
        img.load()  # force full decode, catches truncated/corrupt files
    except Exception as exc:
        raise BadImageError(f"Invalid or corrupt image: {type(exc).__name__}") from exc
    try:
        img = ImageOps.exif_transpose(img) or img
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[-1])
            img = bg
        else:
            img = img.convert("RGB")
        w, h = img.size
        longest = max(w, h)
        if longest > MAX_IMAGE_SIDE:
            scale = MAX_IMAGE_SIDE / float(longest)
            new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
            img = img.resize(new_size, Image.Resampling.LANCZOS)
        if xerox_clean:
            img = xerox_clean_pipeline(img)
        return img
    except Exception as exc:
        raise BadImageError(f"Unable to process image: {type(exc).__name__}") from exc


def _draw_warmup_image() -> Any:
    import numpy as np

    img = Image.new("RGB", (360, 100), "white")
    draw = ImageDraw.Draw(img)
    font = None
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        try:
            font = ImageFont.truetype(candidate, 30)
            break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()
    draw.text((16, 30), "Warmup 123", fill="black", font=font)
    return np.asarray(img)


# ---------------------------------------------------------------------------
# SQLite key pool, settings & telemetry
# ---------------------------------------------------------------------------
def hash_user_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def user_key_hint(key: str) -> str:
    if len(key) <= 8:
        return "••••"
    return f"{key[:4]}••••{key[-4:]}"


class Database:
    def __init__(
        self,
        path: Path,
        seed_gemini: list[str],
        seed_nvidia: list[str],
        seed_user_key: str = "",
        seed_user_key_hash: str = "",
        seed_user_key_hint: str = "",
    ):
        self.path = path
        self._lock = threading.RLock()
        self._init_schema()
        self._seed(
            seed_gemini,
            seed_nvidia,
            seed_user_key,
            seed_user_key_hash=seed_user_key_hash,
            seed_user_key_hint=seed_user_key_hint,
        )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        # Journal mode is connection-scoped for non-WAL modes. TRUNCATE keeps
        # using the pre-bound journal file instead of unlinking it (needed
        # inside the Bubblewrap sandbox where router.db-journal is a bind mount).
        conn.execute("PRAGMA journal_mode=TRUNCATE")
        return conn

    @contextmanager
    def _db(self):
        with self._lock:
            conn = self._connect()
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self._db() as conn:
            # TRUNCATE keeps a persistent journal file path so the sandbox can
            # bind-mount the journal alongside router.db without exposing the
            # whole project directory.
            try:
                conn.execute("PRAGMA journal_mode=TRUNCATE")
            except sqlite3.DatabaseError:
                pass
            # Provider registry must exist before the api_keys rebuild below.
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS providers (
                    slug TEXT PRIMARY KEY,
                    kind TEXT NOT NULL CHECK(kind IN ('gemini','openai')),
                    base_url TEXT NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL
                );
                """
            )
            legacy = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='api_keys'"
            ).fetchone()
            if legacy and "CHECK(provider IN ('gemini','nvidia'))" in (legacy["sql"] or ""):
                conn.executescript(
                    """
                    CREATE TABLE api_keys_new (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        provider TEXT NOT NULL,
                        label TEXT NOT NULL,
                        api_key TEXT NOT NULL,
                        enabled INTEGER NOT NULL DEFAULT 1,
                        status TEXT NOT NULL DEFAULT 'healthy'
                            CHECK(status IN ('healthy','cooldown','exhausted','invalid')),
                        cooldown_until REAL NOT NULL DEFAULT 0,
                        success_count INTEGER NOT NULL DEFAULT 0,
                        error_count INTEGER NOT NULL DEFAULT 0,
                        last_error TEXT,
                        last_used_at REAL,
                        created_at REAL NOT NULL
                    );
                    INSERT INTO api_keys_new
                        (id, provider, label, api_key, enabled, status, cooldown_until,
                         success_count, error_count, last_error, last_used_at, created_at)
                    SELECT id, provider, label, api_key, enabled, status, cooldown_until,
                           success_count, error_count, last_error, last_used_at, created_at
                    FROM api_keys;
                    DROP TABLE api_keys;
                    ALTER TABLE api_keys_new RENAME TO api_keys;
                    """
                )
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS api_keys (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    provider TEXT NOT NULL,
                    label TEXT NOT NULL,
                    api_key TEXT NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL DEFAULT 'healthy'
                        CHECK(status IN ('healthy','cooldown','exhausted','invalid')),
                    cooldown_until REAL NOT NULL DEFAULT 0,
                    success_count INTEGER NOT NULL DEFAULT 0,
                    error_count INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT,
                    last_used_at REAL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS stats (
                    day TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model_used TEXT NOT NULL,
                    requests INTEGER NOT NULL DEFAULT 0,
                    cached_hits INTEGER NOT NULL DEFAULT 0,
                    errors INTEGER NOT NULL DEFAULT 0,
                    total_latency_ms INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (day, provider, model_used)
                );
                CREATE TABLE IF NOT EXISTS user_keys (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    label TEXT NOT NULL,
                    key_hash TEXT NOT NULL UNIQUE,
                    key_hint TEXT NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL,
                    last_used_at REAL,
                    request_count INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS admin_sessions (
                    sid TEXT PRIMARY KEY,
                    expires_at REAL NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS presets (
                    slug TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    owner_label TEXT NOT NULL DEFAULT '',
                    is_shared INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                """
            )
            pcols = {r["name"] for r in conn.execute("PRAGMA table_info(presets)").fetchall()}
            if "owner_label" not in pcols:
                conn.execute("ALTER TABLE presets ADD COLUMN owner_label TEXT NOT NULL DEFAULT ''")
            if "is_shared" not in pcols:
                conn.execute("ALTER TABLE presets ADD COLUMN is_shared INTEGER NOT NULL DEFAULT 1")
        os.chmod(self.path, 0o600)

    def _seed(
        self,
        seed_gemini: list[str],
        seed_nvidia: list[str],
        seed_user_key: str = "",
        seed_user_key_hash: str = "",
        seed_user_key_hint: str = "",
    ) -> None:
        with self._db() as conn:
            for k, v in DEFAULT_SETTINGS.items():
                conn.execute(
                    "INSERT OR IGNORE INTO settings(key, value) VALUES(?, ?)",
                    (k, "true" if v is True else "false" if v is False else str(v)),
                )
            # Seed the built-in provider registry on every boot; admin edits win.
            now0 = time.time()
            conn.execute(
                "INSERT INTO providers(slug, kind, base_url, enabled, created_at) "
                "VALUES('gemini', 'gemini', ?, 1, ?) "
                "ON CONFLICT(slug) DO UPDATE SET base_url=excluded.base_url",
                (CFG.gemini_api_base, now0),
            )
            conn.execute(
                "INSERT INTO providers(slug, kind, base_url, enabled, created_at) "
                "VALUES('nvidia', 'openai', ?, 1, ?) "
                "ON CONFLICT(slug) DO UPDATE SET base_url=excluded.base_url",
                (CFG.nvidia_api_base, now0),
            )
            for slug, preset in PROVIDER_PRESETS.items():
                conn.execute(
                    "INSERT OR IGNORE INTO providers(slug, kind, base_url, enabled, created_at) "
                    "VALUES(?, ?, ?, 0, ?)",
                    (slug, preset["kind"], preset["base_url"], now0),
                )
            seeded = conn.execute("SELECT value FROM settings WHERE key='_keys_seeded'").fetchone()
            if seeded is None:
                now = time.time()
                for i, k in enumerate(seed_gemini, 1):
                    conn.execute(
                        "INSERT INTO api_keys(provider, label, api_key, enabled, status, created_at) "
                        "VALUES('gemini', ?, ?, 1, 'healthy', ?)",
                        (f"gem-env-{i}", k, now),
                    )
                for i, k in enumerate(seed_nvidia, 1):
                    conn.execute(
                        "INSERT INTO api_keys(provider, label, api_key, enabled, status, created_at) "
                        "VALUES('nvidia', ?, ?, 1, 'healthy', ?)",
                        (f"nv-env-{i}", k, now),
                    )
                conn.execute("INSERT INTO settings(key, value) VALUES('_keys_seeded', 'true')")
            effective_hash = seed_user_key_hash.strip().lower()
            effective_hint = seed_user_key_hint.strip()
            if seed_user_key and not effective_hash:
                effective_hash = hash_user_key(seed_user_key)
                effective_hint = user_key_hint(seed_user_key)
            if effective_hash:
                existing = conn.execute("SELECT COUNT(*) AS n FROM user_keys").fetchone()
                if not existing or int(existing["n"]) == 0:
                    conn.execute(
                        "INSERT INTO user_keys(label, key_hash, key_hint, enabled, created_at) "
                        "VALUES('env-legacy', ?, ?, 1, ?)",
                        (effective_hash, effective_hint or "••••", time.time()),
                    )
        os.chmod(self.path, 0o600)

    # -- settings --
    def get_settings(self) -> dict[str, Any]:
        raw: dict[str, str] = {}
        with self._db() as conn:
            for row in conn.execute("SELECT key, value FROM settings"):
                raw[row["key"]] = row["value"]
        out: dict[str, Any] = {}
        try:
            out["small_crop_max_pixels"] = max(
                1, int(raw.get("small_crop_max_pixels", DEFAULT_SETTINGS["small_crop_max_pixels"]))
            )
        except (TypeError, ValueError):
            out["small_crop_max_pixels"] = int(DEFAULT_SETTINGS["small_crop_max_pixels"])
        secondary = (
            raw.get("secondary_model") or raw.get("nvidia_model") or DEFAULT_NVIDIA_MODEL
        ).strip() or DEFAULT_NVIDIA_MODEL
        out["secondary_model"] = secondary
        out["nvidia_model"] = secondary
        out["pause_public_ocr"] = parse_bool(raw.get("pause_public_ocr", "false"))
        out["force_local_only"] = parse_bool(raw.get("force_local_only", "false"))
        out["smart_routing"] = parse_bool(raw.get("smart_routing", "true"))
        out["cache_enabled"] = parse_bool(raw.get("cache_enabled", "false"))
        out["indra_enabled"] = parse_bool(raw.get("indra_enabled", "true"))
        out["local_en_enabled"] = parse_bool(raw.get("local_en_enabled", "true"))
        out["local_hi_enabled"] = parse_bool(raw.get("local_hi_enabled", "true"))
        def_loc = (raw.get("default_local_lang") or "en").strip().lower()
        out["default_local_lang"] = def_loc if def_loc in ("en", "hi") else "en"
        primary = (raw.get("primary_model") or DEFAULT_PRIMARY_MODEL).strip()
        out["primary_model"] = primary if MODEL_ID_RE.fullmatch(primary) else DEFAULT_PRIMARY_MODEL
        light = (raw.get("light_model") or DEFAULT_LIGHT_MODEL).strip()
        out["light_model"] = light if MODEL_ID_RE.fullmatch(light) else DEFAULT_LIGHT_MODEL
        try:
            fallback = json.loads(raw.get("fallback_models") or "[]")
        except Exception:
            fallback = []
        if not isinstance(fallback, list):
            fallback = []
        cleaned_fallback = []
        for item in fallback:
            if isinstance(item, str):
                item = item.strip()
                if item and MODEL_ID_RE.fullmatch(item) and item not in cleaned_fallback:
                    cleaned_fallback.append(item)
        out["fallback_models"] = cleaned_fallback[:8]
        if "system_prompt" in raw:
            out["system_prompt"] = str(raw["system_prompt"])[:8000]
        else:
            out["system_prompt"] = DEFAULT_SYSTEM_PROMPT
        return out

    def update_settings(self, updates: dict[str, Any]) -> None:
        with self._db() as conn:
            for k, v in updates.items():
                if v is True:
                    sv = "true"
                elif v is False:
                    sv = "false"
                else:
                    sv = str(v)
                conn.execute(
                    "INSERT INTO settings(key, value) VALUES(?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (k, sv),
                )

    # -- keys (encrypted at rest via KEY_CIPHER) --
    @staticmethod
    def _decrypt_key_row(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        if d.get("api_key"):
            d["api_key"] = KEY_CIPHER.decrypt(str(d["api_key"]))
        return d

    def list_keys(self) -> list[dict[str, Any]]:
        with self._db() as conn:
            rows = conn.execute("SELECT * FROM api_keys ORDER BY id ASC").fetchall()
        return [self._decrypt_key_row(r) for r in rows]

    def get_key(self, key_id: int) -> dict[str, Any] | None:
        with self._db() as conn:
            row = conn.execute("SELECT * FROM api_keys WHERE id=?", (key_id,)).fetchone()
        return self._decrypt_key_row(row) if row else None

    def add_key(self, provider: str, label: str, api_key: str) -> dict[str, Any]:
        now = time.time()
        stored_key = KEY_CIPHER.encrypt(api_key)
        with self._db() as conn:
            cur = conn.execute(
                "INSERT INTO api_keys(provider, label, api_key, enabled, status, created_at) "
                "VALUES(?, ?, ?, 1, 'healthy', ?)",
                (provider, label, stored_key, now),
            )
            key_id = int(cur.lastrowid)
        return self.get_key(key_id) or {}

    def update_key(self, key_id: int, updates: dict[str, Any]) -> dict[str, Any] | None:
        if not updates:
            return self.get_key(key_id)
        fields = []
        values = []
        for k, v in updates.items():
            if k == "enabled":
                fields.append("enabled=?")
                values.append(1 if v else 0)
            elif k == "label":
                fields.append("label=?")
                values.append(str(v))
        if not fields:
            return self.get_key(key_id)
        values.append(key_id)
        with self._db() as conn:
            cur = conn.execute(f"UPDATE api_keys SET {', '.join(fields)} WHERE id=?", values)
            if cur.rowcount == 0:
                return None
        return self.get_key(key_id)

    def delete_key(self, key_id: int) -> bool:
        with self._db() as conn:
            cur = conn.execute("DELETE FROM api_keys WHERE id=?", (key_id,))
            return cur.rowcount > 0

    def reset_key(self, key_id: int) -> dict[str, Any] | None:
        with self._db() as conn:
            cur = conn.execute(
                "UPDATE api_keys SET status='healthy', cooldown_until=0, last_error=NULL WHERE id=?",
                (key_id,),
            )
            if cur.rowcount == 0:
                return None
        return self.get_key(key_id)

    def eligible_keys(self, provider: str, now: float | None = None) -> list[dict[str, Any]]:
        now = time.time() if now is None else now
        with self._db() as conn:
            conn.execute(
                "UPDATE api_keys SET status='healthy', cooldown_until=0 "
                "WHERE provider=? AND enabled=1 AND status='cooldown' AND cooldown_until>0 AND cooldown_until<=?",
                (provider, now),
            )
            rows = conn.execute(
                "SELECT * FROM api_keys WHERE provider=? AND enabled=1 AND status='healthy' "
                "ORDER BY COALESCE(last_used_at, 0) ASC, id ASC",
                (provider,),
            ).fetchall()
        return [self._decrypt_key_row(r) for r in rows]

    def provider_enabled_count(self, provider: str) -> int:
        with self._db() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM api_keys WHERE provider=? AND enabled=1",
                (provider,),
            ).fetchone()
        return int(row["n"]) if row else 0

    # -- provider registry --
    def list_providers(self, enabled_only: bool = False) -> list[dict[str, Any]]:
        sql = "SELECT * FROM providers"
        if enabled_only:
            sql += " WHERE enabled=1"
        sql += " ORDER BY slug ASC"
        with self._db() as conn:
            rows = conn.execute(sql).fetchall()
        return [dict(r) for r in rows]

    def get_provider(self, slug: str) -> dict[str, Any] | None:
        with self._db() as conn:
            row = conn.execute("SELECT * FROM providers WHERE slug=?", (slug,)).fetchone()
        return dict(row) if row else None

    def add_provider(
        self, slug: str, kind: str, base_url: str, enabled: bool = True
    ) -> dict[str, Any]:
        with self._db() as conn:
            conn.execute(
                "INSERT INTO providers(slug, kind, base_url, enabled, created_at) VALUES(?, ?, ?, ?, ?)",
                (slug, kind, base_url.rstrip("/"), 1 if enabled else 0, time.time()),
            )
        return self.get_provider(slug) or {}

    def update_provider(self, slug: str, updates: dict[str, Any]) -> dict[str, Any] | None:
        if not updates:
            return self.get_provider(slug)
        fields = []
        values = []
        if "base_url" in updates:
            fields.append("base_url=?")
            values.append(str(updates["base_url"]).rstrip("/"))
        if "enabled" in updates:
            fields.append("enabled=?")
            values.append(1 if updates["enabled"] else 0)
        if not fields:
            return self.get_provider(slug)
        values.append(slug)
        with self._db() as conn:
            cur = conn.execute(f"UPDATE providers SET {', '.join(fields)} WHERE slug=?", values)
            if cur.rowcount == 0:
                return None
        return self.get_provider(slug)

    def provider_key_count(self, slug: str) -> int:
        with self._db() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM api_keys WHERE provider=?", (slug,)
            ).fetchone()
        return int(row["n"]) if row else 0

    def delete_provider(self, slug: str) -> bool:
        with self._db() as conn:
            cur = conn.execute("DELETE FROM providers WHERE slug=?", (slug,))
            return cur.rowcount > 0

    def mark_key_success(self, key_id: int) -> None:
        with self._db() as conn:
            conn.execute(
                "UPDATE api_keys SET success_count=success_count+1, status='healthy', "
                "cooldown_until=0, last_error=NULL, last_used_at=? WHERE id=?",
                (time.time(), key_id),
            )

    def mark_key_error(self, key_id: int, error: str) -> None:
        with self._db() as conn:
            conn.execute(
                "UPDATE api_keys SET error_count=error_count+1, last_error=?, last_used_at=? WHERE id=?",
                (redact_secrets(error), time.time(), key_id),
            )

    def mark_key_cooldown(self, key_id: int, seconds: float, error: str) -> None:
        now = time.time()
        with self._db() as conn:
            conn.execute(
                "UPDATE api_keys SET status='cooldown', cooldown_until=?, error_count=error_count+1, "
                "last_error=?, last_used_at=? WHERE id=?",
                (now + seconds, redact_secrets(error), now, key_id),
            )

    def mark_key_exhausted(self, key_id: int, error: str) -> None:
        with self._db() as conn:
            conn.execute(
                "UPDATE api_keys SET status='exhausted', cooldown_until=0, error_count=error_count+1, "
                "last_error=?, last_used_at=? WHERE id=?",
                (redact_secrets(error), time.time(), key_id),
            )

    def mark_key_invalid(self, key_id: int, error: str) -> None:
        with self._db() as conn:
            conn.execute(
                "UPDATE api_keys SET status='invalid', cooldown_until=0, error_count=error_count+1, "
                "last_error=?, last_used_at=? WHERE id=?",
                (redact_secrets(error), time.time(), key_id),
            )

    def key_summary(self) -> dict[str, Any]:
        keys = self.list_keys()
        out: dict[str, Any] = {"total": len(keys), "enabled": 0, "by_provider": {}, "by_status": {}}
        for k in keys:
            if k["enabled"]:
                out["enabled"] += 1
            p = out["by_provider"].setdefault(k["provider"], {"total": 0, "enabled": 0})
            p["total"] += 1
            if k["enabled"]:
                p["enabled"] += 1
            out["by_status"][k["status"]] = out["by_status"].get(k["status"], 0) + 1
        return out

    # -- user API keys (hashed, never stored raw) --
    def list_user_keys(self) -> list[dict[str, Any]]:
        with self._db() as conn:
            rows = conn.execute(
                "SELECT id, label, key_hint, enabled, created_at, last_used_at, request_count "
                "FROM user_keys ORDER BY id ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def add_user_key(self, label: str, api_key: str) -> dict[str, Any]:
        with self._db() as conn:
            cur = conn.execute(
                "INSERT INTO user_keys(label, key_hash, key_hint, enabled, created_at) "
                "VALUES(?, ?, ?, 1, ?)",
                (label, hash_user_key(api_key), user_key_hint(api_key), time.time()),
            )
            key_id = int(cur.lastrowid)
            row = conn.execute(
                "SELECT id, label, key_hint, enabled, created_at, last_used_at, request_count "
                "FROM user_keys WHERE id=?",
                (key_id,),
            ).fetchone()
        return dict(row) if row else {}

    def update_user_key(self, key_id: int, updates: dict[str, Any]) -> dict[str, Any] | None:
        fields = []
        values: list[Any] = []
        if "enabled" in updates:
            fields.append("enabled=?")
            values.append(1 if updates["enabled"] else 0)
        if "label" in updates:
            fields.append("label=?")
            values.append(str(updates["label"]))
        if not fields:
            return None
        values.append(key_id)
        with self._db() as conn:
            cur = conn.execute(f"UPDATE user_keys SET {', '.join(fields)} WHERE id=?", values)
            if cur.rowcount == 0:
                return None
            row = conn.execute(
                "SELECT id, label, key_hint, enabled, created_at, last_used_at, request_count "
                "FROM user_keys WHERE id=?",
                (key_id,),
            ).fetchone()
        return dict(row) if row else None

    def delete_user_key(self, key_id: int) -> bool:
        with self._db() as conn:
            cur = conn.execute("DELETE FROM user_keys WHERE id=?", (key_id,))
            return cur.rowcount > 0

    def verify_user_key(self, api_key: str) -> dict[str, Any] | None:
        digest = hash_user_key(api_key)
        with self._db() as conn:
            row = conn.execute(
                "SELECT id, label, enabled FROM user_keys WHERE key_hash=? AND enabled=1",
                (digest,),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "UPDATE user_keys SET last_used_at=?, request_count=request_count+1 WHERE id=?",
                (time.time(), row["id"]),
            )
        return dict(row)

    # -- stats --
    def record_stat(
        self,
        provider: str,
        model_used: str,
        latency_ms: int = 0,
        cached: bool = False,
        error: bool = False,
    ) -> None:
        day = today_ist_str()
        with self._db() as conn:
            conn.execute(
                "INSERT INTO stats(day, provider, model_used, requests, cached_hits, errors, total_latency_ms) "
                "VALUES(?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(day, provider, model_used) DO UPDATE SET "
                "requests=requests+excluded.requests, cached_hits=cached_hits+excluded.cached_hits, "
                "errors=errors+excluded.errors, total_latency_ms=total_latency_ms+excluded.total_latency_ms",
                (
                    day,
                    provider,
                    model_used,
                    0 if error else 1,
                    1 if (cached and not error) else 0,
                    1 if error else 0,
                    max(0, int(latency_ms)) if not error else 0,
                ),
            )

    def today_stats(self, day: str | None = None) -> list[dict[str, Any]]:
        day = day or today_ist_str()
        with self._db() as conn:
            rows = conn.execute(
                "SELECT provider, model_used, requests, cached_hits, errors, total_latency_ms "
                "FROM stats WHERE day=? ORDER BY requests DESC, model_used ASC",
                (day,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            req = int(d["requests"] or 0)
            d["avg_latency_ms"] = round((d["total_latency_ms"] or 0) / req, 1) if req else 0.0
            out.append(d)
        return out


    # -- admin sessions (revocable) --
    def create_admin_session(self, sid: str, expires_at: float) -> None:
        now = time.time()
        with self._db() as conn:
            conn.execute("DELETE FROM admin_sessions WHERE expires_at <= ?", (now,))
            conn.execute(
                "INSERT OR REPLACE INTO admin_sessions(sid, expires_at, created_at) VALUES(?, ?, ?)",
                (sid, expires_at, now),
            )

    def is_admin_session_active(self, sid: str, now: float | None = None) -> bool:
        ts = time.time() if now is None else now
        with self._db() as conn:
            row = conn.execute(
                "SELECT expires_at FROM admin_sessions WHERE sid=?", (sid,)
            ).fetchone()
        return bool(row and float(row["expires_at"]) > ts)

    def revoke_admin_session(self, sid: str) -> None:
        with self._db() as conn:
            conn.execute("DELETE FROM admin_sessions WHERE sid=?", (sid,))

    # -- named presets (per API key + optional cross-user sharing) --
    def _preset_row_to_dict(self, r: sqlite3.Row, viewer_label: str | None = None) -> dict[str, Any]:
        try:
            cfg = json.loads(r["config_json"])
        except Exception:
            cfg = {}
        owner = str(r["owner_label"] or "")
        shared = bool(r["is_shared"])
        d = {
            "slug": r["slug"],
            "name": r["name"],
            "config": cfg,
            "owner": owner or "admin",
            "shared": shared,
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
        }
        if viewer_label is not None:
            d["owned"] = (owner == viewer_label)
        return d

    def list_presets(self, owner_label: str | None = None) -> list[dict[str, Any]]:
        with self._db() as conn:
            if owner_label is None:
                rows = conn.execute("SELECT * FROM presets ORDER BY slug ASC").fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM presets WHERE owner_label=? OR is_shared=1 ORDER BY slug ASC",
                    (owner_label,),
                ).fetchall()
        return [self._preset_row_to_dict(r, viewer_label=owner_label) for r in rows]

    def get_preset(self, slug: str, owner_label: str | None = None) -> dict[str, Any] | None:
        with self._db() as conn:
            row = conn.execute("SELECT * FROM presets WHERE slug=?", (slug,)).fetchone()
        if not row:
            return None
        owner = str(row["owner_label"] or "")
        shared = bool(row["is_shared"])
        if owner_label is not None and owner != owner_label and not shared:
            return None
        return self._preset_row_to_dict(row, viewer_label=owner_label)

    def upsert_preset(
        self,
        slug: str,
        name: str,
        config: dict[str, Any],
        owner_label: str = "",
        is_shared: bool = True,
        allow_override_other: bool = True,
    ) -> dict[str, Any] | None:
        now = time.time()
        cfg_json = json.dumps(config, ensure_ascii=False)
        with self._db() as conn:
            existing = conn.execute("SELECT owner_label FROM presets WHERE slug=?", (slug,)).fetchone()
            if existing and not allow_override_other:
                existing_owner = str(existing["owner_label"] or "")
                if existing_owner != owner_label:
                    return None
            conn.execute(
                "INSERT INTO presets(slug, name, config_json, owner_label, is_shared, created_at, updated_at) "
                "VALUES(?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(slug) DO UPDATE SET name=excluded.name, config_json=excluded.config_json, "
                "is_shared=excluded.is_shared, updated_at=excluded.updated_at",
                (slug, name, cfg_json, owner_label, 1 if is_shared else 0, now, now),
            )
        return self.get_preset(slug, owner_label=owner_label if not allow_override_other else None)

    def delete_preset(self, slug: str, owner_label: str | None = None) -> bool:
        with self._db() as conn:
            if owner_label is None:
                cur = conn.execute("DELETE FROM presets WHERE slug=?", (slug,))
            else:
                cur = conn.execute(
                    "DELETE FROM presets WHERE slug=? AND owner_label=?",
                    (slug, owner_label),
                )
            return cur.rowcount > 0



db = Database(
    DB_PATH,
    CFG.gemini_api_keys,
    CFG.nvidia_api_keys,
    seed_user_key=os.environ.get("OCR_API_KEY", "").strip(),
    seed_user_key_hash=CFG.legacy_key_hash,
    seed_user_key_hint=CFG.legacy_key_hint,
)


# ---------------------------------------------------------------------------
# RAM OCR response cache (5 min TTL, max 50, SHA-256 keyed)
# ---------------------------------------------------------------------------
class ResponseCache:
    def __init__(self, max_items: int = CACHE_MAX_ITEMS, ttl_sec: float = CACHE_TTL_SEC):
        self.max_items = max_items
        self.ttl_sec = ttl_sec
        self._data: OrderedDict[str, tuple[dict[str, Any], float]] = OrderedDict()
        self._lock = threading.Lock()

    def _purge_locked(self, now: float) -> None:
        expired = [k for k, (_v, exp) in self._data.items() if exp <= now]
        for k in expired:
            self._data.pop(k, None)

    def get(self, key: str) -> dict[str, Any] | None:
        now = time.monotonic()
        with self._lock:
            self._purge_locked(now)
            item = self._data.get(key)
            if item is None:
                return None
            val, exp = item
            if exp <= now:
                self._data.pop(key, None)
                return None
            self._data.move_to_end(key)
            return dict(val)

    def set(self, key: str, value: dict[str, Any]) -> None:
        now = time.monotonic()
        with self._lock:
            self._purge_locked(now)
            if key in self._data:
                self._data.pop(key, None)
            self._data[key] = (dict(value), now + self.ttl_sec)
            while len(self._data) > self.max_items:
                self._data.popitem(last=False)

    def clear(self) -> int:
        with self._lock:
            n = len(self._data)
            self._data.clear()
            return n

    def count(self) -> int:
        now = time.monotonic()
        with self._lock:
            self._purge_locked(now)
            return len(self._data)


cache = ResponseCache()


# ---------------------------------------------------------------------------
# Local RapidOCR PP-OCRv5 Devanagari (1 thread, on-demand)
# ---------------------------------------------------------------------------
class LocalEngine:
    def __init__(self, lang: str = "hi"):
        import cv2

        cv2.setNumThreads(1)
        from rapidocr import RapidOCR

        self.lang = "en" if lang == "en" else "hi"
        if self.lang == "en":
            rec_model = MODELS_DIR / "rec_en_v5_mobile.onnx"
            rec_dict = MODELS_DIR / "en_v5_dict.txt"
            self.model_used = LOCAL_MODEL_EN
        else:
            rec_model = MODELS_DIR / "rec_devanagari_v5_mobile.onnx"
            rec_dict = MODELS_DIR / "ppocrv5_devanagari_dict.txt"
            self.model_used = LOCAL_MODEL_NAME
        params = {
            "Global.model_root_dir": str(MODELS_DIR),
            "Global.log_level": "warning",
            "Global.max_side_len": 2400,
            "Det.model_path": str(MODELS_DIR / "det_ch_PP-OCRv5_mobile.onnx"),
            "Det.limit_type": "max",
            "Det.limit_side_len": 736,
            "Cls.model_path": str(MODELS_DIR / "cls_mobile.onnx"),
            "Rec.model_path": str(rec_model),
            "Rec.rec_keys_path": str(rec_dict),
            "Rec.rec_batch_num": 1,
            "EngineConfig.onnxruntime.intra_op_num_threads": 1,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            "EngineConfig.onnxruntime.enable_cpu_mem_arena": False,
            "EngineConfig.onnxruntime.use_cuda": False,
        }
        self.ocr = RapidOCR(params=params)
        # Force full session initialization so the first real call is warm.
        self.ocr(_draw_warmup_image())

    def run(self, img: Image.Image) -> tuple[str, list[dict[str, Any]]]:
        import numpy as np

        arr = np.asarray(img)
        result = self.ocr(arr)
        txts = getattr(result, "txts", None) or ()
        scores = getattr(result, "scores", None) or ()
        raw_boxes = getattr(result, "boxes", None)
        if raw_boxes is None:
            raw_boxes = ()
        lines: list[dict[str, Any]] = []
        for idx, (txt, score) in enumerate(zip(txts, scores, strict=False)):
            text = str(txt).strip()
            if not text:
                continue
            try:
                conf = round(float(score), 4)
            except (TypeError, ValueError):
                conf = 0.0
            entry: dict[str, Any] = {"text": text, "confidence": conf}
            try:
                if idx < len(raw_boxes):
                    entry["poly"] = [
                        [float(pt[0]), float(pt[1])] for pt in raw_boxes[idx]
                    ]
            except Exception:
                pass
            lines.append(entry)
        return "\n".join(item["text"] for item in lines), lines


class LocalEngineManager:
    def __init__(self, idle_unload_sec: int):
        self.idle_unload_sec = idle_unload_sec
        self.engines: dict[str, LocalEngine] = {}
        self.last_used: dict[str, float] = {}
        self.sem = asyncio.Semaphore(1)
        self.force_unload = asyncio.Event()

    @staticmethod
    def _name(lang: str) -> str:
        return "local_en" if lang == "en" else "local"

    @property
    def is_loaded(self) -> bool:
        return bool(self.engines)

    def loaded_names(self) -> list[str]:
        return [name for name in ("local", "local_en") if name in self.engines]

    def _load_sync(self, lang: str) -> LocalEngine:
        t0 = time.perf_counter()
        engine = LocalEngine(lang)
        name = self._name(lang)
        self.engines[name] = engine
        self.last_used[name] = time.time()
        log.info(
            "Loaded local engine=%s model=%s threads=1 load_s=%.2f rss_mb=%.1f",
            name,
            engine.model_used,
            time.perf_counter() - t0,
            current_rss_mb(),
        )
        return engine

    def _unload_sync(self, name: str, reason: str, idle_s: float | None = None) -> bool:
        if name not in self.engines:
            return False
        del self.engines[name]
        self.last_used.pop(name, None)
        gc.collect()
        trimmed = malloc_trim()
        rss = current_rss_mb()
        if reason == "idle":
            log.info(
                "Idle unload engine=%s idle_s=%.1f rss_mb=%.1f malloc_trim=%s",
                name,
                idle_s if idle_s is not None else 0.0,
                rss,
                "ok" if trimmed else "unavailable",
            )
        else:
            log.info(
                "Unloaded engine=%s reason=%s rss_mb=%.1f malloc_trim=%s",
                name,
                reason,
                rss,
                "ok" if trimmed else "unavailable",
            )
        return True

    async def run_local(self, img: Image.Image, lang: str = "hi") -> dict[str, Any]:
        lang = "en" if lang == "en" else "hi"
        name = self._name(lang)
        cfg_settings = db.get_settings()
        if lang == "en" and not cfg_settings.get("local_en_enabled", True):
            raise HTTPException(
                status_code=503,
                detail="Local OCR engine (local_en) is disabled in settings",
            )
        if lang == "hi" and not cfg_settings.get("local_hi_enabled", True):
            raise HTTPException(
                status_code=503,
                detail="Local OCR engine (local / Hindi) is disabled in settings",
            )
        async with self.sem:
            engine = self.engines.get(name)
            if engine is None:
                try:
                    engine = await asyncio.to_thread(self._load_sync, lang)
                except (ModuleNotFoundError, FileNotFoundError, ImportError) as exc:
                    raise HTTPException(
                        status_code=503,
                        detail=f"Local OCR engine ({name}) unavailable on this host: {exc}",
                    )
            text, lines = await asyncio.to_thread(engine.run, img)
            self.last_used[name] = time.time()
            return {
                "engine_used": name,
                "model_used": engine.model_used,
                "key_label": "local",
                "provider": "local",
                "text": text,
                "lines": lines,
            }

    async def monitor_loop(self) -> None:
        while True:
            try:
                try:
                    await asyncio.wait_for(self.force_unload.wait(), timeout=1.0)
                except TimeoutError:
                    pass
                if self.force_unload.is_set():
                    self.force_unload.clear()
                    async with self.sem:
                        if self.engines:
                            await asyncio.to_thread(self.unload_all_sync)
                    continue
                now = time.time()
                idle_names = [
                    name
                    for name, used in list(self.last_used.items())
                    if name in self.engines and (now - used) >= self.idle_unload_sec
                ]
                if idle_names:
                    async with self.sem:
                        now2 = time.time()
                        for name in list(idle_names):
                            used = self.last_used.get(name)
                            if (
                                name in self.engines
                                and used is not None
                                and (now2 - used) >= self.idle_unload_sec
                            ):
                                await asyncio.to_thread(
                                    self._unload_sync, name, "idle", now2 - used
                                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # keep monitor alive
                log.warning("Local monitor error: %s: %s", type(exc).__name__, exc)
                await asyncio.sleep(1.0)

    def unload_all_sync(self) -> None:
        for name in list(self.engines.keys()):
            self._unload_sync(name, "shutdown")


local_manager = SingleWorkerEngineManager(
    models_dir=MODELS_DIR,
    warm_start_hour=_int_env("WARM_START_HOUR", 10),
    warm_end_hour=_int_env("WARM_END_HOUR", 20),
    offhours_idle_unload_sec=_int_env("OFFHOURS_IDLE_UNLOAD_SEC", 1800),
    warm_tz=CFG.warm_tz,
    src_dir=PKG_DIR.parent,
)


async def _run_local_with_fallback(
    img: Image.Image, target: str, settings: dict[str, Any]
) -> dict[str, Any]:
    """Run requested local engine in the single worker; strictly respect enable/disable flags."""
    indra_ok = bool(settings.get("indra_enabled", True))
    en_ok = bool(settings.get("local_en_enabled", True))
    hi_ok = bool(settings.get("local_hi_enabled", True))
    def_lang = str(settings.get("default_local_lang") or "en").lower()

    enabled_map = {
        "indra": indra_ok,
        "local_en": en_ok,
        "local": hi_ok,
    }
    if target in enabled_map and not enabled_map[target]:
        # Strictly refuse to spawn a disabled engine even when explicitly requested.
        raise HTTPException(
            status_code=503,
            detail=f"Local OCR engine '{target}' is disabled in admin settings",
        )

    fb_order: list[str] = []
    if def_lang == "hi":
        if hi_ok:
            fb_order.append("local")
        if en_ok:
            fb_order.append("local_en")
    else:
        if en_ok:
            fb_order.append("local_en")
        if hi_ok:
            fb_order.append("local")

    try:
        return await local_manager.run_local(img, target)
    except HTTPException as primary_exc:
        for fb in fb_order:
            if fb == target or not enabled_map.get(fb, False):
                continue
            try:
                log.info("Local engine %s unavailable (%s); falling back to %s", target, primary_exc.detail, fb)
                res = await local_manager.run_local(img, fb)
                res["fallback_from"] = target
                return res
            except HTTPException:
                continue
        raise primary_exc


# ---------------------------------------------------------------------------
# Deterministic post_rules engine
# ---------------------------------------------------------------------------
ABBREVIATIONS: dict[str, str] = {
    "building": "Bldg",
    "apartment": "Apt",
    "flat": "Flt",
    "road": "Rd",
    "street": "St",
    "near": "Nr",
    "opposite": "Opp",
    "floor": "Flr",
    "society": "Soc",
    "colony": "Col",
    "nagar": "Ngr",
    "lane": "Ln",
    "cross": "X",
    "main": "Mn",
    "block": "Blk",
    "sector": "Sec",
    "extension": "Ext",
    "layout": "Lyt",
    "enclave": "Encl",
    "industrial": "Indl",
    "estate": "Est",
    "marg": "Mrg",
    "chowk": "Chk",
    "gate": "Gt",
    "temple": "Tmpl",
    "hospital": "Hosp",
    "school": "Sch",
    "college": "Coll",
    "market": "Mkt",
    "bazaar": "Bzr",
    "phase": "Ph",
    "pocket": "Pkt",
    "district": "Dist",
    "village": "Vill",
    "tehsil": "Teh",
    "house": "Hse",
    "number": "No",
}
_ABBREV_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(ABBREVIATIONS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def apply_abbreviations(text: str) -> str:
    def repl(match: re.Match[str]) -> str:
        word = match.group(0)
        rep = ABBREVIATIONS[word.lower()]
        return rep.upper() if word.isupper() else rep

    return _ABBREV_RE.sub(repl, text)


def strip_special_text(text: str) -> str:
    """Keep Unicode letters/digits/combining marks/spaces, remove punctuation/symbols."""
    out_lines = []
    for line in text.splitlines():
        kept = []
        for ch in line:
            if ch.isalnum() or ch.isspace() or unicodedata.category(ch).startswith("M"):
                kept.append(ch)
        cleaned = re.sub(r"[ \t]+", " ", "".join(kept)).strip()
        if cleaned:
            out_lines.append(cleaned)
    return "\n".join(out_lines)


def truncate_cleanly(text: str, max_chars: int) -> str:
    """Hard-trim at a word boundary; guarantees len(result) <= max_chars."""
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    if max_chars < len(text) and not text[max_chars].isspace():
        idx = cut.rfind(" ")
        if idx > 0:
            cut = cut[:idx]
    cut = cut.rstrip()
    if len(cut) > max_chars:
        cut = cut[:max_chars]
    return cut


def parse_post_rules(raw: Any) -> dict[str, Any]:
    if raw is None or raw == "":
        return {}
    if isinstance(raw, str):
        try:
            obj = json.loads(raw)
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid post_rules JSON")
    elif isinstance(raw, dict):
        obj = raw
    else:
        raise HTTPException(status_code=400, detail="post_rules must be a JSON object")
    if obj is None:
        return {}
    if not isinstance(obj, dict):
        raise HTTPException(status_code=400, detail="post_rules must be a JSON object")
    rules: dict[str, Any] = {}
    for field in (
        "strip_special",
        "strip_punctuation",
        "digits_only",
        "uppercase",
        "lowercase",
        "titlecase",
        "singleline",
        "abbreviate_address",
    ):
        if field in obj and obj[field] is not None:
            rules[field] = parse_bool(obj[field])
    if "max_chars" in obj and obj["max_chars"] is not None:
        try:
            mc = int(obj["max_chars"])
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="post_rules.max_chars must be an integer")
        if mc < 0:
            raise HTTPException(status_code=400, detail="post_rules.max_chars must be >= 0")
        rules["max_chars"] = mc
    return rules


def _trim_prompt(text: str, max_chars: int) -> str:
    return (
        f"Shorten the text below to at most {max_chars} characters. "
        f"Current length is {len(text)} characters; target maximum is {max_chars} characters. "
        f"Preserve the meaning, address/location detail, and numbers. Return only the shortened text.\n\n{text}"
    )


def _extract_gemini_text(data: Any) -> str:
    parts = data["candidates"][0]["content"]["parts"]
    pieces = []
    for p in parts:
        if isinstance(p, dict) and p.get("thought") is True:
            continue
        if isinstance(p, dict) and "text" in p:
            pieces.append(str(p.get("text", "")))
    return "\n".join(pieces).strip()


async def _gemini_text_trim(result: dict[str, Any], text: str, max_chars: int) -> str | None:
    """One fast text-only trim call using the same Gemini/Gemma model that answered."""
    import httpx

    model = result.get("model_used")
    if not model:
        return None
    keys = db.eligible_keys("gemini", time.time())
    if not keys:
        return None
    key = keys[0]
    prompt = _trim_prompt(text, max_chars)
    payload: dict[str, Any] = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0},
    }
    if model.startswith("gemma"):
        payload["generationConfig"]["thinkingConfig"] = {"thinkingBudget": 0}
    base = _provider_base_url("gemini") or CFG.gemini_api_base
    url = f"{base}/models/{model}:generateContent"
    try:
        async with _http_session() as client:
            resp = await client.post(url, params={"key": key["api_key"]}, json=payload)
    except httpx.HTTPError as exc:
        db.mark_key_error(key["id"], f"trim: {type(exc).__name__}")
        return None
    if resp.status_code == 200:
        try:
            trimmed = _extract_gemini_text(resp.json())
        except Exception:
            db.mark_key_error(key["id"], "trim: malformed response")
            return None
        db.mark_key_success(key["id"])
        return trimmed.strip() if trimmed else None
    body = resp.text[:500]
    if resp.status_code in (401, 403):
        db.mark_key_invalid(key["id"], f"trim HTTP {resp.status_code}: {body[:180]}")
    elif resp.status_code == 429:
        if _is_daily_quota(body):
            db.mark_key_exhausted(key["id"], f"trim HTTP 429: {body[:180]}")
        else:
            db.mark_key_cooldown(key["id"], 60.0, f"trim HTTP 429: {body[:180]}")
    else:
        db.mark_key_error(key["id"], f"trim HTTP {resp.status_code}: {body[:180]}")
    return None


async def _openai_text_trim(
    provider_slug: str, result: dict[str, Any], text: str, max_chars: int
) -> str | None:
    import httpx

    model = result.get("model_used") or db.get_settings()["secondary_model"]
    keys = db.eligible_keys(provider_slug, time.time())
    if not keys:
        return None
    base = _provider_base_url(provider_slug)
    if not base:
        return None
    key = keys[0]
    prompt = _trim_prompt(text, max_chars)
    url = _nvidia_chat_url(model) if provider_slug == "nvidia" else _openai_chat_url(base)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1024,
        "temperature": 0,
    }
    headers = {"Authorization": f"Bearer {key['api_key']}", "Accept": "application/json"}
    try:
        async with _http_session() as client:
            resp = await client.post(url, headers=headers, json=payload)
    except httpx.HTTPError as exc:
        db.mark_key_error(key["id"], f"trim: {type(exc).__name__}")
        return None
    if resp.status_code == 200:
        try:
            trimmed = str(resp.json()["choices"][0]["message"]["content"]).strip()
        except Exception:
            db.mark_key_error(key["id"], "trim: malformed response")
            return None
        db.mark_key_success(key["id"])
        return trimmed or None
    body = resp.text[:500]
    if resp.status_code in (401, 403):
        db.mark_key_invalid(key["id"], f"trim HTTP {resp.status_code}: {body[:180]}")
    elif resp.status_code == 429:
        if _is_daily_quota(body):
            db.mark_key_exhausted(key["id"], f"trim HTTP 429: {body[:180]}")
        else:
            db.mark_key_cooldown(key["id"], 60.0, f"trim HTTP 429: {body[:180]}")
    else:
        db.mark_key_error(key["id"], f"trim HTTP {resp.status_code}: {body[:180]}")
    return None


async def trim_text_with_llm(result: dict[str, Any], text: str, max_chars: int) -> str | None:
    provider = result.get("provider")
    if provider == "gemini":
        return await _gemini_text_trim(result, text, max_chars)
    if provider:
        return await _openai_text_trim(provider, result, text, max_chars)
    return None


async def apply_post_rules(text: str, rules: dict[str, Any], result: dict[str, Any]) -> str:
    if not rules:
        return text
    if rules.get("digits_only"):
        text = re.sub(r"\D+", "", text)
    if rules.get("strip_punctuation"):
        text = re.sub(r"[,;:\-–—/\\|()\[\]{}\"'`]+", " ", text)
        text = re.sub(r"[ \t]{2,}", " ", text).strip()
    if rules.get("strip_special"):
        text = strip_special_text(text)
    if rules.get("abbreviate_address"):
        text = apply_abbreviations(text)
    if rules.get("uppercase"):
        text = text.upper()
    elif rules.get("lowercase"):
        text = text.lower()
    elif rules.get("titlecase"):
        text = text.title()
    if rules.get("singleline"):
        text = re.sub(r"\s+", " ", text).strip()
    max_chars = rules.get("max_chars")
    if isinstance(max_chars, int):
        if len(text) > max_chars:
            if rules.get("abbreviate_address"):
                text = apply_abbreviations(text)
            if result.get("provider") in ("gemini", "nvidia"):
                try:
                    trimmed = await trim_text_with_llm(result, text, max_chars)
                    if trimmed:
                        text = trimmed.strip()
                except Exception as exc:
                    log.warning("LLM trim failed (ignored): %s: %s", type(exc).__name__, exc)
            text = truncate_cleanly(text, max_chars)
        elif max_chars == 0:
            text = ""
    return text


# ---------------------------------------------------------------------------
# Cloud providers with SQLite key pool rotation
# ---------------------------------------------------------------------------
def _detect_mime(image_data: bytes, given: str | None) -> str:
    if given and given.startswith("image/"):
        return given
    if image_data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if image_data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if image_data[:4] == b"RIFF" and image_data[8:12] == b"WEBP":
        return "image/webp"
    if image_data[:2] in (b"II", b"MM"):
        return "image/tiff"
    if image_data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    return "image/png"


def _is_daily_quota(body: str) -> bool:
    t = (body or "").lower()
    return ("per day" in t) or ("perday" in t) or ("daily" in t) or ("per_day" in t)


def _provider_base_url(slug: str) -> str | None:
    row = db.get_provider(slug)
    if row and row.get("enabled"):
        return str(row.get("base_url") or "").rstrip("/") or None
    return None


def _gemini_models_payload(
    model: str,
    prompt_text: str,
    mime: str,
    image_b64: str,
    extra_images: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    gen_cfg: dict[str, Any] = {"temperature": 0}
    parts: list[dict[str, Any]] = [
        {"text": prompt_text},
        {"inline_data": {"mime_type": mime, "data": image_b64}},
    ]
    for ex_mime, ex_b64 in extra_images or []:
        parts.append({"inline_data": {"mime_type": ex_mime, "data": ex_b64}})
    return {
        "contents": [{"parts": parts}],
        "generationConfig": gen_cfg,
    }


async def call_gemini_models(
    image_data: bytes,
    mime: str,
    prompt_text: str,
    models: tuple[str, ...] | list[str],
    extra_images: list[tuple[bytes, str]] | None = None,
) -> dict[str, Any]:
    import httpx

    initial = db.eligible_keys("gemini", time.time())
    if not initial:
        raise CloudError("No enabled Gemini API keys available", 503)

    b64 = base64.b64encode(image_data).decode("ascii")
    extra_b64 = [
        (ex_mime, base64.b64encode(ex_bytes).decode("ascii"))
        for ex_bytes, ex_mime in (extra_images or [])
    ]
    last_err = "no attempt"
    attempted_any = False
    async with _http_session() as client:
        for model in models:
            failed_ids_this_model: set[int] = set()
            model_payload_problem = False
            while True:
                eligible = [
                    k
                    for k in db.eligible_keys("gemini", time.time())
                    if k["id"] not in failed_ids_this_model
                ]
                if not eligible:
                    break
                key = eligible[0]
                attempted_any = True
                base = _provider_base_url("gemini") or CFG.gemini_api_base
                url = f"{base}/models/{model}:generateContent"
                payload = _gemini_models_payload(
                    model, prompt_text, mime, b64, extra_images=extra_b64
                )
                try:
                    resp = await client.post(url, params={"key": key["api_key"]}, json=payload)
                except httpx.HTTPError as exc:
                    msg = f"{type(exc).__name__}: {exc}"
                    db.mark_key_error(key["id"], msg)
                    failed_ids_this_model.add(key["id"])
                    last_err = f"{model}: {type(exc).__name__}"
                    continue

                code = resp.status_code
                body_snip = resp.text[:1000]
                if code == 200:
                    try:
                        text = _extract_gemini_text(resp.json())
                    except Exception:
                        db.mark_key_error(key["id"], "malformed response")
                        failed_ids_this_model.add(key["id"])
                        last_err = f"{model}: malformed response"
                        continue
                    if not text:
                        db.mark_key_success(key["id"])
                        last_err = f"{model}: empty response"
                        model_payload_problem = True
                        log.info(
                            "Gemini model=%s returned empty text key_label=%s; trying next",
                            model,
                            key["label"],
                        )
                        break
                    db.mark_key_success(key["id"])
                    engine_used = "gemma" if model.startswith("gemma") else "gemini"
                    lines = [
                        {"text": ln.strip(), "confidence": 1.0}
                        for ln in text.splitlines()
                        if ln.strip()
                    ]
                    log.info("Gemini model=%s ok key_label=%s", model, key["label"])
                    return {
                        "engine_used": engine_used,
                        "model_used": model,
                        "key_label": key["label"],
                        "provider": "gemini",
                        "text": text,
                        "lines": lines,
                    }
                if code in (401, 403):
                    msg = f"HTTP {code}: {body_snip[:250]}"
                    db.mark_key_invalid(key["id"], msg)
                    last_err = f"{model}: HTTP {code}"
                    continue
                if code == 429:
                    msg = f"HTTP 429: {body_snip[:250]}"
                    if _is_daily_quota(body_snip):
                        db.mark_key_exhausted(key["id"], msg)
                        last_err = f"{model}: HTTP 429 (daily quota exhausted)"
                    else:
                        db.mark_key_cooldown(key["id"], 60.0, msg)
                        last_err = f"{model}: HTTP 429 (cooldown 60s)"
                    continue
                # Other 4xx/5xx: try next key/model for 5xx; model/payload errors (400/404) move to next model.
                msg = f"HTTP {code}: {body_snip[:250]}"
                db.mark_key_error(key["id"], msg)
                last_err = f"{model}: HTTP {code}"
                if code in (400, 404, 405, 422):
                    model_payload_problem = True
                    break
                failed_ids_this_model.add(key["id"])
                continue
            if model_payload_problem:
                continue
    if not attempted_any:
        raise CloudError("No enabled Gemini API keys available", 503)
    raise CloudError(f"Gemini request failed ({last_err})", 502)


async def call_routed_model(
    model: str,
    image_data: bytes,
    mime: str,
    prompt_text: str,
    settings: dict[str, Any],
    extra_images: list[tuple[bytes, str]] | None = None,
) -> dict[str, Any]:
    provider = model_provider(model, settings)
    if provider == "gemini":
        return await call_gemini_models(
            image_data, mime, prompt_text, [model], extra_images=extra_images
        )
    if provider:
        return await call_provider_models(
            provider, image_data, mime, prompt_text, model=model, extra_images=extra_images
        )
    raise CloudError(f"Unknown provider for model: {model}", 400)


def _openai_models_url(base: str) -> str:
    root = (base or "").strip().rstrip("/")
    if root.endswith("/models"):
        return root
    if root.endswith("/chat/completions"):
        root = root[: -len("/chat/completions")]
    return f"{root}/models"


def _openai_chat_url(base: str) -> str:
    root = (base or "").strip().rstrip("/")
    if root.endswith("/chat/completions"):
        return root
    return f"{root}/chat/completions"


def _extract_openai_chat_text(payload: Any) -> str:
    content = payload["choices"][0]["message"]["content"]
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                if part.get("type") == "text":
                    parts.append(str(part.get("text") or ""))
            elif isinstance(part, str):
                parts.append(part)
        content = "\n".join(parts)
    return str(content or "").strip()


async def call_openai_models(
    provider_slug: str,
    image_data: bytes,
    mime: str,
    prompt_text: str,
    model: str | None = None,
    extra_images: list[tuple[bytes, str]] | None = None,
) -> dict[str, Any]:
    """Generic OpenAI-compatible chat-completions adapter for any registered provider."""
    import httpx

    base = _provider_base_url(provider_slug)
    if not base:
        raise CloudError(f"Provider '{provider_slug}' is disabled or missing", 503)
    initial = db.eligible_keys(provider_slug, time.time())
    if not initial:
        raise CloudError(f"No enabled {provider_slug} API keys available", 503)
    model = model or db.get_settings()["secondary_model"]
    b64 = base64.b64encode(image_data).decode("ascii")
    content_parts: list[dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
    ]
    for ex_bytes, ex_mime in extra_images or []:
        ex_b64 = base64.b64encode(ex_bytes).decode("ascii")
        content_parts.append(
            {"type": "image_url", "image_url": {"url": f"data:{ex_mime};base64,{ex_b64}"}}
        )
    content_parts.append({"type": "text", "text": prompt_text})
    url = _openai_chat_url(base)
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": content_parts,
            }
        ],
        "max_tokens": 1024,
        "temperature": 0,
    }
    last_err = "no attempt"
    attempted_any = False
    failed_ids_this_model: set[int] = set()
    async with _http_session() as client:
        while True:
            eligible = [
                k
                for k in db.eligible_keys(provider_slug, time.time())
                if k["id"] not in failed_ids_this_model
            ]
            if not eligible:
                break
            key = eligible[0]
            attempted_any = True
            headers = {"Authorization": f"Bearer {key['api_key']}", "Accept": "application/json"}
            if provider_slug == "openrouter":
                headers["X-Title"] = "OCR Router"
            try:
                resp = await client.post(url, headers=headers, json=payload)
            except httpx.HTTPError as exc:
                msg = f"{type(exc).__name__}: {exc}"
                db.mark_key_error(key["id"], msg)
                failed_ids_this_model.add(key["id"])
                last_err = f"{provider_slug}: {type(exc).__name__}"
                continue
            code = resp.status_code
            body_snip = resp.text[:1000]
            if code == 200:
                try:
                    text = _extract_openai_chat_text(resp.json())
                except Exception:
                    db.mark_key_error(key["id"], "malformed response")
                    failed_ids_this_model.add(key["id"])
                    last_err = f"{provider_slug}: malformed response"
                    continue
                db.mark_key_success(key["id"])
                if not text:
                    last_err = f"{provider_slug}: empty response"
                    log.info(
                        "%s model=%s returned empty text key_label=%s",
                        provider_slug,
                        model,
                        key["label"],
                    )
                    break
                lines = [
                    {"text": ln.strip(), "confidence": 1.0}
                    for ln in text.splitlines()
                    if ln.strip()
                ]
                log.info("%s model=%s ok key_label=%s", provider_slug, model, key["label"])
                return {
                    "engine_used": provider_slug,
                    "model_used": model,
                    "key_label": key["label"],
                    "provider": provider_slug,
                    "text": text,
                    "lines": lines,
                }
            if code in (401, 403):
                msg = f"HTTP {code}: {body_snip[:250]}"
                db.mark_key_invalid(key["id"], msg)
                last_err = f"{provider_slug}: HTTP {code}"
                continue
            if code == 429:
                msg = f"HTTP 429: {body_snip[:250]}"
                if _is_daily_quota(body_snip):
                    db.mark_key_exhausted(key["id"], msg)
                    last_err = f"{provider_slug}: HTTP 429 (daily quota exhausted)"
                else:
                    db.mark_key_cooldown(key["id"], 60.0, msg)
                    last_err = f"{provider_slug}: HTTP 429 (cooldown 60s)"
                continue
            msg = f"HTTP {code}: {body_snip[:250]}"
            db.mark_key_error(key["id"], msg)
            last_err = f"{provider_slug}: HTTP {code}"
            if code in (400, 404, 405, 422):
                break
            failed_ids_this_model.add(key["id"])
            continue
    if not attempted_any:
        raise CloudError(f"No enabled {provider_slug} API keys available", 503)
    raise CloudError(f"{provider_slug} request failed ({last_err})", 502)


def _nvidia_chat_url(model: str) -> str:
    if CFG.nvidia_legacy_api_base:
        return f"{CFG.nvidia_legacy_api_base}/{model}"
    return CFG.nvidia_integrate_base


def _prepare_nvidia_cv_image(image_data: bytes, mime: str) -> tuple[str, bytes]:
    """Nemotron OCR v2 accepts only JPEG/PNG data URIs; convert other images."""
    norm = (mime or "").lower().strip()
    if norm == "image/jpg":
        norm = "image/jpeg"
    if norm in ("image/jpeg", "image/png"):
        return norm, image_data
    with Image.open(io.BytesIO(image_data)) as img:
        if img.mode != "RGB":
            img = img.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return "image/png", buf.getvalue()


def _extract_nvidia_cv_text(payload: Any) -> tuple[str, list[dict[str, Any]]]:
    rows = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise ValueError("missing data list")
    pieces: list[str] = []
    lines: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        detections = row.get("text_detections") or []
        if not isinstance(detections, list):
            continue
        for det in detections:
            if not isinstance(det, dict):
                continue
            pred = det.get("text_prediction")
            if not isinstance(pred, dict):
                continue
            text = str(pred.get("text") or "").strip()
            if not text:
                continue
            pieces.append(text)
            try:
                conf = float(pred.get("confidence")) if pred.get("confidence") is not None else 1.0
            except (TypeError, ValueError):
                conf = 1.0
            line_rec: dict[str, Any] = {"text": text, "confidence": conf}
            bpoly = det.get("bounding_poly") or det.get("bbox")
            if isinstance(bpoly, dict) and isinstance(bpoly.get("vertices"), list):
                pts = [[v.get("x", 0), v.get("y", 0)] for v in bpoly["vertices"] if isinstance(v, dict)]
                if len(pts) >= 2:
                    line_rec["poly"] = pts
            elif isinstance(bpoly, list):
                line_rec["poly"] = bpoly
            lines.append(line_rec)
    return "\n".join(pieces).strip(), lines


def _extract_nvidia_chat_text(payload: Any) -> str:
    content = payload["choices"][0]["message"]["content"]
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                if part.get("type") == "text":
                    parts.append(str(part.get("text") or ""))
            elif isinstance(part, str):
                parts.append(part)
        content = "\n".join(parts)
    return str(content or "").strip()


async def call_nvidia_models(
    image_data: bytes,
    mime: str,
    prompt_text: str,
    model: str | None = None,
    extra_images: list[tuple[bytes, str]] | None = None,
) -> dict[str, Any]:
    """Model-aware NVIDIA adapter supporting both public NIM endpoints.

    - nvidia/nemotron-ocr-v2 -> CV endpoint (structured OCR detections, single image, no prompt)
    - every other NVIDIA model -> Integrate /v1/chat/completions (vision chat, multi-image)
    """
    import httpx

    if not _provider_base_url("nvidia"):
        raise CloudError("Provider 'nvidia' is disabled or missing", 503)
    initial = db.eligible_keys("nvidia", time.time())
    if not initial:
        raise CloudError("No enabled nvidia API keys available", 503)
    model = model or db.get_settings()["secondary_model"]
    is_cv = model == DEFAULT_NVIDIA_CV_MODEL
    if is_cv and extra_images:
        raise CloudError(
            f"{model} supports only 1 image per request; use a vision chat model for multi-image",
            400,
        )
    if is_cv:
        cv_mime, cv_bytes = await asyncio.to_thread(_prepare_nvidia_cv_image, image_data, mime)
        b64 = base64.b64encode(cv_bytes).decode("ascii")
        url = CFG.nvidia_cv_base
        payload: dict[str, Any] = {
            "input": [{"type": "image_url", "url": f"data:{cv_mime};base64,{b64}"}],
        }
    else:
        b64 = base64.b64encode(image_data).decode("ascii")
        content_parts: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
        ]
        for ex_bytes, ex_mime in extra_images or []:
            ex_b64 = base64.b64encode(ex_bytes).decode("ascii")
            content_parts.append(
                {"type": "image_url", "image_url": {"url": f"data:{ex_mime};base64,{ex_b64}"}}
            )
        content_parts.append({"type": "text", "text": prompt_text})
        url = _nvidia_chat_url(model)
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": content_parts,
                }
            ],
            "max_tokens": 1024,
            "temperature": 0,
        }
    last_err = "no attempt"
    attempted_any = False
    failed_ids: set[int] = set()
    async with _http_session() as client:
        while True:
            eligible = [
                k for k in db.eligible_keys("nvidia", time.time()) if k["id"] not in failed_ids
            ]
            if not eligible:
                break
            key = eligible[0]
            attempted_any = True
            headers = {"Authorization": f"Bearer {key['api_key']}", "Accept": "application/json"}
            try:
                resp = await client.post(url, headers=headers, json=payload)
            except httpx.HTTPError as exc:
                msg = f"{type(exc).__name__}: {exc}"
                db.mark_key_error(key["id"], msg)
                failed_ids.add(key["id"])
                last_err = f"{model}: {type(exc).__name__}"
                continue
            code = resp.status_code
            body_snip = resp.text[:1000]
            if code == 200:
                try:
                    if is_cv:
                        text, lines = _extract_nvidia_cv_text(resp.json())
                    else:
                        text = _extract_nvidia_chat_text(resp.json())
                        lines = [
                            {"text": ln.strip(), "confidence": 1.0}
                            for ln in text.splitlines()
                            if ln.strip()
                        ]
                except Exception:
                    db.mark_key_error(key["id"], "malformed response")
                    failed_ids.add(key["id"])
                    last_err = f"{model}: malformed response"
                    continue
                db.mark_key_success(key["id"])
                if not text:
                    last_err = f"{model}: empty response"
                    log.info(
                        "NVIDIA model=%s returned empty text key_label=%s", model, key["label"]
                    )
                    break
                log.info(
                    "NVIDIA model=%s endpoint=%s ok key_label=%s",
                    model,
                    "cv" if is_cv else "integrate",
                    key["label"],
                )
                return {
                    "engine_used": "nvidia",
                    "model_used": model,
                    "key_label": key["label"],
                    "provider": "nvidia",
                    "text": text,
                    "lines": lines,
                }
            if code in (401, 403):
                msg = f"HTTP {code}: {body_snip[:250]}"
                db.mark_key_invalid(key["id"], msg)
                last_err = f"{model}: HTTP {code}"
                continue
            if code == 429:
                msg = f"HTTP 429: {body_snip[:250]}"
                if _is_daily_quota(body_snip):
                    db.mark_key_exhausted(key["id"], msg)
                    last_err = f"{model}: HTTP 429 (daily quota exhausted)"
                else:
                    db.mark_key_cooldown(key["id"], 60.0, msg)
                    last_err = f"{model}: HTTP 429 (cooldown 60s)"
                continue
            if code in (400, 404, 405, 422):
                last_err = f"{model}: HTTP {code}"
                break
            msg = f"HTTP {code}: {body_snip[:250]}"
            db.mark_key_error(key["id"], msg)
            last_err = f"{model}: HTTP {code}"
            failed_ids.add(key["id"])
            continue
    if not attempted_any:
        raise CloudError("No enabled nvidia API keys available", 503)
    raise CloudError(f"NVIDIA request failed ({last_err})", 502)


def _mistral_ocr_url(base: str) -> str:
    root = (base or "").strip().rstrip("/")
    if root.endswith("/ocr"):
        return root
    if root.endswith("/chat/completions"):
        root = root[: -len("/chat/completions")]
    return f"{root}/ocr"


async def call_mistral_ocr(
    image_data: bytes,
    mime: str,
    prompt_text: str,
    model: str = DEFAULT_MISTRAL_OCR_MODEL,
) -> dict[str, Any]:
    """Mistral dedicated document OCR endpoint (/v1/ocr)."""
    import httpx

    base = _provider_base_url("mistral")
    if not base:
        raise CloudError("Provider 'mistral' is disabled or missing", 503)
    initial = db.eligible_keys("mistral", time.time())
    if not initial:
        raise CloudError("No enabled mistral API keys available", 503)
    cv_mime, cv_bytes = await asyncio.to_thread(_prepare_nvidia_cv_image, image_data, mime)
    b64 = base64.b64encode(cv_bytes).decode("ascii")
    url = _mistral_ocr_url(base)
    payload = {
        "model": model,
        "document": {
            "type": "image_url",
            "image_url": f"data:{cv_mime};base64,{b64}",
        },
    }
    last_err = "no attempt"
    attempted_any = False
    failed_ids: set[int] = set()
    async with _http_session() as client:
        while True:
            eligible = [
                k for k in db.eligible_keys("mistral", time.time()) if k["id"] not in failed_ids
            ]
            if not eligible:
                break
            key = eligible[0]
            attempted_any = True
            headers = {"Authorization": f"Bearer {key['api_key']}", "Accept": "application/json"}
            try:
                resp = await client.post(url, headers=headers, json=payload)
            except httpx.HTTPError as exc:
                msg = f"{type(exc).__name__}: {exc}"
                db.mark_key_error(key["id"], msg)
                failed_ids.add(key["id"])
                last_err = f"{model}: {type(exc).__name__}"
                continue
            code = resp.status_code
            body_snip = resp.text[:1000]
            if code == 200:
                try:
                    raw = resp.json()
                    pages = raw.get("pages") if isinstance(raw, dict) else None
                    if not isinstance(pages, list):
                        raise ValueError("missing pages list")
                    chunks: list[str] = []
                    for page in pages:
                        if not isinstance(page, dict):
                            continue
                        md = page.get("markdown")
                        if md is None:
                            md = page.get("text")
                        if md and str(md).strip():
                            chunks.append(str(md).strip())
                    text = "\n\n".join(chunks).strip()
                except Exception:
                    db.mark_key_error(key["id"], "malformed response")
                    failed_ids.add(key["id"])
                    last_err = f"{model}: malformed response"
                    continue
                db.mark_key_success(key["id"])
                if not text:
                    last_err = f"{model}: empty response"
                    log.info(
                        "Mistral OCR model=%s returned empty text key_label=%s", model, key["label"]
                    )
                    break
                lines = [
                    {"text": ln.strip(), "confidence": 1.0}
                    for ln in text.splitlines()
                    if ln.strip()
                ]
                log.info("Mistral OCR model=%s endpoint=/ocr ok key_label=%s", model, key["label"])
                return {
                    "engine_used": "mistral",
                    "model_used": model,
                    "key_label": key["label"],
                    "provider": "mistral",
                    "text": text,
                    "lines": lines,
                }
            if code in (401, 403):
                msg = f"HTTP {code}: {body_snip[:250]}"
                db.mark_key_invalid(key["id"], msg)
                last_err = f"{model}: HTTP {code}"
                continue
            if code == 429:
                msg = f"HTTP 429: {body_snip[:250]}"
                if _is_daily_quota(body_snip):
                    db.mark_key_exhausted(key["id"], msg)
                    last_err = f"{model}: HTTP 429 (daily quota exhausted)"
                else:
                    db.mark_key_cooldown(key["id"], 60.0, msg)
                    last_err = f"{model}: HTTP 429 (cooldown 60s)"
                continue
            if code in (400, 404, 405, 422):
                last_err = f"{model}: HTTP {code}"
                break
            msg = f"HTTP {code}: {body_snip[:250]}"
            db.mark_key_error(key["id"], msg)
            last_err = f"{model}: HTTP {code}"
            failed_ids.add(key["id"])
            continue
    if not attempted_any:
        raise CloudError("No enabled mistral API keys available", 503)
    raise CloudError(f"Mistral OCR request failed ({last_err})", 502)


async def call_provider_models(
    provider_slug: str,
    image_data: bytes,
    mime: str,
    prompt_text: str,
    model: str | None = None,
    extra_images: list[tuple[bytes, str]] | None = None,
) -> dict[str, Any]:
    if provider_slug == "nvidia":
        return await call_nvidia_models(
            image_data, mime, prompt_text, model=model, extra_images=extra_images
        )
    if provider_slug == "mistral":
        resolved = model or db.get_settings()["secondary_model"]
        if resolved.startswith("mistral-ocr"):
            if extra_images:
                raise CloudError(
                    f"{resolved} supports only 1 image per request; use a vision chat model for multi-image",
                    400,
                )
            return await call_mistral_ocr(image_data, mime, prompt_text, model=resolved)
    return await call_openai_models(
        provider_slug, image_data, mime, prompt_text, model=model, extra_images=extra_images
    )


async def call_nvidia_current_model(
    image_data: bytes,
    mime: str,
    prompt_text: str,
    model: str | None = None,
) -> dict[str, Any]:
    return await call_nvidia_models(image_data, mime, prompt_text, model=model)


# ---------------------------------------------------------------------------
# Smart routing, model chains, model discovery
# ---------------------------------------------------------------------------
def _dedupe_models(models: list[str]) -> list[str]:
    out: list[str] = []
    for model in models:
        model = str(model or "").strip()
        if model and MODEL_ID_RE.fullmatch(model) and model not in out:
            out.append(model)
    return out


def model_provider(model: str, settings: dict[str, Any] | None = None) -> str | None:
    """Resolve a model id to its enabled provider slug using the live catalog."""
    if not model:
        return None
    providers = db.list_providers(enabled_only=True)
    with _MODEL_CACHE_LOCK:
        cached = _models_cache.get("data") or {}
    provider_models = cached.get("providers") or {}
    for p in providers:
        if p["kind"] == "gemini" and (model.startswith("gemini-") or model.startswith("gemma-")):
            return p["slug"]
    for p in providers:
        if p["slug"] == "mistral" and model.startswith("mistral-ocr"):
            return p["slug"]
    for p in providers:
        if model in (provider_models.get(p["slug"]) or []):
            return p["slug"]
    for p in providers:
        if p["slug"] == "openrouter" and (
            model.endswith(":free")
            or model.endswith(":batch")
            or model.endswith(":tee")
            or model == "openrouter/free"
        ):
            return p["slug"]
    for p in providers:
        if p["kind"] == "openai" and (
            model.startswith(f"{p['slug']}/")
            or (p["slug"] == "nvidia" and "/" in model and ":" not in model)
        ):
            return p["slug"]
    if settings and model == settings.get("secondary_model"):
        for p in providers:
            if p["kind"] == "openai" and model in (provider_models.get(p["slug"]) or []):
                return p["slug"]
    return None


def configured_model_chain(settings: dict[str, Any], mode: str = "standard") -> list[str]:
    primary = settings.get("primary_model") or DEFAULT_PRIMARY_MODEL
    light = settings.get("light_model") or DEFAULT_LIGHT_MODEL
    fallbacks = settings.get("fallback_models") or []
    if mode == "light":
        ordered = [light, primary, *list(fallbacks)]
    else:
        ordered = [primary, *list(fallbacks)]
    chain = _dedupe_models(ordered)
    if not chain:
        chain = _dedupe_models([DEFAULT_PRIMARY_MODEL, *DEFAULT_FALLBACK_MODELS])
    return chain


STRICT_VERBATIM_GUARD = (
    "CRITICAL: Transcribe ONLY characters literally visible in the image. "
    "Do NOT guess, autocorrect, infer, translate, or fill in missing/unclear text. "
    "If unreadable, output an empty string."
)


def build_effective_prompt(
    settings: dict[str, Any],
    custom_prompt: str | None,
    strict_verbatim: bool = False,
) -> str:
    """A request custom prompt replaces the global system prompt.

    The global system prompt applies only when no custom prompt is supplied.
    """
    if custom_prompt is not None and custom_prompt.strip():
        base = custom_prompt.strip()
    else:
        system_prompt = str(settings.get("system_prompt") or "").strip()
        base = f"{system_prompt}\n\n{DEFAULT_PROMPT}" if system_prompt else DEFAULT_PROMPT
    if strict_verbatim:
        base = f"{STRICT_VERBATIM_GUARD}\n\n{base}"
    return base


def choose_local_lang(
    engine: str,
    language: str,
    custom_prompt: str | None,
    settings: dict[str, Any] | None = None,
) -> str:
    s = settings or db.get_settings()
    en_ok = bool(s.get("local_en_enabled", True))
    hi_ok = bool(s.get("local_hi_enabled", True))
    def_lang = s.get("default_local_lang", "en")
    if def_lang not in ("en", "hi"):
        def_lang = "en"

    if engine in ("local_en", "rapidocr_en") or language == "en":
        return "en"
    if engine in ("local", "local_hi", "rapidocr_hi") or language == "hi":
        return "hi"
    if def_lang == "en" and en_ok:
        return "en"
    if def_lang == "hi" and hi_ok:
        return "hi"
    return "en" if en_ok else "hi"


def analyze_image_route(
    img: Image.Image,
    custom_prompt: str | None,
    settings: dict[str, Any],
    language: str = "auto",
) -> dict[str, Any]:
    """Heuristic smart router: document size + text/edge density + contrast + prompt intent."""
    import numpy as np

    pixels = img.width * img.height
    max_side = max(1, min(256, img.width, img.height))
    scale = max_side / max(img.width, img.height)
    small_w = max(8, int(img.width * scale))
    small_h = max(8, int(img.height * scale))
    gray = img.convert("L").resize((small_w, small_h))
    arr = np.asarray(gray, dtype=np.float32)
    contrast = float(arr.std())
    edge_arr = np.asarray(gray.filter(ImageFilter.FIND_EDGES), dtype=np.float32)
    edge_density = float((edge_arr > 40).mean())
    prompt_intent = bool(
        re.search(
            r"\b(receipt|invoice|table|handwrit|translate|summari[sz]e|extract fields|json|form|passport|aadhaar|pan card)\b",
            custom_prompt or "",
            re.IGNORECASE,
        )
    )
    devanagari_prompt = any("\u0900" <= ch <= "\u097f" for ch in (custom_prompt or ""))
    small_crop = pixels <= int(settings.get("small_crop_max_pixels") or 250000)
    tq = triage.analyze_image_quality(img)
    smart = bool(settings.get("smart_routing", True))
    # Route small non-blurry crops to light_model when smart routing is enabled.
    # Explicit complex prompts (e.g. multi-field extraction / JSON / tables) stay on
    # standard/primary_model for highest accuracy.
    light_route = bool(
        smart
        and small_crop
        and not prompt_intent
        and tq["archetype"] != "blurry_photo"
    )
    reasons = [
        "smart=on" if smart else "smart=off",
        f"archetype={tq['archetype']}",
        "small_crop" if small_crop else "standard_size",
    ]
    if custom_prompt is not None:
        reasons.append("custom_prompt")
    reasons.append(f"edge_density={edge_density:.3f}")
    reasons.append(f"blur_var={tq['blur_var']:.1f}")
    reasons.append(f"skew={tq['skew_deg']:.1f}")
    if prompt_intent:
        reasons.append("complex_prompt_intent")
    if devanagari_prompt:
        reasons.append("devanagari_prompt")
    reasons.append("language=" + (language or "auto"))
    return {
        "mode": "light" if light_route else "standard",
        "light_route": light_route,
        "small_crop": small_crop,
        "pixels": pixels,
        "edge_density": round(edge_density, 4),
        "contrast": round(contrast, 1),
        "prompt_intent": prompt_intent,
        "devanagari_prompt": devanagari_prompt,
        "triage": tq,
        "reason": " ".join(reasons),
    }


_MODEL_CACHE_LOCK = threading.Lock()
_models_cache: dict[str, Any] = {"at": 0.0, "data": None}
MODEL_CACHE_TTL_SEC = 600


def _is_gemini_family_model(model: str) -> bool:
    return bool(model) and (model.startswith("gemini-") or model.startswith("gemma-"))


async def _fetch_gemini_catalog(
    client: Any, base: str, api_key: str
) -> tuple[list[str], str | None]:
    """Fetch all Gemini/Gemma generateContent models, following nextPageToken."""
    found: list[str] = []
    page_token = ""
    params: dict[str, Any] = {"key": api_key, "pageSize": 1000}
    for _ in range(50):
        if page_token:
            params["pageToken"] = page_token
        try:
            resp = await client.get(f"{base}/models", params=params)
        except Exception as exc:
            return found, redact_secrets(f"{type(exc).__name__}: {exc}")[:200]
        if resp.status_code != 200:
            return found, f"HTTP {resp.status_code}"
        try:
            payload = resp.json()
        except Exception:
            return found, "invalid JSON response"
        items = payload.get("models", []) if isinstance(payload, dict) else []
        for item in items if isinstance(items, list) else []:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "")
            if name.startswith("models/"):
                name = name[len("models/") :]
            methods = item.get("supportedGenerationMethods")
            if methods and "generateContent" not in methods:
                continue
            if _is_gemini_family_model(name) and MODEL_ID_RE.fullmatch(name):
                found.append(name)
        next_token = payload.get("nextPageToken") if isinstance(payload, dict) else ""
        if not next_token:
            break
        next_str = str(next_token)
        if next_str == page_token:
            break
        page_token = next_str
    return found, None


async def _fetch_openai_catalog(
    client: Any,
    base: str,
    api_key: str | None = None,
    provider_slug: str | None = None,
) -> tuple[list[str], str | None]:
    """Fetch an OpenAI-compatible /models catalog. api_key=None performs a public request."""
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        resp = await client.get(_openai_models_url(base), headers=headers)
    except Exception as exc:
        return [], redact_secrets(f"{type(exc).__name__}: {exc}")[:200]
    if resp.status_code != 200:
        return [], f"HTTP {resp.status_code}"
    try:
        payload = resp.json()
    except Exception:
        return [], "invalid JSON response"
    if isinstance(payload, dict):
        raw_items = payload.get("data") or payload.get("models") or []
    elif isinstance(payload, list):
        raw_items = payload
    else:
        raw_items = []
    candidates: list[tuple[int, str, str]] = []
    for item in raw_items if isinstance(raw_items, list) else []:
        if isinstance(item, dict):
            name = str(item.get("id") or item.get("name") or "")
        else:
            name = str(item or "")
        if name.startswith("models/"):
            name = name[len("models/") :]
        if not name or not MODEL_ID_RE.fullmatch(name):
            continue
        priority = 0
        if provider_slug == "openrouter":
            arch = item.get("architecture") if isinstance(item, dict) else None
            mods = arch.get("input_modalities") if isinstance(arch, dict) else None
            if isinstance(mods, list) and mods:
                mods_l = {str(x).lower() for x in mods}
                if "image" not in mods_l:
                    continue
            is_free = name.endswith(":free") or name == "openrouter/free"
            priority = 0 if is_free else 1
        candidates.append((priority, name.lower(), name))
    if provider_slug == "openrouter":
        candidates.sort(key=lambda t: (t[0], t[1]))
    found: list[str] = []
    for _prio, _lower, name in candidates:
        if name not in found:
            found.append(name)
    return found, None


def _fallback_catalog_for(slug: str, settings: dict[str, Any]) -> list[str]:
    """Provider-aware static fallback list used when a live catalog is unavailable."""
    if slug == "gemini":
        configured = [
            settings.get("primary_model"),
            settings.get("light_model"),
            *(settings.get("fallback_models") or []),
        ]
        candidates = [
            str(m).strip()
            for m in configured
            if isinstance(m, str) and _is_gemini_family_model(m.strip())
        ]
        candidates.extend(DEFAULT_GEMINI_MODELS)
        return _dedupe_models(candidates)
    if slug == "nvidia":
        secondary = str(settings.get("secondary_model") or "").strip()
        candidates: list[str] = []
        if secondary and not _is_gemini_family_model(secondary) and "/" in secondary:
            candidates.append(secondary)
        candidates.extend(DEFAULT_NVIDIA_MODELS)
        return _dedupe_models(candidates)
    if slug == "openrouter":
        secondary = str(settings.get("secondary_model") or "").strip()
        candidates = []
        if secondary and (
            secondary.endswith(":free") or secondary in DEFAULT_OPENROUTER_FREE_MODELS
        ):
            candidates.append(secondary)
        candidates.extend(DEFAULT_OPENROUTER_FREE_MODELS)
        return _dedupe_models(candidates)
    if slug == "mistral":
        secondary = str(settings.get("secondary_model") or "").strip()
        candidates = []
        if secondary.startswith("mistral-"):
            candidates.append(secondary)
        candidates.append(DEFAULT_MISTRAL_OCR_MODEL)
        return _dedupe_models(candidates)
    return []


async def discover_models(force: bool = False) -> dict[str, Any]:
    now = time.time()
    with _MODEL_CACHE_LOCK:
        cached = _models_cache.get("data")
        cached_at = float(_models_cache.get("at") or 0.0)
        if not force and cached and (now - cached_at) < MODEL_CACHE_TTL_SEC:
            result = dict(cached)
            result["cached"] = True
            return result

    settings = db.get_settings()
    keys = db.list_keys()
    all_providers = db.list_providers()
    keys_by_provider: dict[str, list[dict[str, Any]]] = {}
    total_keys_by_provider: dict[str, int] = {}
    for key in keys:
        slug = str(key.get("provider") or "")
        if not slug:
            continue
        total_keys_by_provider[slug] = total_keys_by_provider.get(slug, 0) + 1
        if key.get("enabled"):
            keys_by_provider.setdefault(slug, []).append(key)

    provider_models: dict[str, list[str]] = {}
    sources: dict[str, str] = {}
    errors: dict[str, str] = {}
    provider_status: dict[str, dict[str, Any]] = {}

    async with _http_session() as client:
        for prov in all_providers:
            slug = str(prov["slug"])
            kind = str(prov["kind"])
            enabled = bool(prov.get("enabled"))
            pkeys = keys_by_provider.get(slug, [])
            if not enabled:
                provider_status[slug] = {
                    "slug": slug,
                    "kind": kind,
                    "enabled": False,
                    "source": "disabled",
                    "model_count": 0,
                    "key_count": total_keys_by_provider.get(slug, 0),
                    "enabled_key_count": len(pkeys),
                    "needs_key": len(pkeys) == 0,
                    "public_catalog": False,
                    "error": None,
                }
                continue

            base = str(prov["base_url"]).rstrip("/")
            if kind == "gemini" and not base:
                base = CFG.gemini_api_base
            if kind == "openai" and slug == "nvidia":
                # NVIDIA's chat endpoint and model-catalog endpoint live on
                # different bases. CFG.nvidia_models_base points at the catalog
                # URL itself, while discovery appends "/models".
                base = CFG.nvidia_models_base
                if base.endswith("/models"):
                    base = base[: -len("/models")]

            found: list[str] = []
            err_msg: str | None = None
            used_public = False
            attempted = False

            if kind == "gemini":
                for key in pkeys[:2]:
                    attempted = True
                    batch, err = await _fetch_gemini_catalog(client, base, key["api_key"])
                    if batch:
                        found.extend(batch)
                        err_msg = err
                        break
                    err_msg = err or "empty model list"
            else:
                for key in pkeys[:2]:
                    attempted = True
                    batch, err = await _fetch_openai_catalog(
                        client, base, key["api_key"], provider_slug=slug
                    )
                    if batch:
                        found.extend(batch)
                        err_msg = err
                        break
                    err_msg = err or "empty model list"
                if not found and slug in ("nvidia", "openrouter"):
                    # NVIDIA and OpenRouter expose public model catalogs. When
                    # no key is saved (or stored keys fail), still show options.
                    batch, pub_err = await _fetch_openai_catalog(
                        client, base, None, provider_slug=slug
                    )
                    if batch:
                        found.extend(batch)
                        err_msg = pub_err
                        used_public = True
                    elif not attempted:
                        err_msg = pub_err or "empty model list"

            if found:
                if slug == "nvidia" and DEFAULT_NVIDIA_CV_MODEL not in found:
                    # The OCR CV model is served from ai.api.nvidia.com and is
                    # not listed by the Integrate /v1/models catalog.
                    found.append(DEFAULT_NVIDIA_CV_MODEL)
                if slug == "mistral" and DEFAULT_MISTRAL_OCR_MODEL not in found:
                    found.append(DEFAULT_MISTRAL_OCR_MODEL)
                provider_models[slug] = _dedupe_models(found)
                sources[slug] = "api"
                if err_msg:
                    errors[slug] = err_msg
                else:
                    errors.pop(slug, None)
            else:
                fallback = _fallback_catalog_for(slug, settings)
                if fallback:
                    provider_models[slug] = fallback
                    sources[slug] = "fallback"
                    if err_msg:
                        errors[slug] = err_msg
                elif not pkeys:
                    sources[slug] = "no-keys"
                    errors[slug] = "no enabled API keys"
                else:
                    provider_models[slug] = []
                    sources[slug] = "none"
                    errors[slug] = err_msg or "empty model list"

            provider_status[slug] = {
                "slug": slug,
                "kind": kind,
                "enabled": True,
                "source": sources.get(slug, "none"),
                "model_count": len(provider_models.get(slug, [])),
                "key_count": total_keys_by_provider.get(slug, 0),
                "enabled_key_count": len(pkeys),
                "needs_key": len(pkeys) == 0,
                "public_catalog": used_public,
                "error": errors.get(slug),
            }

    data = {
        "ok": True,
        "providers": provider_models,
        "gemini": provider_models.get("gemini", []),
        "nvidia": provider_models.get("nvidia", []),
        "sources": sources,
        "errors": errors,
        "provider_status": provider_status,
        "fetched_at": now,
        "fetched_at_ist": now_ist().strftime("%Y-%m-%d %H:%M:%S %Z"),
        "cached": False,
    }
    with _MODEL_CACHE_LOCK:
        _models_cache["at"] = now
        _models_cache["data"] = dict(data)
    return data


# ---------------------------------------------------------------------------
# Admin session / login lockout state
# ---------------------------------------------------------------------------
_LOGIN_LOCK = threading.Lock()
_login_attempts: dict[str, dict[str, float]] = {}


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(text: str) -> bytes:
    pad = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + pad)


def _extract_session_sid(token: str | None) -> str | None:
    if not token or "." not in token:
        return None
    try:
        payload_part, sig_part = token.split(".", 1)
        payload = _b64url_decode(payload_part)
        sig = _b64url_decode(sig_part)
        expected = hmac.new(CFG.session_secret.encode("utf-8"), payload, hashlib.sha256).digest()
        if not hmac.compare_digest(sig, expected):
            return None
        parts = payload.decode("ascii").split(".")
        if parts[0] != "admin":
            return None
        exp = int(parts[1])
        if exp <= int(time.time()):
            return None
        return parts[2] if len(parts) >= 3 else ""
    except Exception:
        return None


def make_session_token() -> str:
    exp = int(time.time()) + ADMIN_SESSION_TTL_SEC
    sid = secrets.token_urlsafe(16)
    payload = f"admin.{exp}.{sid}".encode("ascii")
    sig = hmac.new(CFG.session_secret.encode("utf-8"), payload, hashlib.sha256).digest()
    db.create_admin_session(sid, float(exp))
    return f"{_b64url(payload)}.{_b64url(sig)}"


def verify_session_token(token: str | None) -> bool:
    sid = _extract_session_sid(token)
    if sid is None:
        return False
    if sid == "":
        return True
    return db.is_admin_session_active(sid)


CSRF_HEADER = "x-requested-with"
CSRF_VALUE = "ocr-admin"


def _admin_csrf_ok(request: Request) -> bool:
    return (request.headers.get(CSRF_HEADER) or "").strip() == CSRF_VALUE


def require_admin(request: Request) -> None:
    token = request.cookies.get(COOKIE_NAME)
    if not verify_session_token(token):
        raise HTTPException(status_code=401, detail="Admin authentication required")
    if request.method.upper() not in ("GET", "HEAD", "OPTIONS") and not _admin_csrf_ok(request):
        raise HTTPException(status_code=403, detail="Missing anti-CSRF request header")


def _login_locked(ip: str, now: float) -> float:
    with _LOGIN_LOCK:
        entry = _login_attempts.get(ip)
        if not entry:
            return 0.0
        remaining = entry.get("locked_until", 0.0) - now
        if remaining > 0:
            return remaining
        if entry.get("locked_until", 0.0) > 0 and entry.get("locked_until", 0.0) <= now:
            _login_attempts.pop(ip, None)
        return 0.0


def _login_note_failure(ip: str, now: float) -> None:
    with _LOGIN_LOCK:
        entry = _login_attempts.setdefault(ip, {"fails": 0.0, "locked_until": 0.0})
        entry["fails"] = entry.get("fails", 0.0) + 1
        if entry["fails"] >= LOGIN_MAX_FAILURES:
            entry["locked_until"] = now + LOGIN_LOCKOUT_SEC


def _login_note_success(ip: str) -> None:
    with _LOGIN_LOCK:
        _login_attempts.pop(ip, None)


# ---------------------------------------------------------------------------
# FastAPI app / middleware / routes
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    loop = asyncio.get_running_loop()
    try:
        loop.add_signal_handler(signal.SIGUSR1, local_manager.force_unload.set)
    except Exception:
        pass
    monitor = asyncio.create_task(local_manager.monitor_loop())
    log.info(
        "Startup complete version=3 rss_mb=%.1f local_idle_unload_sec=%d onnx_threads=1 sandboxed=%s",
        current_rss_mb(),
        local_manager.idle_unload_sec,
        os.environ.get("OCR_SANDBOXED") == "1",
    )
    try:
        yield
    finally:
        monitor.cancel()
        try:
            await monitor
        except (asyncio.CancelledError, Exception):
            pass
        global _SHARED_HTTP_CLIENT
        if _SHARED_HTTP_CLIENT is not None and not _SHARED_HTTP_CLIENT.is_closed:
            try:
                await _SHARED_HTTP_CLIENT.aclose()
            except Exception:
                pass
            _SHARED_HTTP_CLIENT = None
        async with local_manager.sem:
            await asyncio.to_thread(local_manager.unload_all_sync)
        log.info("Shutdown complete")


app = FastAPI(title="OCR Router v3", version="3.0.0", lifespan=lifespan)


def _apply_security_headers(resp: Response, request: Request | None = None, path: str = "") -> None:
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["X-Robots-Tag"] = "noindex, nofollow"
    resp.headers["Referrer-Policy"] = "no-referrer"
    resp.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=(), payment=()"
    if path.startswith("/admin"):
        resp.headers["Cross-Origin-Opener-Policy"] = "same-origin"
        resp.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    if _is_https_request(request):
        resp.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"


@app.middleware("http")
async def cors_and_security_middleware(request: Request, call_next):
    path = request.url.path
    method = request.method.upper()
    cors_path = path == "/ocr" or path == "/health"
    if path.startswith("/admin/api/") and method not in ("GET", "HEAD", "OPTIONS"):
        # Custom header requirement blocks cross-site form CSRF. Login has no cookie
        # yet, so enforce it there too; authenticated routes return 401 before 403.
        if path == "/admin/api/login" or request.cookies.get(COOKIE_NAME):
            if not _admin_csrf_ok(request):
                resp = JSONResponse(
                    status_code=403, content={"detail": "Missing anti-CSRF request header"}
                )
                _apply_security_headers(resp, request, path)
                return resp
    if cors_path and method == "OPTIONS":
        resp = Response(status_code=200)
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        resp.headers["Access-Control-Allow-Headers"] = "X-API-Key, Content-Type"
        resp.headers["Access-Control-Max-Age"] = "600"
        _apply_security_headers(resp, request, path)
        return resp
    resp = await call_next(request)
    if cors_path:
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        resp.headers["Access-Control-Allow-Headers"] = "X-API-Key, Content-Type"
    _apply_security_headers(resp, request, path)
    return resp


def _host_ram_mb() -> dict[str, float | None]:
    total_kb = avail_kb = None
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("MemTotal:"):
                    total_kb = int(ln.split()[1])
                elif ln.startswith("MemAvailable:"):
                    avail_kb = int(ln.split()[1])
                if total_kb is not None and avail_kb is not None:
                    break
    except Exception:
        return {"total_ram_mb": None, "available_ram_mb": None, "used_ram_mb": None, "used_ram_pct": None}
    if not total_kb or avail_kb is None:
        return {"total_ram_mb": None, "available_ram_mb": None, "used_ram_mb": None, "used_ram_pct": None}
    total_mb = round(total_kb / 1024.0, 1)
    avail_mb = round(avail_kb / 1024.0, 1)
    used_mb = round(max(0.0, total_mb - avail_mb), 1)
    pct = round((used_mb / total_mb) * 100.0, 1) if total_mb > 0 else 0.0
    return {
        "total_ram_mb": total_mb,
        "available_ram_mb": avail_mb,
        "used_ram_mb": used_mb,
        "used_ram_pct": pct,
    }


def _available_engines() -> list[str]:
    s = db.get_settings()
    engines: list[str] = []
    if s.get("indra_enabled", True):
        engines.append("indra")
    if s.get("local_en_enabled", True):
        engines.append("local_en")
    if s.get("local_hi_enabled", True):
        engines.append("local")
    for prov in db.list_providers(enabled_only=True):
        slug = str(prov["slug"])
        if db.provider_enabled_count(slug) > 0:
            if slug not in engines:
                engines.append(slug)
            if prov["kind"] == "gemini" and "gemma" not in engines:
                engines.append("gemma")
    return engines


def build_health() -> dict[str, Any]:
    now = now_ist()
    settings = db.get_settings()
    load_avg = os.getloadavg()
    ram = _host_ram_mb()
    return {
        "status": "ok",
        "mode": "on_demand",
        "local_time_ist": now.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "load_1m": round(float(load_avg[0]), 2),
        "load_5m": round(float(load_avg[1]), 2),
        "active_threads": 1,
        "onnx_threads": 1,
        "local_model": "indra_ocr",
        "local_models": {
            "indra": "indra_ocr (default, threads=1)",
            "local_en": LOCAL_MODEL_EN,
            "local": LOCAL_MODEL_NAME,
        },
        "indra_enabled": bool(settings.get("indra_enabled", True)),
        "local_en_enabled": bool(settings.get("local_en_enabled", True)),
        "local_hi_enabled": bool(settings.get("local_hi_enabled", True)),
        "loaded_engines": local_manager.loaded_names(),
        "worker_rss_mb": round(local_manager.worker_rss_mb(), 1),
        "warm_hours_active": local_manager.is_warm_hours(),
        "warm_window_ist": f"{local_manager.warm_start_hour:02d}:00-{local_manager.warm_end_hour:02d}:00",
        "offhours_idle_unload_sec": local_manager.offhours_idle_unload_sec,
        "available_engines": _available_engines(),
        "rss_mb": round(current_rss_mb(), 1),
        **ram,
        "uptime_s": int(time.monotonic() - START_TIME),
        "cache_count": cache.count(),
        "pause_public_ocr": settings["pause_public_ocr"],
        "force_local_only": settings["force_local_only"],
        "smart_routing": settings.get("smart_routing", True),
        "system_prompt_set": bool(str(settings.get("system_prompt") or "").strip()),
        "sandboxed": os.environ.get("OCR_SANDBOXED") == "1",
        "today_stats": db.today_stats(),
    }


@app.get("/health")
async def health() -> dict[str, Any]:
    """Minimal unauthenticated health check; host/telemetry details are admin-only."""
    return {
        "status": "ok",
        "mode": "on_demand",
        "service": "ocr-router",
        "version": "4.0.0",
        "local_time_ist": now_ist().strftime("%Y-%m-%d %H:%M:%S %Z"),
    }


@app.get("/capabilities")
async def capabilities_route(request: Request) -> dict[str, Any]:
    """Universal client discovery endpoint (requires X-API-Key)."""
    caller_label = _check_auth(request)
    settings = db.get_settings()
    providers = [
        {"slug": str(p["slug"]), "name": str(p.get("name") or p["slug"]), "kind": str(p.get("kind") or "")}
        for p in db.list_providers(enabled_only=True)
    ]
    s_caps = settings
    engines = ["auto"]
    if s_caps.get("indra_enabled", True):
        engines.append("indra")
    if s_caps.get("local_en_enabled", True):
        engines.append("local_en")
    if s_caps.get("local_hi_enabled", True):
        engines.append("local")
    for p in providers:
        slug = p["slug"]
        if slug not in engines:
            engines.append(slug)
        if slug == "gemini" and "gemma" not in engines:
            engines.append("gemma")
    presets = db.list_presets(owner_label=caller_label)
    with _MODEL_CACHE_LOCK:
        cached_models = _models_cache.get("data") or {}
    cached_by_provider = cached_models.get("providers") if isinstance(cached_models, dict) else {}
    models_map: dict[str, list[str]] = {
        "local": ["indra_ocr", "ppocr_v5_en", "ppocr_v5_devanagari"],
    }
    for p in providers:
        slug = p["slug"]
        if isinstance(cached_by_provider, dict) and isinstance(cached_by_provider.get(slug), list):
            models_map[slug] = list(cached_by_provider[slug])
    return {
        "ok": True,
        "service": "ocr-router",
        "version": "4.0.0",
        "max_images": 6,
        "engines": engines,
        "providers": providers,
        "local_models": ["indra_ocr", "ppocr_v5_en", "ppocr_v5_devanagari"],
        "models": models_map,
        "local_languages": ["auto", "hi", "en"],
        "preprocess_modes": ["auto", "none", "soft", "xerox"],
        "merge_modes": ["raw", "paragraph", "code", "singleline"],
        "post_rules": [
            "strip_special",
            "strip_punctuation",
            "digits_only",
            "uppercase",
            "lowercase",
            "titlecase",
            "singleline",
            "abbreviate_address",
            "max_chars",
        ],
        "presets": presets,
        "defaults": {
            "cache_enabled": bool(settings.get("cache_enabled", False)),
            "auto_rotate": True,
            "preprocess": "auto",
            "merge_mode": "raw",
            "primary_model": settings.get("primary_model"),
            "light_model": settings.get("light_model"),
        },
    }


@app.get("/presets")
async def user_list_presets(request: Request) -> dict[str, Any]:
    caller_label = _check_auth(request)
    return {"ok": True, "caller": caller_label, "presets": db.list_presets(owner_label=caller_label)}


@app.put("/presets/{slug}")
async def user_upsert_preset(slug: str, request: Request) -> dict[str, Any]:
    caller_label = _check_auth(request)
    clean_slug = slug.strip().lower()
    if not PRESET_SLUG_RE.fullmatch(clean_slug):
        raise HTTPException(status_code=400, detail="Invalid preset slug (a-z, 0-9, -, _)")
    data = await _admin_json(request)
    name = str(data.get("name") or clean_slug).strip()[:80]
    cfg = data.get("config")
    if not isinstance(cfg, dict):
        raise HTTPException(status_code=400, detail="config must be a JSON object")
    shared = parse_bool(data.get("shared")) if "shared" in data else False
    row = db.upsert_preset(
        clean_slug,
        name,
        cfg,
        owner_label=caller_label,
        is_shared=shared,
        allow_override_other=False,
    )
    if row is None:
        raise HTTPException(status_code=403, detail="Preset slug is owned by another user; choose a different slug")
    return {"ok": True, "preset": row}


@app.delete("/presets/{slug}")
async def user_delete_preset(slug: str, request: Request) -> dict[str, Any]:
    caller_label = _check_auth(request)
    if not db.delete_preset(slug.strip().lower(), owner_label=caller_label):
        raise HTTPException(status_code=404, detail="Preset not found or owned by another user")
    return {"ok": True, "deleted": slug}


@app.get("/robots.txt")
async def robots_txt() -> PlainTextResponse:
    return PlainTextResponse("User-agent: *\nDisallow: /\n")


_OCR_RATE_LOCK = threading.Lock()
_ocr_rate_hits: dict[str, list[float]] = {}
OCR_RATE_LIMIT_PER_MIN = 120


def _check_ocr_rate(supplied: str, ip: str) -> None:
    key = hashlib.sha256(supplied.encode("utf-8")).hexdigest()[:16] + "|" + ip
    now = time.monotonic()
    with _OCR_RATE_LOCK:
        hits = [t for t in _ocr_rate_hits.get(key, []) if now - t < 60.0]
        if len(hits) >= OCR_RATE_LIMIT_PER_MIN:
            _ocr_rate_hits[key] = hits
            raise HTTPException(status_code=429, detail="OCR rate limit exceeded; retry shortly")
        hits.append(now)
        _ocr_rate_hits[key] = hits
        if len(_ocr_rate_hits) > 2000:
            for k in list(_ocr_rate_hits.keys())[:500]:
                if k != key:
                    _ocr_rate_hits.pop(k, None)


_AUTH_GUARD_LOCK = threading.Lock()
_auth_fail_by_ip: dict[str, list[float]] = {}
AUTH_FAIL_LIMIT_PER_MIN = 30


def _auth_guard_check(ip: str, record_failure: bool = False) -> None:
    now = time.monotonic()
    with _AUTH_GUARD_LOCK:
        hits = [t for t in _auth_fail_by_ip.get(ip, []) if now - t < 60.0]
        if len(hits) >= AUTH_FAIL_LIMIT_PER_MIN:
            _auth_fail_by_ip[ip] = hits
            raise HTTPException(
                status_code=429,
                detail="Too many failed authentication attempts; retry shortly",
                headers={"Retry-After": "60"},
            )
        if record_failure:
            hits.append(now)
        _auth_fail_by_ip[ip] = hits
        if len(_auth_fail_by_ip) > 2000:
            for k in list(_auth_fail_by_ip.keys())[:500]:
                if k != ip:
                    _auth_fail_by_ip.pop(k, None)


def _check_auth(request: Request) -> str:
    ip = client_ip(request)
    _auth_guard_check(ip)
    supplied = request.headers.get("X-API-Key")
    if not supplied:
        _auth_guard_check(ip, record_failure=True)
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")
    user_row = db.verify_user_key(supplied)
    if user_row is None:
        _auth_guard_check(ip, record_failure=True)
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")
    _check_ocr_rate(supplied, ip)
    return str(user_row["label"])


async def _parse_request(request: Request) -> dict[str, Any]:
    ctype = (request.headers.get("content-type") or "").lower()
    content_length_raw = request.headers.get("content-length")
    if content_length_raw:
        try:
            content_length = int(content_length_raw)
        except ValueError:
            content_length = 0
        if "multipart/form-data" in ctype and content_length > MAX_UPLOAD_BYTES + 64 * 1024:
            raise HTTPException(status_code=413, detail="Upload exceeds 10 MB limit")
        if (
            "application/json" in ctype
            and content_length > int(MAX_UPLOAD_BYTES * 4 / 3) + 1_000_000
        ):
            raise HTTPException(status_code=413, detail="Upload exceeds 10 MB limit")

    if "multipart/form-data" in ctype:
        try:
            form = await request.form()
        except Exception:
            raise HTTPException(status_code=400, detail="Malformed multipart form data")
        file = form.get("file")
        extra_files_raw = form.getlist("files") if hasattr(form, "getlist") else []
        all_files: list[Any] = []
        if file is not None and not isinstance(file, str):
            all_files.append(file)
        for ef in extra_files_raw:
            if not isinstance(ef, str):
                all_files.append(ef)
        if not all_files:
            raise HTTPException(status_code=400, detail="Missing 'file' or 'files' field")
        if len(all_files) > 6:
            raise HTTPException(status_code=400, detail="Maximum 6 images per request")
        decoded_items: list[tuple[bytes, str | None]] = []
        total_bytes = 0
        for fobj in all_files:
            try:
                fdata = await fobj.read()
            except Exception:
                raise HTTPException(status_code=400, detail="Unable to read uploaded file")
            if len(fdata) > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="Upload exceeds 10 MB limit")
            total_bytes += len(fdata)
            if total_bytes > MAX_UPLOAD_BYTES * 2:
                raise HTTPException(status_code=413, detail="Total upload exceeds 20 MB limit")
            decoded_items.append((fdata, getattr(fobj, "content_type", None)))
        image_data, mime = decoded_items[0]
        extra_images_raw = decoded_items[1:]
        engine = str(form.get("engine") or "auto").strip().lower() or "auto"
        privacy = str(form.get("privacy") or "default").strip().lower() or "default"
        xerox = parse_bool(form.get("xerox_clean"))
        prompt_raw = form.get("prompt")
        prompt = str(prompt_raw) if prompt_raw is not None else None
        rules = parse_post_rules(form.get("post_rules"))
        model_val = form.get("model")
        model = str(model_val).strip() if model_val is not None and str(model_val).strip() else None
        language = str(form.get("language") or "auto").strip().lower() or "auto"
        preprocess = str(form.get("preprocess") or "").strip().lower() or (
            "xerox" if xerox else "auto"
        )
        include_boxes = parse_bool(form.get("include_boxes"))
        detect_entities = parse_bool(form.get("detect_entities"))
        strict_verbatim = parse_bool(form.get("strict_verbatim"))
        preset = str(form.get("preset") or "").strip() or None
        af_raw = form.get("allow_fallback")
        allow_fallback = parse_bool(af_raw) if af_raw is not None and str(af_raw).strip() != "" else None
        ar_raw = form.get("auto_rotate")
        auto_rotate = parse_bool(ar_raw) if ar_raw is not None and str(ar_raw).strip() != "" else True
        detect_codes = parse_bool(form.get("detect_codes"))
        ignore_regions = triage.parse_ignore_regions(form.get("ignore_regions"))
        merge_mode = str(form.get("merge_mode") or "raw").strip().lower() or "raw"
        uc_raw = form.get("use_cache")
        use_cache = parse_bool(uc_raw) if uc_raw is not None and str(uc_raw).strip() != "" else None
        return {
            "image_data": image_data,
            "extra_images": extra_images_raw,
            "engine": engine,
            "privacy": privacy,
            "xerox": xerox,
            "preprocess": preprocess,
            "prompt": prompt,
            "post_rules": rules,
            "mime": mime,
            "model": model,
            "language": language,
            "include_boxes": include_boxes,
            "detect_entities": detect_entities,
            "strict_verbatim": strict_verbatim,
            "preset": preset,
            "allow_fallback": allow_fallback,
            "auto_rotate": auto_rotate,
            "detect_codes": detect_codes,
            "ignore_regions": ignore_regions,
            "merge_mode": merge_mode,
            "use_cache": use_cache,
        }

    if "application/json" in ctype:
        try:
            payload = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid JSON body")
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="JSON body must be an object")
        raw_list: list[tuple[str, str | None]] = []
        b64_single = payload.get("image_base64")
        mime_val = payload.get("mime_type")
        default_mime = str(mime_val) if mime_val else None
        if isinstance(b64_single, str) and b64_single.strip():
            raw_list.append((b64_single.strip(), default_mime))
        multi_raw = payload.get("images_base64")
        if isinstance(multi_raw, list):
            for entry in multi_raw:
                if isinstance(entry, str) and entry.strip():
                    raw_list.append((entry.strip(), default_mime))
                elif isinstance(entry, dict) and isinstance(entry.get("data") or entry.get("image_base64"), str):
                    d_str = str(entry.get("data") or entry.get("image_base64")).strip()
                    m_str = str(entry.get("mime_type") or default_mime or "") or None
                    if d_str:
                        raw_list.append((d_str, m_str))
        if not raw_list:
            raise HTTPException(status_code=400, detail="Missing 'image_base64' or 'images_base64' field")
        if len(raw_list) > 6:
            raise HTTPException(status_code=400, detail="Maximum 6 images per request")
        decoded_json_items: list[tuple[bytes, str | None]] = []
        total_json_bytes = 0
        for b64_item, item_mime in raw_list:
            if b64_item.startswith("data:") and "," in b64_item:
                head, b64_item = b64_item.split(",", 1)
                if not item_mime and head.startswith("data:") and ";" in head:
                    item_mime = head[5:].split(";", 1)[0] or None
            try:
                dec = base64.b64decode(b64_item, validate=True)
            except Exception:
                raise HTTPException(status_code=400, detail="Invalid base64 image data")
            if len(dec) > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="Upload exceeds 10 MB limit")
            total_json_bytes += len(dec)
            if total_json_bytes > MAX_UPLOAD_BYTES * 2:
                raise HTTPException(status_code=413, detail="Total upload exceeds 20 MB limit")
            decoded_json_items.append((dec, item_mime))
        image_data, mime = decoded_json_items[0]
        extra_images_raw = decoded_json_items[1:]
        engine = str(payload.get("engine") or "auto").strip().lower() or "auto"
        privacy = str(payload.get("privacy") or "default").strip().lower() or "default"
        xerox = parse_bool(payload.get("xerox_clean"))
        prompt_val = payload.get("prompt")
        prompt = str(prompt_val) if prompt_val is not None else None
        rules = parse_post_rules(payload.get("post_rules"))
        model_val = payload.get("model")
        model = str(model_val).strip() if model_val is not None and str(model_val).strip() else None
        language = str(payload.get("language") or "auto").strip().lower() or "auto"
        preprocess = str(payload.get("preprocess") or "").strip().lower() or (
            "xerox" if xerox else "auto"
        )
        include_boxes = parse_bool(payload.get("include_boxes"))
        detect_entities = parse_bool(payload.get("detect_entities"))
        strict_verbatim = parse_bool(payload.get("strict_verbatim"))
        preset = str(payload.get("preset") or "").strip() or None
        af_raw = payload.get("allow_fallback")
        allow_fallback = parse_bool(af_raw) if af_raw is not None else None
        ar_raw = payload.get("auto_rotate")
        auto_rotate = parse_bool(ar_raw) if ar_raw is not None else True
        detect_codes = parse_bool(payload.get("detect_codes"))
        ignore_regions = triage.parse_ignore_regions(payload.get("ignore_regions"))
        merge_mode = str(payload.get("merge_mode") or "raw").strip().lower() or "raw"
        uc_raw = payload.get("use_cache")
        use_cache = parse_bool(uc_raw) if uc_raw is not None else None
        return {
            "image_data": image_data,
            "extra_images": extra_images_raw,
            "engine": engine,
            "privacy": privacy,
            "xerox": xerox,
            "preprocess": preprocess,
            "prompt": prompt,
            "post_rules": rules,
            "mime": mime,
            "model": model,
            "language": language,
            "include_boxes": include_boxes,
            "detect_entities": detect_entities,
            "strict_verbatim": strict_verbatim,
            "preset": preset,
            "allow_fallback": allow_fallback,
            "auto_rotate": auto_rotate,
            "detect_codes": detect_codes,
            "ignore_regions": ignore_regions,
            "merge_mode": merge_mode,
            "use_cache": use_cache,
        }

    raise HTTPException(
        status_code=400,
        detail="Unsupported Content-Type; use multipart/form-data or application/json",
    )


def _cache_key(
    image_data: bytes,
    engine: str,
    privacy: str,
    xerox: bool,
    prompt: str | None,
    rules: dict[str, Any],
    settings: dict[str, Any],
    local_only: bool,
    model: str | None = None,
    language: str = "auto",
    preprocess: str = "auto",
    include_boxes: bool = False,
    detect_entities: bool = False,
    strict_verbatim: bool = False,
    merge_mode: str = "raw",
    auto_rotate: bool = True,
    detect_codes: bool = False,
    ignore_regions: list[list[float]] | None = None,
    extra_images: list[tuple[bytes, str | None]] | None = None,
) -> str:
    meta = {
        "engine": engine,
        "model": model or "",
        "language": language or "auto",
        "privacy": privacy,
        "xerox_clean": bool(xerox),
        "preprocess": preprocess,
        "include_boxes": bool(include_boxes),
        "detect_entities": bool(detect_entities),
        "strict_verbatim": bool(strict_verbatim),
        "merge_mode": merge_mode or "raw",
        "auto_rotate": bool(auto_rotate),
        "detect_codes": bool(detect_codes),
        "ignore_regions": ignore_regions or [],
        "extra_count": len(extra_images or []),
        "prompt": prompt or "",
        "post_rules": rules,
        "force_local_only": bool(local_only),
        "small_crop_max_pixels": settings["small_crop_max_pixels"],
        "secondary_model": settings.get("secondary_model") or settings.get("nvidia_model"),
        "smart_routing": bool(settings.get("smart_routing", True)),
        "primary_model": settings.get("primary_model"),
        "fallback_models": settings.get("fallback_models", []),
        "light_model": settings.get("light_model"),
        "system_prompt": settings.get("system_prompt", ""),
    }
    h = hashlib.sha256()
    h.update(image_data)
    for ex_bytes, _ in extra_images or []:
        h.update(b"\x01")
        h.update(ex_bytes)
    h.update(b"\x00")
    h.update(
        json.dumps(meta, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    )
    return h.hexdigest()


def _response_dict(cached_value: dict[str, Any], cached: bool, latency_ms: int) -> dict[str, Any]:
    text = cached_value["text"]
    out: dict[str, Any] = {
        "ok": True,
        "engine_used": cached_value["engine_used"],
        "model_used": cached_value["model_used"],
        "key_label": cached_value.get("key_label") or "local",
        "cached": bool(cached),
        "char_count": len(text),
        "text": text,
        "latency_ms": int(latency_ms),
        "routing": cached_value.get("routing") or {},
    }
    if "boxes" in cached_value:
        out["boxes"] = cached_value["boxes"]
    if "entities" in cached_value:
        out["entities"] = cached_value["entities"]
    if "codes" in cached_value:
        out["codes"] = cached_value["codes"]
    return out


@app.post("/ocr")
async def ocr_route(request: Request):
    t0 = time.perf_counter()
    caller_label = _check_auth(request)
    settings = db.get_settings()
    if settings["pause_public_ocr"]:
        raise HTTPException(status_code=503, detail="Public OCR is temporarily paused")

    parsed = await _parse_request(request)
    image_data: bytes = parsed["image_data"]
    extra_images_raw: list[tuple[bytes, str | None]] = parsed.get("extra_images") or []
    engine: str = parsed["engine"]
    privacy: str = parsed["privacy"]
    xerox: bool = parsed["xerox"]
    prompt: str | None = parsed["prompt"]
    rules: dict[str, Any] = parsed["post_rules"]
    mime_hint: str | None = parsed["mime"]
    requested_model: str | None = parsed.get("model")
    language: str = str(parsed.get("language") or "auto")
    preprocess: str = str(parsed.get("preprocess") or ("xerox" if xerox else "auto"))
    include_boxes: bool = bool(parsed.get("include_boxes"))
    detect_entities_flag: bool = bool(parsed.get("detect_entities"))
    strict_verbatim: bool = bool(parsed.get("strict_verbatim"))
    preset_slug: str | None = parsed.get("preset")
    allow_fallback: bool | None = parsed.get("allow_fallback")
    auto_rotate: bool = bool(parsed.get("auto_rotate", True))
    detect_codes_flag: bool = bool(parsed.get("detect_codes"))
    ignore_regions: list[list[float]] = parsed.get("ignore_regions") or []
    merge_mode: str = str(parsed.get("merge_mode") or "raw")
    use_cache_req: bool | None = parsed.get("use_cache")
    use_cache: bool = bool(settings.get("cache_enabled", False)) if use_cache_req is None else bool(use_cache_req)

    # Optional server-side named preset (explicit request fields always win)
    if preset_slug:
        preset_row = db.get_preset(preset_slug, owner_label=caller_label)
        if preset_row is None:
            raise HTTPException(status_code=404, detail=f"Unknown preset: {preset_slug}")
        pcfg = preset_row.get("config") or {}
        if prompt is None and pcfg.get("prompt"):
            prompt = str(pcfg["prompt"])
        if not rules and isinstance(pcfg.get("post_rules"), dict):
            rules = parse_post_rules(pcfg["post_rules"])
        if not strict_verbatim and pcfg.get("strict_verbatim"):
            strict_verbatim = bool(pcfg["strict_verbatim"])
        if not include_boxes and pcfg.get("include_boxes"):
            include_boxes = bool(pcfg["include_boxes"])
        if not detect_entities_flag and pcfg.get("detect_entities"):
            detect_entities_flag = bool(pcfg["detect_entities"])
        if not detect_codes_flag and pcfg.get("detect_codes"):
            detect_codes_flag = bool(pcfg["detect_codes"])
        if not ignore_regions and pcfg.get("ignore_regions"):
            ignore_regions = triage.parse_ignore_regions(pcfg["ignore_regions"])
        if merge_mode == "raw" and pcfg.get("merge_mode"):
            merge_mode = str(pcfg["merge_mode"]).strip().lower()
        if preprocess == "auto" and pcfg.get("preprocess"):
            preprocess = str(pcfg["preprocess"]).lower()
        if engine == "auto" and pcfg.get("engine"):
            engine = str(pcfg["engine"]).strip().lower()
        if requested_model is None and pcfg.get("model"):
            requested_model = str(pcfg["model"]).strip()
        if language == "auto" and pcfg.get("language"):
            language = str(pcfg["language"]).strip().lower()

    if not image_data:
        raise HTTPException(status_code=400, detail="Empty image payload")
    if len(image_data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Upload exceeds 10 MB limit")
    if privacy not in ("default", "local_only"):
        raise HTTPException(status_code=400, detail=f"Unknown privacy mode: {privacy}")
    if preprocess not in ("auto", "none", "soft", "xerox"):
        raise HTTPException(status_code=400, detail=f"Unknown preprocess mode: {preprocess}")
    if merge_mode not in ("raw", "paragraph", "code", "singleline"):
        raise HTTPException(status_code=400, detail=f"Unknown merge_mode: {merge_mode}")
    if language not in ("auto", "hi", "en", "devanagari"):
        raise HTTPException(status_code=400, detail=f"Unknown language: {language}")
    if language == "devanagari":
        language = "hi"
    if requested_model is not None and not MODEL_ID_RE.fullmatch(requested_model):
        raise HTTPException(status_code=400, detail="Invalid model id")
    if (
        requested_model is not None
        and model_provider(requested_model, settings) is None
        and requested_model
        not in (
            "indra",
            "indra_ocr",
            "local",
            "local_hi",
            "local_en",
            "rapidocr_hi",
            "rapidocr_en",
            "ppocr_v5_devanagari",
            "ppocr_v5_en",
        )
    ):
        raise HTTPException(status_code=400, detail=f"Unknown model: {requested_model}")

    enabled_provider_slugs = [str(p["slug"]) for p in db.list_providers(enabled_only=True)]
    covered_engines = [
        "indra",
        "indra_ocr",
        "local",
        "local_hi",
        "local_en",
        "rapidocr_hi",
        "rapidocr_en",
        "auto",
    ]
    for slug in enabled_provider_slugs:
        covered_engines.append(slug)
        if slug == "gemini":
            covered_engines.extend(["gemini", "gemma"])
    if engine not in covered_engines:
        raise HTTPException(status_code=400, detail=f"Unknown engine: {engine}")
    local_aliases = {
        "indra_ocr": "indra",
        "rapidocr_hi": "local",
        "local_hi": "local",
        "rapidocr_en": "local_en",
    }
    if engine in local_aliases:
        engine = local_aliases[engine]
    if requested_model in ("indra", "indra_ocr"):
        requested_model, engine = None, "indra"
    elif requested_model in ("local", "local_hi", "rapidocr_hi", "ppocr_v5_devanagari"):
        requested_model, engine = None, "local"
    elif requested_model in ("local_en", "rapidocr_en", "ppocr_v5_en"):
        requested_model, engine = None, "local_en"

    resolved_provider = model_provider(requested_model, settings) if requested_model else None
    local_only = (
        bool(settings["force_local_only"])
        or engine in ("indra", "local", "local_en")
        or privacy == "local_only"
        or (requested_model is not None and resolved_provider is None)
    )
    ckey = _cache_key(
        image_data,
        engine,
        privacy,
        xerox,
        prompt,
        rules,
        settings,
        local_only,
        model=requested_model,
        language=language,
        preprocess=preprocess,
        include_boxes=include_boxes,
        detect_entities=detect_entities_flag,
        strict_verbatim=strict_verbatim,
        merge_mode=merge_mode,
        auto_rotate=auto_rotate,
        detect_codes=detect_codes_flag,
        ignore_regions=ignore_regions,
        extra_images=extra_images_raw,
    )

    # 0. Optional RAM cache check (disabled by default for fresh execution every time)
    cached_result = cache.get(ckey) if use_cache else None
    if cached_result is not None:
        latency_ms = int(round((time.perf_counter() - t0) * 1000))
        cached_result["text"]
        db.record_stat(
            cached_result["provider"], cached_result["model_used"], latency_ms, cached=True
        )
        log.info(
            "OCR cache hit engine=%s model=%s latency_ms=%d cache_count=%d",
            cached_result["engine_used"],
            cached_result["model_used"],
            latency_ms,
            cache.count(),
        )
        return JSONResponse(content=_response_dict(cached_result, True, latency_ms))

    # Decode / validate / downscale via Pillow in memory only.
    try:
        img = await asyncio.to_thread(decode_and_prepare, image_data, False)
    except BadImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # Auto-orientation (sideways text) + ignore-region masking + optional QR/barcode scan
    rotated_deg = 0
    if auto_rotate:
        img, rotated_deg = await asyncio.to_thread(triage.auto_orient_image, img)
    ignore_applied = 0
    if ignore_regions:
        img, ignore_applied = await asyncio.to_thread(triage.apply_ignore_regions, img, ignore_regions)
    out_codes: list[dict[str, Any]] | None = None
    if detect_codes_flag:
        out_codes = await asyncio.to_thread(triage.detect_codes, img)

    # Pre-flight CV triage & unified preprocessing (applied to BOTH local and cloud models!)
    triage_info = await asyncio.to_thread(triage.analyze_image_quality, img)
    if preprocess == "xerox" or xerox:
        applied_preprocess = "xerox"
        img = await asyncio.to_thread(triage.xerox_clean_pipeline, img, triage_info["skew_deg"])
    elif preprocess == "soft":
        applied_preprocess = "soft"
        img = await asyncio.to_thread(triage.soft_clean_pipeline, img, triage_info["skew_deg"])
    elif preprocess == "auto" and triage_info["recommended_preprocess"] == "xerox":
        applied_preprocess = "auto_xerox"
        img = await asyncio.to_thread(triage.xerox_clean_pipeline, img, triage_info["skew_deg"])
    elif preprocess == "auto" and triage_info["recommended_preprocess"] == "soft":
        applied_preprocess = "auto_soft"
        img = await asyncio.to_thread(triage.soft_clean_pipeline, img, triage_info["skew_deg"])
    else:
        applied_preprocess = "none"

    mime = _detect_mime(image_data, mime_hint)
    cloud_image_data = image_data
    cloud_mime = mime
    if applied_preprocess != "none" or rotated_deg != 0 or ignore_applied > 0 or len(image_data) > 1_500_000:
        cloud_image_data, cloud_mime = await asyncio.to_thread(
            triage.encode_image_bytes, img, mime_hint
        )

    cloud_extra_images: list[tuple[bytes, str]] = []
    extra_pil_images: list[Image.Image] = []
    for ex_data, ex_mime_hint in extra_images_raw:
        try:
            ex_img = await asyncio.to_thread(decode_and_prepare, ex_data, False)
        except BadImageError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid extra image: {exc}")
        if auto_rotate:
            ex_img, _ = await asyncio.to_thread(triage.auto_orient_image, ex_img)
        extra_pil_images.append(ex_img)
        ex_mime = _detect_mime(ex_data, ex_mime_hint)
        if len(ex_data) > 1_500_000:
            ex_bytes_enc, ex_mime_enc = await asyncio.to_thread(
                triage.encode_image_bytes, ex_img, ex_mime_hint
            )
            cloud_extra_images.append((ex_bytes_enc, ex_mime_enc))
        else:
            cloud_extra_images.append((ex_data, ex_mime))

    custom_prompt = prompt.strip() if isinstance(prompt, str) and prompt.strip() else None
    prompt_text = build_effective_prompt(settings, custom_prompt, strict_verbatim=strict_verbatim)
    # Only inject Gemini box_2d JSON instruction when single-image, Gemini-eligible, and no custom prompt
    can_use_gemini_boxes = (
        include_boxes
        and not local_only
        and not cloud_extra_images
        and custom_prompt is None
        and (
            engine in ("auto", "gemini", "gemma")
            or (requested_model is not None and resolved_provider == "gemini")
        )
    )
    if can_use_gemini_boxes:
        prompt_text = spatial.build_gemini_boxes_prompt(prompt_text)

    result: dict[str, Any] | None = None
    routing_info: dict[str, Any] = {
        "mode": "unknown",
        "reason": "",
        "preprocess_applied": applied_preprocess,
        "image_count": 1 + len(cloud_extra_images),
        "triage": triage_info,
    }
    if local_only:
        if engine == "local_en" or (engine not in ("indra", "local") and language == "en"):
            local_target = "local_en"
        elif engine == "local" or (engine not in ("indra", "local_en") and language == "hi"):
            local_target = "local"
        else:
            local_target = "indra"
        routing_info.update({
            "mode": "local_only",
            "local_target": local_target,
            "reason": f"engine={engine} privacy={privacy} force_local_only={bool(settings['force_local_only'])} language={language}",
        })
        result = await _run_local_with_fallback(img, local_target, settings)
        if extra_pil_images:
            parts_txt = [result.get("text", "")]
            all_lines = list(result.get("lines") or [])
            for ex_img in extra_pil_images:
                ex_res = await _run_local_with_fallback(ex_img, local_target, settings)
                if ex_res.get("text"):
                    parts_txt.append(ex_res["text"])
                all_lines.extend(ex_res.get("lines") or [])
            result["text"] = "\n---\n".join(p for p in parts_txt if p)
            result["lines"] = all_lines
    elif requested_model is not None:
        # Explicit model request: use exactly that model with all customizations.
        provider = resolved_provider
        routing_info = {
            "mode": "explicit_model",
            "reason": f"requested_model={requested_model}",
            "image_count": 1 + len(cloud_extra_images),
        }
        try:
            if provider == "gemini":
                result = await call_gemini_models(
                    cloud_image_data,
                    cloud_mime,
                    prompt_text,
                    [requested_model],
                    extra_images=cloud_extra_images,
                )
            elif provider:
                result = await call_provider_models(
                    provider,
                    cloud_image_data,
                    cloud_mime,
                    prompt_text,
                    model=requested_model,
                    extra_images=cloud_extra_images,
                )
            else:
                raise HTTPException(status_code=400, detail=f"Unknown model: {requested_model}")
        except CloudError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail)
    elif engine == "auto":
        # 2. API-First smart routing with configurable provider-aware model chains.
        route = analyze_image_route(img, custom_prompt, settings, language)
        models = configured_model_chain(settings, route["mode"])
        secondary_model = settings.get("secondary_model") or settings.get("nvidia_model")
        routing_info = {
            "mode": route["mode"],
            "reason": route["reason"],
            "model_order": models,
            "secondary_model": secondary_model,
            "image_count": 1 + len(cloud_extra_images),
            "local_lang": choose_local_lang("auto", language, custom_prompt),
        }
        last_detail = ""
        for model in models:
            try:
                result = await call_routed_model(
                    model,
                    cloud_image_data,
                    cloud_mime,
                    prompt_text,
                    settings,
                    extra_images=cloud_extra_images,
                )
                break
            except CloudError as exc:
                last_detail = exc.detail
                log.info("Model %s unavailable (%s); trying next", model, exc.detail)
        if result is None and secondary_model and secondary_model not in models:
            try:
                result = await call_routed_model(
                    secondary_model,
                    cloud_image_data,
                    cloud_mime,
                    prompt_text,
                    settings,
                    extra_images=cloud_extra_images,
                )
            except CloudError as exc:
                last_detail = exc.detail
                log.info("Secondary model unavailable (%s); falling back to local", exc.detail)
                result = None
        # Offline last-resort fallback (Indra default -> lazy Paddle fallback)
        if result is None:
            local_target = "local_en" if language == "en" else "local" if language == "hi" else "indra"
            routing_info["local_target"] = local_target
            if last_detail:
                routing_info["fallback_reason"] = last_detail
            try:
                result = await _run_local_with_fallback(img, local_target, settings)
            except HTTPException as exc:
                msg = f"All cloud models failed ({last_detail or 'no enabled keys'}); {exc.detail}"
                raise HTTPException(status_code=503, detail=msg)
    elif engine in ("gemini", "gemma"):
        if engine == "gemini":
            models = [
                m
                for m in configured_model_chain(settings, "standard")
                if model_provider(m, settings) == "gemini"
            ] or [DEFAULT_PRIMARY_MODEL, *DEFAULT_FALLBACK_MODELS]
        else:
            light = settings.get("light_model") or DEFAULT_LIGHT_MODEL
            models = [light if light.startswith("gemma-") else "gemma-4-31b-it"]
        routing_info = {
            "mode": "explicit_provider",
            "reason": f"engine={engine}",
            "model_order": models,
            "image_count": 1 + len(cloud_extra_images),
        }
        try:
            result = await call_gemini_models(
                cloud_image_data,
                cloud_mime,
                prompt_text,
                models,
                extra_images=cloud_extra_images,
            )
        except CloudError as exc:
            if allow_fallback:
                local_lang = choose_local_lang("auto", language, custom_prompt)
                routing_info["fallback_reason"] = exc.detail
                result = await local_manager.run_local(img, local_lang)
            else:
                raise HTTPException(status_code=exc.status_code, detail=exc.detail)
    elif engine in enabled_provider_slugs:
        model = settings.get("secondary_model") or settings.get("nvidia_model")
        routing_info = {
            "mode": "explicit_provider",
            "reason": f"engine={engine}",
            "secondary_model": model,
            "image_count": 1 + len(cloud_extra_images),
        }
        if engine == "nvidia":
            routing_info["nvidia_model"] = model
        try:
            result = await call_provider_models(
                engine,
                cloud_image_data,
                cloud_mime,
                prompt_text,
                model=model,
                extra_images=cloud_extra_images,
            )
        except CloudError as exc:
            if allow_fallback:
                local_lang = choose_local_lang("auto", language, custom_prompt)
                routing_info["fallback_reason"] = exc.detail
                result = await local_manager.run_local(img, local_lang)
            else:
                raise HTTPException(status_code=exc.status_code, detail=exc.detail)
    else:  # defensive; should be unreachable
        raise HTTPException(status_code=400, detail=f"Unknown engine: {engine}")

    # 3. Spatial boxes (Live Text) + deterministic post_rules + entity detectors
    raw_lines = result.pop("lines", None) or []
    raw_text = result.get("text", "")
    out_boxes: list[dict[str, Any]] = []
    if include_boxes:
        if result.get("provider") == "gemini" and custom_prompt is None and not local_only:
            parsed_txt, parsed_boxes = spatial.parse_gemini_boxes_response(raw_text)
            if parsed_boxes:
                raw_text = parsed_txt
                out_boxes = parsed_boxes
        if not out_boxes and raw_lines:
            out_boxes = spatial.normalize_lines_to_boxes(raw_lines, img.width, img.height)
    if merge_mode != "raw":
        raw_text = spatial.merge_text_from_boxes(out_boxes, raw_text, merge_mode)
    result["text"] = await apply_post_rules(raw_text, rules, result)
    out_entities = (
        spatial.detect_entities(result["text"], out_boxes) if detect_entities_flag else None
    )
    routing_info.setdefault("preprocess_applied", applied_preprocess)
    routing_info.setdefault("rotated_deg", rotated_deg)
    routing_info.setdefault("ignore_regions_applied", ignore_applied)
    routing_info.setdefault("merge_mode", merge_mode)
    routing_info.setdefault("triage", triage_info)

    latency_ms = int(round((time.perf_counter() - t0) * 1000))
    stored: dict[str, Any] = {
        "engine_used": result["engine_used"],
        "model_used": result["model_used"],
        "key_label": result.get("key_label") or "local",
        "provider": result.get("provider")
        or ("local" if result["engine_used"] == "local" else "gemini"),
        "text": result["text"],
        "routing": routing_info,
    }
    if include_boxes:
        stored["boxes"] = out_boxes
    if out_entities is not None:
        stored["entities"] = out_entities
    if out_codes is not None:
        stored["codes"] = out_codes
    if use_cache:
        cache.set(ckey, stored)
    db.record_stat(stored["provider"], stored["model_used"], latency_ms, cached=False)
    log.info(
        "OCR ok engine_used=%s model=%s key_label=%s latency_ms=%d chars=%d rss_mb=%.1f cache_count=%d",
        stored["engine_used"],
        stored["model_used"],
        stored["key_label"],
        latency_ms,
        len(stored["text"]),
        current_rss_mb(),
        cache.count(),
    )
    return JSONResponse(content=_response_dict(stored, False, latency_ms))


# ---------------------------------------------------------------------------
# Hardened Admin Dashboard routes
# ---------------------------------------------------------------------------
def _masked_key_view(row: dict[str, Any]) -> dict[str, Any]:
    now = time.time()
    cooldown_until = float(row.get("cooldown_until") or 0)
    return {
        "id": row["id"],
        "provider": row["provider"],
        "label": row["label"],
        "masked_key": mask_key(row.get("api_key", "")),
        "enabled": bool(row.get("enabled")),
        "status": row["status"],
        "cooldown_until": cooldown_until,
        "cooldown_remaining_s": max(0, int(round(cooldown_until - now)))
        if row["status"] == "cooldown"
        else 0,
        "success_count": int(row.get("success_count") or 0),
        "error_count": int(row.get("error_count") or 0),
        "last_error": row.get("last_error"),
        "last_used_at": row.get("last_used_at"),
        "created_at": row.get("created_at"),
    }


async def _admin_json(request: Request) -> dict[str, Any]:
    try:
        data = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")
    if not isinstance(data, dict):
        raise HTTPException(status_code=400, detail="JSON body must be an object")
    return data


@app.get("/admin")
async def admin_page() -> HTMLResponse:
    html_path = STATIC_ADMIN_DIR / "index.html"
    try:
        html = html_path.read_text(encoding="utf-8")
    except Exception:
        html = (
            "<!doctype html><html><head><title>OCR Router Admin</title></head><body>"
            "<h1>OCR Router Admin</h1><form id='login'><input type='password' id='password' "
            "placeholder='Admin password'><button type='submit'>Login</button></form>"
            "<p>Dashboard asset missing.</p></body></html>"
        )
    return HTMLResponse(
        content=html,
        headers={
            "Cache-Control": "no-store",
            "Content-Security-Policy": (
                "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                "script-src 'self'; img-src 'self' data:; "
                "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
            ),
        },
    )


@app.get("/admin/app.js")
async def admin_app_js() -> Response:
    js_path = STATIC_ADMIN_DIR / "app.js"
    try:
        js = js_path.read_text(encoding="utf-8")
    except Exception:
        js = ""
    return Response(
        content=js,
        media_type="application/javascript; charset=utf-8",
        headers={"Cache-Control": "no-store"},
    )


@app.post("/admin/api/login")
async def admin_login(request: Request):
    ip = client_ip(request)
    now = time.time()
    locked = _login_locked(ip, now)
    if locked > 0:
        raise HTTPException(
            status_code=429,
            detail=f"Too many failed login attempts; locked for {int(locked) + 1} more seconds",
            headers={"Retry-After": str(max(1, int(locked)))},
        )
    ctype = (request.headers.get("content-type") or "").lower()
    password: str | None = None
    if "application/json" in ctype:
        try:
            data = await request.json()
            if isinstance(data, dict) and isinstance(data.get("password"), str):
                password = data["password"]
        except Exception:
            password = None
    else:
        try:
            form = await request.form()
            val = form.get("password")
            password = str(val) if val is not None else None
        except Exception:
            password = None

    supplied_bytes = (password or "").encode("utf-8")
    if CFG.admin_password_hmac:
        supplied_hmac = hmac.new(
            CFG.session_secret.encode("utf-8"), supplied_bytes, hashlib.sha256
        ).hexdigest()
        password_ok = password is not None and hmac.compare_digest(
            supplied_hmac.encode("ascii"), CFG.admin_password_hmac.encode("ascii")
        )
    else:
        expected_bytes = CFG.admin_password.encode("utf-8")
        password_ok = password is not None and hmac.compare_digest(supplied_bytes, expected_bytes)
    if not password_ok:
        _login_note_failure(ip, now)
        raise HTTPException(status_code=401, detail="Invalid credentials")

    _login_note_success(ip)
    token = make_session_token()
    resp = JSONResponse(content={"ok": True, "expires_in": ADMIN_SESSION_TTL_SEC})
    resp.set_cookie(
        key=COOKIE_NAME,
        value=token,
        max_age=ADMIN_SESSION_TTL_SEC,
        httponly=True,
        samesite="strict",
        secure=_is_https_request(request),
        path="/",
    )
    return resp


@app.post("/admin/api/logout")
async def admin_logout(request: Request):
    sid = _extract_session_sid(request.cookies.get(COOKIE_NAME))
    if sid:
        db.revoke_admin_session(sid)
    resp = JSONResponse(content={"ok": True})
    resp.delete_cookie(COOKIE_NAME, path="/")
    return resp


@app.get("/admin/api/overview")
async def admin_overview(request: Request) -> dict[str, Any]:
    require_admin(request)
    h = build_health()
    return {
        "health": h,
        "settings": db.get_settings(),
        "stats_today": db.today_stats(),
        "cache_count": cache.count(),
        "keys_summary": db.key_summary(),
        "user_keys_count": len(db.list_user_keys()),
    }


@app.get("/admin/api/models")
async def admin_models(request: Request) -> dict[str, Any]:
    require_admin(request)
    refresh = (request.query_params.get("refresh") or "").lower() in ("1", "true", "yes")
    data = await discover_models(force=refresh)
    return {
        "ok": True,
        **data,
        "local_models": [
            {
                "id": "local",
                "label": "Local PP-OCRv5 Devanagari (Hindi + English)",
                "model": LOCAL_MODEL_NAME,
            },
            {"id": "local_en", "label": "Local PP-OCRv5 English", "model": LOCAL_MODEL_EN},
        ],
    }


PROVIDER_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,49}$")
BASE_URL_RE = re.compile(r"^https?://[A-Za-z0-9.\-]+(?::\d{1,5})?(?:/[^\s]*)?$")


def _provider_view(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    out["enabled"] = bool(row.get("enabled"))
    out["key_count"] = db.provider_key_count(str(row.get("slug")))
    return out


@app.get("/admin/api/providers")
async def admin_list_providers(request: Request) -> dict[str, Any]:
    require_admin(request)
    return {
        "ok": True,
        "providers": [_provider_view(p) for p in db.list_providers()],
        "presets": PROVIDER_PRESETS,
    }


@app.post("/admin/api/providers", status_code=201)
async def admin_add_provider(request: Request) -> dict[str, Any]:
    require_admin(request)
    data = await _admin_json(request)
    slug = str(data.get("slug") or "").strip().lower()
    kind = str(data.get("kind") or "").strip().lower()
    base_url = str(data.get("base_url") or "").strip().rstrip("/")
    enabled = data.get("enabled", True)
    if not PROVIDER_SLUG_RE.fullmatch(slug):
        raise HTTPException(status_code=400, detail="slug must be 1-50 chars: a-z, 0-9, '-', '_'")
    if kind not in ("gemini", "openai"):
        raise HTTPException(status_code=400, detail="kind must be 'gemini' or 'openai'")
    ok_url, url_err = security_utils.validate_provider_base_url(base_url)
    if not ok_url:
        raise HTTPException(status_code=400, detail=url_err)
    if not isinstance(enabled, bool):
        raise HTTPException(status_code=400, detail="enabled must be a boolean")
    if db.get_provider(slug):
        raise HTTPException(status_code=409, detail="Provider already exists")
    row = db.add_provider(slug, kind, base_url, enabled=enabled)
    log.info("Admin added provider slug=%s kind=%s", slug, kind)
    return {"ok": True, "provider": _provider_view(row)}


@app.patch("/admin/api/providers/{slug}")
async def admin_update_provider(slug: str, request: Request) -> dict[str, Any]:
    require_admin(request)
    data = await _admin_json(request)
    updates: dict[str, Any] = {}
    if "base_url" in data:
        base_url = str(data["base_url"] or "").strip().rstrip("/")
        ok_url, url_err = security_utils.validate_provider_base_url(base_url)
        if not ok_url:
            raise HTTPException(status_code=400, detail=url_err)
        updates["base_url"] = base_url
    if "enabled" in data:
        if not isinstance(data["enabled"], bool):
            raise HTTPException(status_code=400, detail="enabled must be a boolean")
        updates["enabled"] = data["enabled"]
    if not updates:
        raise HTTPException(status_code=400, detail="No supported fields to update")
    row = db.update_provider(slug, updates)
    if row is None:
        raise HTTPException(status_code=404, detail="Provider not found")
    return {"ok": True, "provider": _provider_view(row)}


@app.delete("/admin/api/providers/{slug}")
async def admin_delete_provider(slug: str, request: Request) -> dict[str, Any]:
    require_admin(request)
    if db.provider_key_count(slug) > 0:
        raise HTTPException(status_code=409, detail="Delete the provider's API keys first")
    if not db.delete_provider(slug):
        raise HTTPException(status_code=404, detail="Provider not found")
    log.info("Admin deleted provider slug=%s", slug)
    return {"ok": True, "deleted": slug}


@app.get("/admin/api/keys")
async def admin_list_keys(request: Request) -> dict[str, Any]:
    require_admin(request)
    return {"ok": True, "keys": [_masked_key_view(k) for k in db.list_keys()]}


@app.post("/admin/api/keys", status_code=201)
async def admin_add_key(request: Request) -> dict[str, Any]:
    require_admin(request)
    data = await _admin_json(request)
    provider = str(data.get("provider") or "").strip().lower()
    provider_row = db.get_provider(provider)
    if provider_row is None:
        raise HTTPException(status_code=400, detail=f"Unknown provider: {provider}")
    if not provider_row.get("enabled"):
        raise HTTPException(status_code=400, detail=f"Provider is disabled: {provider}")
    label = str(data.get("label") or "").strip()
    if not label:
        raise HTTPException(status_code=400, detail="label is required")
    if len(label) > 80:
        raise HTTPException(status_code=400, detail="label is too long")
    api_key = data.get("api_key")
    if not isinstance(api_key, str) or not api_key.strip():
        raise HTTPException(status_code=400, detail="api_key is required")
    api_key = api_key.strip()
    if len(api_key) < 6 or len(api_key) > 500:
        raise HTTPException(status_code=400, detail="api_key length is invalid")
    row = db.add_key(provider, label, api_key)
    log.info("Admin added key id=%s provider=%s label=%s", row.get("id"), provider, label)
    return {"ok": True, "key": _masked_key_view(row)}


@app.patch("/admin/api/keys/{key_id}")
async def admin_update_key(key_id: int, request: Request) -> dict[str, Any]:
    require_admin(request)
    data = await _admin_json(request)
    updates: dict[str, Any] = {}
    if "enabled" in data:
        val = data["enabled"]
        if not isinstance(val, bool):
            raise HTTPException(status_code=400, detail="enabled must be a boolean")
        updates["enabled"] = val
    if "label" in data:
        label = str(data["label"] or "").strip()
        if not label or len(label) > 80:
            raise HTTPException(status_code=400, detail="label is invalid")
        updates["label"] = label
    if not updates:
        raise HTTPException(status_code=400, detail="No supported fields to update")
    row = db.update_key(key_id, updates)
    if row is None:
        raise HTTPException(status_code=404, detail="Key not found")
    return {"ok": True, "key": _masked_key_view(row)}


@app.delete("/admin/api/keys/{key_id}")
async def admin_delete_key(key_id: int, request: Request) -> dict[str, Any]:
    require_admin(request)
    if not db.delete_key(key_id):
        raise HTTPException(status_code=404, detail="Key not found")
    return {"ok": True, "deleted": key_id}


@app.post("/admin/api/keys/{key_id}/reset")
async def admin_reset_key(key_id: int, request: Request) -> dict[str, Any]:
    require_admin(request)
    row = db.reset_key(key_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Key not found")
    return {"ok": True, "key": _masked_key_view(row)}


async def _live_test_gemini(key: str) -> tuple[bool, int, str]:
    import httpx

    base = _provider_base_url("gemini") or CFG.gemini_api_base
    url = f"{base}/models/gemini-3.5-flash-lite:generateContent"
    payload = {
        "contents": [{"parts": [{"text": "Reply with OK."}]}],
        "generationConfig": {"temperature": 0},
    }
    try:
        async with _http_session() as client:
            resp = await client.post(url, params={"key": key}, json=payload)
    except httpx.HTTPError as exc:
        return False, 0, f"{type(exc).__name__}: {exc}"
    if resp.status_code == 200:
        return True, 200, "OK"
    return False, resp.status_code, resp.text[:300]


async def _live_test_nvidia(key: str) -> tuple[bool, int, str]:
    import httpx

    if not _provider_base_url("nvidia"):
        return False, 0, "Provider 'nvidia' is disabled or missing"
    model = DEFAULT_NVIDIA_MODEL
    url = _nvidia_chat_url(model)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with OK."}],
        "max_tokens": 8,
        "temperature": 0,
    }
    headers = {"Authorization": f"Bearer {key}", "Accept": "application/json"}
    try:
        async with _http_session() as client:
            resp = await client.post(url, headers=headers, json=payload)
    except httpx.HTTPError as exc:
        return False, 0, f"{type(exc).__name__}: {exc}"
    if resp.status_code == 200:
        return True, 200, "OK"
    return False, resp.status_code, resp.text[:300]


async def _live_test_openai(provider_slug: str, key: str, model: str) -> tuple[bool, int, str]:
    import httpx

    base = _provider_base_url(provider_slug)
    if not base:
        return False, 0, f"Provider '{provider_slug}' is disabled or missing"
    headers = {"Authorization": f"Bearer {key}", "Accept": "application/json"}
    if provider_slug == "openrouter":
        headers["X-Title"] = "OCR Router"
    try:
        async with _http_session() as client:
            resp = await client.get(_openai_models_url(base), headers=headers)
            if resp.status_code == 200:
                return True, 200, "OK"
            if resp.status_code not in (404, 405):
                return False, resp.status_code, resp.text[:300]
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": "Reply with OK."}],
                "max_tokens": 8,
                "temperature": 0,
            }
            resp = await client.post(_openai_chat_url(base), headers=headers, json=payload)
    except httpx.HTTPError as exc:
        return False, 0, f"{type(exc).__name__}: {exc}"
    if resp.status_code == 200:
        return True, 200, "OK"
    return False, resp.status_code, resp.text[:300]


@app.post("/admin/api/keys/{key_id}/test")
async def admin_test_key(key_id: int, request: Request) -> dict[str, Any]:
    require_admin(request)
    row = db.get_key(key_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Key not found")
    if row["provider"] == "gemini":
        ok, code, message = await _live_test_gemini(row["api_key"])
    elif row["provider"] == "nvidia":
        ok, code, message = await _live_test_nvidia(row["api_key"])
    else:
        model = db.get_settings()["secondary_model"]
        ok, code, message = await _live_test_openai(row["provider"], row["api_key"], model)

    if ok:
        db.mark_key_success(key_id)
        msg = "Key test succeeded"
    elif code in (401, 403):
        db.mark_key_invalid(key_id, f"key test HTTP {code}: {message}")
        msg = f"Key rejected (HTTP {code})"
    elif code == 429:
        if _is_daily_quota(message):
            db.mark_key_exhausted(key_id, f"key test HTTP 429: {message}")
            msg = "Key daily quota exhausted"
        else:
            db.mark_key_cooldown(key_id, 60.0, f"key test HTTP 429: {message}")
            msg = "Key rate limited (cooldown 60s)"
    else:
        db.mark_key_error(key_id, f"key test failed: {message}")
        row["status"]
        msg = f"Key test failed ({type(message).__name__ if not isinstance(message, str) else ('HTTP ' + str(code) if code else 'network error')})"
    fresh = db.get_key(key_id) or row
    return {
        "ok": bool(ok),
        "status": fresh["status"],
        "message": msg,
        "key": _masked_key_view(fresh),
    }


@app.get("/admin/api/settings")
async def admin_get_settings(request: Request) -> dict[str, Any]:
    require_admin(request)
    return {"ok": True, "settings": db.get_settings()}


@app.patch("/admin/api/settings")
async def admin_update_settings(request: Request) -> dict[str, Any]:
    require_admin(request)
    data = await _admin_json(request)
    updates: dict[str, Any] = {}
    for field in (
        "pause_public_ocr",
        "force_local_only",
        "smart_routing",
        "cache_enabled",
        "indra_enabled",
        "local_en_enabled",
        "local_hi_enabled",
    ):
        if field in data:
            val = data[field]
            if not isinstance(val, bool):
                raise HTTPException(status_code=400, detail=f"{field} must be a boolean")
            updates[field] = val
    if "default_local_lang" in data:
        dl_val = str(data["default_local_lang"] or "").strip().lower()
        if dl_val not in ("en", "hi"):
            raise HTTPException(status_code=400, detail="default_local_lang must be 'en' or 'hi'")
        updates["default_local_lang"] = dl_val
    if "small_crop_max_pixels" in data:
        val = data["small_crop_max_pixels"]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise HTTPException(status_code=400, detail="small_crop_max_pixels must be an integer")
        try:
            ival = int(val)
        except Exception:
            raise HTTPException(status_code=400, detail="small_crop_max_pixels must be an integer")
        if ival < 1 or ival > 100_000_000:
            raise HTTPException(status_code=400, detail="small_crop_max_pixels out of range")
        updates["small_crop_max_pixels"] = ival
    if "secondary_model" in data or "nvidia_model" in data:
        raw_val = data.get("secondary_model", data.get("nvidia_model"))
        if not isinstance(raw_val, str) or not raw_val.strip() or len(raw_val.strip()) > 200:
            raise HTTPException(
                status_code=400, detail="secondary_model must be a non-empty string"
            )
        model = raw_val.strip()
        if not MODEL_ID_RE.fullmatch(model):
            raise HTTPException(status_code=400, detail="secondary_model is not a valid model id")
        updates["secondary_model"] = model
    if "system_prompt" in data:
        val = data["system_prompt"]
        if not isinstance(val, str):
            raise HTTPException(status_code=400, detail="system_prompt must be a string")
        if len(val) > 8000:
            raise HTTPException(
                status_code=400, detail="system_prompt is too long (max 8000 chars)"
            )
        updates["system_prompt"] = val
    current = db.get_settings()
    ctx = dict(current)
    if "secondary_model" in updates:
        ctx["secondary_model"] = updates["secondary_model"]
        ctx["nvidia_model"] = updates["secondary_model"]
    for field in ("primary_model", "light_model"):
        if field in data:
            val = data[field]
            if not isinstance(val, str):
                raise HTTPException(status_code=400, detail=f"{field} must be a string")
            model = val.strip()
            if not MODEL_ID_RE.fullmatch(model) or model_provider(model, ctx) is None:
                raise HTTPException(
                    status_code=400, detail=f"{field} is not a valid routable model id"
                )
            updates[field] = model
    if "fallback_models" in data:
        val = data["fallback_models"]
        if not isinstance(val, list):
            raise HTTPException(status_code=400, detail="fallback_models must be a list")
        cleaned: list[str] = []
        for item in val:
            if not isinstance(item, str):
                raise HTTPException(status_code=400, detail="fallback_models must contain strings")
            model = item.strip()
            if not MODEL_ID_RE.fullmatch(model) or model_provider(model, ctx) is None:
                raise HTTPException(status_code=400, detail=f"Invalid fallback model: {model[:80]}")
            if model not in cleaned:
                cleaned.append(model)
        if len(cleaned) > 8:
            raise HTTPException(status_code=400, detail="fallback_models supports at most 8 models")
        updates["fallback_models"] = json.dumps(cleaned)
    if not updates:
        raise HTTPException(status_code=400, detail="No supported settings fields")
    db.update_settings(updates)
    log.info("Admin updated settings: %s", ", ".join(sorted(updates.keys())))
    if "indra_enabled" in updates and not updates["indra_enabled"]:
        local_manager._unload_sync("indra", "disabled_in_settings")
    if "local_en_enabled" in updates and not updates["local_en_enabled"]:
        local_manager._unload_sync("local_en", "disabled_in_settings")
    if "local_hi_enabled" in updates and not updates["local_hi_enabled"]:
        local_manager._unload_sync("local", "disabled_in_settings")
    return {"ok": True, "settings": db.get_settings()}


@app.post("/admin/api/worker/unload")
async def admin_unload_worker(request: Request) -> dict[str, Any]:
    require_admin(request)
    engine: str | None = None
    try:
        raw = await request.body()
        if raw:
            data = json.loads(raw.decode("utf-8"))
            if isinstance(data, dict) and data.get("engine"):
                engine = str(data["engine"]).strip().lower()
    except Exception:
        pass
    async with local_manager._lock:
        stopped = await asyncio.to_thread(local_manager._unload_sync, engine, "manual_admin_unload")
    return {
        "ok": True,
        "stopped": stopped,
        "loaded_engines": local_manager.loaded_names(),
        "worker_rss_mb": round(local_manager.worker_rss_mb(), 1),
        "rss_mb": round(current_rss_mb(), 1),
        **_host_ram_mb(),
    }


@app.get("/admin/api/user-keys")
async def admin_list_user_keys(request: Request) -> dict[str, Any]:
    require_admin(request)
    return {"ok": True, "keys": db.list_user_keys()}


@app.post("/admin/api/user-keys", status_code=201)
async def admin_add_user_key(request: Request) -> dict[str, Any]:
    require_admin(request)
    data = await _admin_json(request)
    label = str(data.get("label") or "").strip()
    if not label:
        raise HTTPException(status_code=400, detail="label is required")
    if len(label) > 80:
        raise HTTPException(status_code=400, detail="label is too long")
    supplied = data.get("api_key")
    generated = False
    if supplied is None or (isinstance(supplied, str) and not supplied.strip()):
        api_key = "ocr_" + secrets.token_urlsafe(32)
        generated = True
    else:
        if not isinstance(supplied, str):
            raise HTTPException(status_code=400, detail="api_key must be a string")
        api_key = supplied.strip()
        if len(api_key) < 8 or len(api_key) > 300:
            raise HTTPException(status_code=400, detail="api_key length must be 8..300 characters")
    try:
        row = db.add_user_key(label, api_key)
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="That API key already exists")
    log.info("Admin added user key id=%s label=%s generated=%s", row.get("id"), label, generated)
    return {
        "ok": True,
        "key": row,
        "generated": generated,
        "api_key": api_key if generated else None,
        "notice": "Copy this key now; it is shown only once."
        if generated
        else "Key created; raw value is not returned.",
    }


@app.patch("/admin/api/user-keys/{key_id}")
async def admin_update_user_key(key_id: int, request: Request) -> dict[str, Any]:
    require_admin(request)
    data = await _admin_json(request)
    updates: dict[str, Any] = {}
    if "enabled" in data:
        if not isinstance(data["enabled"], bool):
            raise HTTPException(status_code=400, detail="enabled must be a boolean")
        updates["enabled"] = data["enabled"]
    if "label" in data:
        label = str(data["label"] or "").strip()
        if not label or len(label) > 80:
            raise HTTPException(status_code=400, detail="label is invalid")
        updates["label"] = label
    if not updates:
        raise HTTPException(status_code=400, detail="No supported fields to update")
    row = db.update_user_key(key_id, updates)
    if row is None:
        raise HTTPException(status_code=404, detail="User key not found")
    return {"ok": True, "key": row}


@app.delete("/admin/api/user-keys/{key_id}")
async def admin_delete_user_key(key_id: int, request: Request) -> dict[str, Any]:
    require_admin(request)
    if not db.delete_user_key(key_id):
        raise HTTPException(status_code=404, detail="User key not found")
    log.info("Admin deleted user key id=%s", key_id)
    return {"ok": True, "deleted": key_id}


PRESET_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,49}$")


@app.get("/admin/api/presets")
async def admin_list_presets(request: Request) -> dict[str, Any]:
    require_admin(request)
    return {"ok": True, "presets": db.list_presets()}


@app.put("/admin/api/presets/{slug}")
async def admin_upsert_preset(slug: str, request: Request) -> dict[str, Any]:
    require_admin(request)
    clean_slug = slug.strip().lower()
    if not PRESET_SLUG_RE.fullmatch(clean_slug):
        raise HTTPException(status_code=400, detail="Invalid preset slug (a-z, 0-9, -, _)")
    data = await _admin_json(request)
    name = str(data.get("name") or clean_slug).strip()[:80]
    cfg = data.get("config")
    if not isinstance(cfg, dict):
        raise HTTPException(status_code=400, detail="config must be a JSON object")
    shared = parse_bool(data.get("shared")) if "shared" in data else True
    row = db.upsert_preset(clean_slug, name, cfg, owner_label="", is_shared=shared, allow_override_other=True)
    return {"ok": True, "preset": row}


@app.delete("/admin/api/presets/{slug}")
async def admin_delete_preset(slug: str, request: Request) -> dict[str, Any]:
    require_admin(request)
    if not db.delete_preset(slug.strip().lower()):
        raise HTTPException(status_code=404, detail="Preset not found")
    return {"ok": True, "deleted": slug}


@app.post("/admin/api/cache/clear")
async def admin_cache_clear(request: Request) -> dict[str, Any]:
    require_admin(request)
    cleared = cache.clear()
    log.info("Admin cleared response cache items=%d", cleared)
    return {"ok": True, "cleared": cleared, "cache_count": cache.count()}


def main() -> None:
    import uvicorn

    host = (os.environ.get("OCR_HOST") or "127.0.0.1").strip()
    port = _int_env("OCR_PORT", 8787)
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
