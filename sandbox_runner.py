#!/usr/bin/env python3
"""Least-privilege launcher for OCR Router server and Cloudflare tunnel.

Uses Bubblewrap (unprivileged user/pid/mount namespaces) so each process sees
only the files it strictly needs:

  server  -> local Python/venv/models/code (read-only), router.db + journal
             (read-write files), .spool (read-write temp dir). No .env, no
             logs, no shell binaries, no host home directory, no host /proc.
  tunnel  -> only the cloudflared binary + DNS/CA config; no project files,
             no secrets, no shell binaries.

The launcher itself reads .env on the host and passes required values into the
server process environment; .env is never mounted inside the sandbox.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import shutil
import sys
from pathlib import Path
from typing import NoReturn

BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"
BWRAP = shutil.which("bwrap") or "/usr/bin/bwrap"

RUNTIME_OVERRIDE_KEYS = (
    "GEMINI_API_BASE",
    "NVIDIA_API_BASE",
    "NVIDIA_MODELS_BASE",
    "NVIDIA_CV_BASE",
    "NVIDIA_INTEGRATE_BASE",
    "NVIDIA_API_KEYS",
    "LOCAL_IDLE_UNLOAD_SEC",
)


def _die(message: str) -> NoReturn:
    print(f"sandbox_runner: {message}", file=sys.stderr, flush=True)
    raise SystemExit(1)


def _parse_dotenv(path: Path) -> dict[str, str]:
    if not path.is_file():
        _die(f"required config file missing: {path}")
    out: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            out[key] = value
    return out


def _ensure_private_file(path: Path, mode: int = 0o600) -> None:
    if path.exists():
        if not path.is_file():
            _die(f"expected regular file: {path}")
    else:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, mode)
        os.close(fd)
    try:
        os.chmod(path, mode)
    except OSError:
        pass


def _ensure_private_dir(path: Path, mode: int = 0o700) -> None:
    path.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path, mode)
    except OSError:
        pass


def _read_only_sources() -> list[tuple[str, str]]:
    """Return (host source, sandbox target) read-only binds required at runtime."""
    mounts: list[tuple[str, str]] = []
    for required in ("/usr/lib", "/usr/share/zoneinfo", "/etc/ssl"):
        if Path(required).exists():
            mounts.append((required, required))
    for optional in (
        "/etc/resolv.conf",
        "/etc/hosts",
        "/etc/nsswitch.conf",
        "/etc/localtime",
        "/usr/share/ca-certificates",
    ):
        if Path(optional).exists():
            mounts.append((optional, optional))
    return mounts


def _base_bwrap_args() -> list[str]:
    return [
        BWRAP,
        "--unshare-all",
        "--share-net",
        "--die-with-parent",
        "--new-session",
    ]


def _common_root_args() -> list[str]:
    args: list[str] = []
    for src, dst in _read_only_sources():
        args.extend(["--ro-bind", src, dst])
    # /lib -> usr/lib so the project-local dynamic Python finds system libs.
    args.extend(["--symlink", "usr/lib", "/lib"])
    args.extend(["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"])
    # ONNX Runtime reads CPU topology from sysfs; expose only that subtree.
    args.extend(
        [
            "--dir",
            "/sys",
            "--dir",
            "/sys/devices",
            "--dir",
            "/sys/devices/system",
        ]
    )
    if Path("/sys/devices/system/cpu").exists():
        args.extend(["--ro-bind", "/sys/devices/system/cpu", "/sys/devices/system/cpu"])
    return args


def run_server() -> None:
    dotenv = _parse_dotenv(ENV_FILE)
    env: dict[str, str] = {
        "HOME": "/tmp",
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "TMPDIR": str(BASE_DIR / ".spool"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    for key in RUNTIME_OVERRIDE_KEYS:
        if key in os.environ:
            env[key] = os.environ[key]
    # Match server .env semantics: .env values populate/override config vars.
    env.update(dotenv)
    env["OCR_SANDBOXED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[var] = "1"

    raw_ocr_key = env.get("OCR_API_KEY", "").strip()
    raw_admin_pw = env.get("ADMIN_PASSWORD", "").strip()
    session_secret = env.get("SESSION_SECRET", "").strip()
    if not raw_ocr_key:
        _die("OCR_API_KEY missing from .env")
    if len(raw_admin_pw) < 16:
        _die("ADMIN_PASSWORD missing or shorter than 16 chars in .env")
    if len(session_secret) < 32:
        _die("SESSION_SECRET missing or shorter than 32 chars in .env")

    # Never place plaintext admin password or legacy OCR key inside the
    # sandboxed server environment. Keep only one-way verifiers.
    env["ADMIN_PASSWORD_HMAC"] = hmac.new(
        session_secret.encode("utf-8"), raw_admin_pw.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    env.pop("ADMIN_PASSWORD", None)
    env["OCR_API_KEY_SHA256"] = hashlib.sha256(raw_ocr_key.encode("utf-8")).hexdigest()
    env["OCR_API_KEY_HINT"] = (
        "••••" if len(raw_ocr_key) <= 8 else f"{raw_ocr_key[:4]}••••{raw_ocr_key[-4:]}"
    )
    env.pop("OCR_API_KEY", None)
    for empty_key in ("GEMINI_API_KEYS", "NVIDIA_API_KEYS", "NVIDIA_API_KEY"):
        if not env.get(empty_key, "").strip():
            env.pop(empty_key, None)

    router_db = BASE_DIR / "router.db"
    journal = BASE_DIR / "router.db-journal"
    _ensure_private_file(router_db)
    _ensure_private_file(journal)
    _ensure_private_dir(BASE_DIR / ".spool")

    for required_dir in ("python", "venv", "models"):
        if not (BASE_DIR / required_dir).is_dir():
            _die(f"required runtime directory missing: {BASE_DIR / required_dir}")
    for required_file in ("ocr_router_server.py", "security_utils.py", "triage.py", "spatial.py", "admin_dashboard.html", "admin_dashboard.js"):
        if not (BASE_DIR / required_file).is_file():
            _die(f"required runtime file missing: {BASE_DIR / required_file}")

    args = _base_bwrap_args() + _common_root_args()
    # Create the exact project path inside the private tmpfs root so the venv's
    # absolute python symlink resolves without exposing the host directory.
    parts = BASE_DIR.parts
    prefix = Path(parts[0])
    for part in parts[1:]:
        prefix = prefix / part
        args.extend(["--dir", str(prefix)])
    for sub in ("python", "venv", "models"):
        src = str(BASE_DIR / sub)
        args.extend(["--ro-bind", src, src])
    for filename in ("ocr_router_server.py", "security_utils.py", "triage.py", "spatial.py", "admin_dashboard.html", "admin_dashboard.js"):
        src = str(BASE_DIR / filename)
        args.extend(["--ro-bind", src, src])
    args.extend(["--bind", str(router_db), str(router_db)])
    args.extend(["--bind", str(journal), str(journal)])
    args.extend(["--bind", str(BASE_DIR / ".spool"), str(BASE_DIR / ".spool")])
    args.extend(
        [
            "--chdir",
            str(BASE_DIR),
            str(BASE_DIR / "venv" / "bin" / "python"),
            "-u",
            str(BASE_DIR / "ocr_router_server.py"),
        ]
    )
    os.execvpe(BWRAP, args, env)


def run_tunnel() -> None:
    binary = BASE_DIR / "bin" / "cloudflared"
    if not binary.is_file():
        _die(f"cloudflared binary missing: {binary}")
    env = {
        "HOME": "/tmp",
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "TMPDIR": "/tmp",
        "LANG": "C.UTF-8",
        "SSL_CERT_FILE": "/etc/ssl/certs/ca-certificates.crt",
    }
    args = _base_bwrap_args()
    for src, dst in _read_only_sources():
        # The tunnel doesn't need Python libs; keep CA/DNS config and /usr/lib
        # only if the binary requires it (cloudflared is normally static).
        if src in (
            "/etc/ssl",
            "/etc/resolv.conf",
            "/etc/hosts",
            "/etc/nsswitch.conf",
            "/usr/share/ca-certificates",
        ):
            args.extend(["--ro-bind", src, dst])
    args.extend(
        [
            "--ro-bind",
            str(binary),
            "/cloudflared",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--chdir",
            "/tmp",
            "/cloudflared",
            "tunnel",
            "--url",
            "http://127.0.0.1:8787",
            "--no-autoupdate",
        ]
    )
    os.execvpe(BWRAP, args, env)


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in ("server", "tunnel"):
        _die("usage: sandbox_runner.py <server|tunnel>")
    if sys.argv[1] == "server":
        run_server()
    else:
        run_tunnel()


if __name__ == "__main__":
    main()
