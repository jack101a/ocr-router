"""Security utilities for OCR Router: API key encryption at rest & SSRF checks."""

from __future__ import annotations

import base64
import hashlib
import ipaddress
import os
import re
import socket
from urllib.parse import urlparse

ENC_PREFIX = "enc:v1:"
BASE_URL_RE = re.compile(r"^https?://[A-Za-z0-9.\-]+(?::\d{1,5})?(?:/[^\s]*)?$")

try:
    from cryptography.fernet import Fernet, InvalidToken

    _HAS_FERNET = True
except Exception:
    Fernet = None  # type: ignore[assignment]
    InvalidToken = Exception  # type: ignore[assignment]
    _HAS_FERNET = False


class KeyCipher:
    """Encrypts/decrypts upstream provider API keys at rest in SQLite.

    Uses Fernet (AES-128-CBC + HMAC-SHA256) derived from DB_ENC_KEY or
    SESSION_SECRET. Existing plaintext rows remain readable for seamless
    migration and are encrypted on new writes.
    """

    def __init__(self, secret: str) -> None:
        self._fernet = None
        if _HAS_FERNET and secret:
            digest = hashlib.sha256(f"ocr-router-db-key-v1:{secret}".encode()).digest()
            key = base64.urlsafe_b64encode(digest)
            self._fernet = Fernet(key)

    @property
    def enabled(self) -> bool:
        return self._fernet is not None

    def encrypt(self, plaintext: str) -> str:
        if not plaintext or plaintext.startswith(ENC_PREFIX) or self._fernet is None:
            return plaintext
        token = self._fernet.encrypt(plaintext.encode("utf-8")).decode("ascii")
        return f"{ENC_PREFIX}{token}"

    def decrypt(self, stored: str) -> str:
        if not stored or not stored.startswith(ENC_PREFIX):
            return stored
        if self._fernet is None:
            return stored
        token = stored[len(ENC_PREFIX) :]
        try:
            return self._fernet.decrypt(token.encode("ascii")).decode("utf-8")
        except (InvalidToken, ValueError):
            return ""


def _is_forbidden_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def validate_provider_base_url(
    url: str, *, allow_private: bool | None = None
) -> tuple[bool, str]:
    """Validate custom provider base_url against format and SSRF rules.

    Set env ALLOW_PRIVATE_PROVIDER_URLS=1 only for local integration testing.
    """
    raw = (url or "").strip().rstrip("/")
    if not BASE_URL_RE.fullmatch(raw):
        return False, "base_url must be a valid http(s) URL"
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False, "base_url must use http or https with a valid hostname"

    if allow_private is None:
        allow_private = os.environ.get("ALLOW_PRIVATE_PROVIDER_URLS") == "1"
    if allow_private:
        return True, ""

    host = parsed.hostname.lower().strip("[]")
    if host in ("localhost", "localhost.localdomain") or host.endswith(".local"):
        return False, "base_url cannot target localhost or .local domains"

    # Check literal IP first (fast, no DNS lookup).
    try:
        ip_obj = ipaddress.ip_address(host)
        if _is_forbidden_ip(ip_obj):
            return False, f"base_url cannot target private/reserved IP ({ip_obj})"
        return True, ""
    except ValueError:
        pass

    # Resolve hostname if DNS is reachable; reject any private/loopback target.
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
        for info in infos:
            addr = info[4][0]
            try:
                ip_obj = ipaddress.ip_address(addr)
                if _is_forbidden_ip(ip_obj):
                    return False, f"base_url resolves to private/reserved IP ({addr})"
            except ValueError:
                continue
    except socket.gaierror:
        # Don't block valid external hostnames solely because DNS is offline.
        pass
    return True, ""
