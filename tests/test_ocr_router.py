#!/usr/bin/env python3
"""Self-test suite for the temporary OCR Router server + Cloudflare tunnel."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"
LOCAL = "http://127.0.0.1:8787"
DEPLOY_ROOT = BASE_DIR.parent

RESULTS: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))


def load_api_key() -> str:
    for line in (BASE_DIR / ".env").read_text().splitlines():
        if line.startswith("OCR_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError("OCR_API_KEY missing from .env")


def get_tunnel_url() -> str:
    text = (LOGS_DIR / "tunnel.log").read_text(errors="replace")
    m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", text)
    if not m:
        raise RuntimeError("trycloudflare URL not found in tunnel.log")
    return m.group(0)


def find_font(candidates: list[str]) -> str | None:
    for p in candidates:
        if Path(p).is_file():
            return p
    return None


def make_mixed_png() -> tuple[bytes, list[str]]:
    latin = find_font(
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    deva = find_font([str(MODELS_DIR / "NotoSansDevanagari.ttf")])
    if not latin:
        raise RuntimeError("No Latin font available for test image")
    img = Image.new("RGB", (1100, 230), "white")
    draw = ImageDraw.Draw(img)
    fl = ImageFont.truetype(latin, 46)
    draw.text((30, 25), "2025-0042 1500", fill="black", font=fl)
    expected = ["2025", "1500"]
    if deva:
        fd = ImageFont.truetype(deva, 46)
        draw.text((30, 115), "भारत 12345", fill="black", font=fd)
        expected.append("12345")
        expected.append("भारत")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue(), expected


def make_english_png() -> tuple[bytes, list[str]]:
    latin = find_font(
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    if not latin:
        raise RuntimeError("No Latin font available for test image")
    img = Image.new("RGB", (1000, 180), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(latin, 44)
    draw.text((30, 25), "INVOICE NO: AB-1234", fill="black", font=font)
    draw.text((30, 95), "Total Amount 1500 INR", fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue(), ["INVOICE", "AB-1234", "1500"]


def check_isolation() -> None:
    # 1a. Socket binding
    ss_out = subprocess.run(["ss", "-tlnp"], capture_output=True, text=True).stdout
    lines = [ln for ln in ss_out.splitlines() if ":8787" in ln]
    local_addrs = []
    for ln in lines:
        parts = ln.split()
        if len(parts) >= 4:
            local_addrs.append(parts[3])
    ok_socket = bool(local_addrs) and all(a == "127.0.0.1:8787" for a in local_addrs)
    record("Isolation: only 127.0.0.1:8787 bound", ok_socket, f"listeners={local_addrs}")

    # 1b. No files created outside tmp-ocr-router at deploy root
    entries = sorted(p.name for p in DEPLOY_ROOT.iterdir())
    ok_root = entries == [BASE_DIR.name]
    record("Isolation: no files created outside tmp-ocr-router", ok_root, f"root entries={entries}")

    # 1c. Existing VPS services unaffected (key ports still listening)
    expected_ports = ["80", "443", "5432", "6379"]
    listening = set()
    for ln in ss_out.splitlines():
        parts = ln.split()
        if len(parts) >= 4 and parts[0] == "LISTEN":
            listening.add(parts[3].rsplit(":", 1)[-1])
    missing = [p for p in expected_ports if p not in listening]
    record(
        "Isolation: existing services untouched (80/443/5432/6379 listening)",
        not missing,
        f"missing={missing}",
    )

    # 1d. Server PID alive
    pid = int((BASE_DIR / "server.pid").read_text().strip())
    alive = Path(f"/proc/{pid}").exists()
    record("Isolation: server PID alive", alive, f"pid={pid}")


def check_health_sync(client: httpx.Client, api_key: str) -> dict:
    r = client.get(f"{LOCAL}/health")
    ok_status = r.status_code == 200
    data = r.json() if ok_status else {}
    required = [
        "status",
        "mode",
        "local_time_ist",
        "load_5m",
        "active_threads",
        "loaded_engines",
        "available_engines",
        "rss_mb",
        "uptime_s",
    ]
    missing = [k for k in required if k not in data]
    ok_fields = ok_status and not missing and data.get("status") == "ok"
    record(
        "Health: 200 with required fields",
        ok_fields,
        f"http={r.status_code} missing={missing} body={json.dumps(data)}",
    )
    ok_mode = data.get("mode") in ("warm_hours", "on_demand")
    ist_hour = datetime.now(ZoneInfo("Asia/Kolkata")).hour
    expected_mode = "warm_hours" if 10 <= ist_hour < 18 else "on_demand"
    ok_mode = ok_mode and data.get("mode") == expected_mode
    record(
        "Health: mode matches IST schedule (10:00-18:00 warm)",
        ok_mode,
        f"mode={data.get('mode')} expected={expected_mode} ist_hour={ist_hour}",
    )
    load5 = float(data.get("load_5m", -1))
    exp_threads = 2 if load5 < 1.0 else 1
    ok_threads = data.get("active_threads") == exp_threads and data.get("active_threads") in (1, 2)
    record(
        "Health: dynamic active_threads matches 5-min load rule",
        ok_threads,
        f"load_5m={load5} active_threads={data.get('active_threads')} expected={exp_threads}",
    )
    ok_types = (
        isinstance(data.get("rss_mb"), (int, float))
        and data["rss_mb"] > 0
        and isinstance(data.get("uptime_s"), int)
        and data["uptime_s"] >= 0
        and "IST" in str(data.get("local_time_ist"))
    )
    record(
        "Health: rss_mb / uptime_s / local_time_ist sane",
        ok_types,
        f"rss_mb={data.get('rss_mb')} uptime_s={data.get('uptime_s')} time={data.get('local_time_ist')}",
    )
    if expected_mode == "warm_hours":
        ok_warm = "rapidocr_hi" in data.get("loaded_engines", [])
        record(
            "Health: rapidocr_hi warm in RAM during warm hours",
            ok_warm,
            f"loaded={data.get('loaded_engines')}",
        )
    return data


def check_auth_errors(client: httpx.Client, api_key: str, english_png: bytes) -> None:
    # Missing key -> 401
    r = client.post(
        f"{LOCAL}/ocr", files={"file": ("t.png", english_png, "image/png")}, data={"engine": "auto"}
    )
    record("Auth: missing X-API-Key -> 401", r.status_code == 401, f"http={r.status_code}")
    # Wrong key -> 401
    r = client.post(
        f"{LOCAL}/ocr",
        headers={"X-API-Key": "wrong-key"},
        files={"file": ("t.png", english_png, "image/png")},
        data={"engine": "auto"},
    )
    record("Auth: wrong X-API-Key -> 401", r.status_code == 401, f"http={r.status_code}")
    # Corrupt bytes -> 400
    r = client.post(
        f"{LOCAL}/ocr",
        headers={"X-API-Key": api_key},
        files={"file": ("bad.png", b"this is not a real image", "image/png")},
        data={"engine": "auto"},
    )
    record(
        "Errors: corrupt image bytes -> 400 (no 500)", r.status_code == 400, f"http={r.status_code}"
    )
    # >10MB payload -> 413
    big = b"x" * (10 * 1024 * 1024 + 1024)
    r = client.post(
        f"{LOCAL}/ocr",
        headers={"X-API-Key": api_key},
        files={"file": ("big.png", big, "image/png")},
        data={"engine": "auto"},
    )
    record("Errors: payload > 10 MB -> 413", r.status_code == 413, f"http={r.status_code}")
    # engine=nvidia unconfigured -> 503
    r = client.post(
        f"{LOCAL}/ocr",
        headers={"X-API-Key": api_key},
        files={"file": ("t.png", english_png, "image/png")},
        data={"engine": "nvidia"},
    )
    record(
        "Errors: engine=nvidia unconfigured -> 503",
        r.status_code == 503,
        f"http={r.status_code} body={r.text[:120]}",
    )
    # CORS preflight OPTIONS /ocr -> 200
    r = client.options(
        f"{LOCAL}/ocr",
        headers={
            "Origin": "https://example.com",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "X-API-Key, Content-Type",
        },
    )
    allow_origin = r.headers.get("access-control-allow-origin")
    allow_methods = r.headers.get("access-control-allow-methods", "")
    ok_cors = (
        r.status_code == 200
        and allow_origin in ("*", "https://example.com")
        and "POST" in allow_methods
    )
    record(
        "CORS: OPTIONS /ocr -> 200 with allow headers",
        ok_cors,
        f"http={r.status_code} allow-origin={allow_origin} allow-methods={allow_methods}",
    )
    # Invalid JSON/base64 -> 400
    r = client.post(
        f"{LOCAL}/ocr", headers={"X-API-Key": api_key}, json={"image_base64": "!!!notbase64!!!"}
    )
    record("Errors: invalid base64 -> 400", r.status_code == 400, f"http={r.status_code}")


async def async_ocr_checks(
    api_key: str,
    mixed_png: bytes,
    mixed_expected: list[str],
    english_png: bytes,
    english_expected: list[str],
    health_before: dict,
) -> dict:
    headers = {"X-API-Key": api_key}
    results: dict = {}
    async with httpx.AsyncClient(timeout=120.0) as client:
        # 4a. multipart + engine=auto on mixed English/numbers (+Hindi)
        t = time.perf_counter()
        r = await client.post(
            f"{LOCAL}/ocr",
            headers=headers,
            files={"file": ("mixed.png", mixed_png, "image/png")},
            data={"engine": "auto"},
        )
        wall_ms = int((time.perf_counter() - t) * 1000)
        body = r.json() if r.status_code == 200 else {}
        text = body.get("text", "")
        ok = (
            r.status_code == 200
            and body.get("ok") is True
            and body.get("engine_used") == "rapidocr_hi"
            and body.get("model_used") == "ppocr_v4_devanagari"
            and body.get("threads_used") in (1, 2)
            and all(tok in text for tok in mixed_expected)
            and isinstance(body.get("lines"), list)
            and len(body["lines"]) > 0
            and all("text" in ln and "confidence" in ln for ln in body["lines"])
        )
        record(
            "OCR auto (multipart): Hindi+English+digits accurate",
            ok,
            f"http={r.status_code} latency_ms={body.get('latency_ms')} wall_ms={wall_ms} "
            f"threads={body.get('threads_used')} text={text!r}",
        )
        results["hi_latency_ms"] = body.get("latency_ms")
        results["hi_text"] = text

        # 4b. JSON base64 + engine=rapidocr_en + xerox_clean=true
        b64 = base64.b64encode(english_png).decode()
        t = time.perf_counter()
        r = await client.post(
            f"{LOCAL}/ocr",
            headers=headers,
            json={
                "image_base64": b64,
                "mime_type": "image/png",
                "engine": "rapidocr_en",
                "xerox_clean": True,
            },
        )
        wall_ms = int((time.perf_counter() - t) * 1000)
        body = r.json() if r.status_code == 200 else {}
        text = body.get("text", "")
        ok = (
            r.status_code == 200
            and body.get("ok") is True
            and body.get("engine_used") == "rapidocr_en"
            and body.get("model_used") == "ppocr_v5_en"
            and body.get("threads_used") in (1, 2)
            and all(tok in text for tok in english_expected)
        )
        record(
            "OCR rapidocr_en (JSON base64 + xerox_clean=true) accurate",
            ok,
            f"http={r.status_code} latency_ms={body.get('latency_ms')} wall_ms={wall_ms} "
            f"threads={body.get('threads_used')} text={text!r}",
        )
        results["en_latency_ms"] = body.get("latency_ms")
        results["en_text"] = text

        # 4c. Two concurrent requests -> both 200, queued by semaphore
        async def one(i: int):
            t0 = time.perf_counter()
            resp = await client.post(
                f"{LOCAL}/ocr",
                headers=headers,
                json={
                    "image_base64": b64,
                    "format": "png",
                    "engine": "rapidocr_en",
                    "xerox_clean": False,
                },
            )
            dt = int((time.perf_counter() - t0) * 1000)
            return (
                i,
                resp.status_code,
                dt,
                (resp.json().get("latency_ms") if resp.status_code == 200 else None),
                resp.text[:120],
            )

        t0 = time.perf_counter()
        conc = await asyncio.gather(one(1), one(2))
        total_ms = int((time.perf_counter() - t0) * 1000)
        ok = all(c[1] == 200 for c in conc)
        record(
            "Concurrency: 2 simultaneous requests both 200",
            ok,
            f"total_wall_ms={total_ms} results={[(c[0], c[1], c[2], c[3]) for c in conc]}",
        )
        results["concurrent"] = conc

        # reload check for hi warm state before memory test
        h = (await client.get(f"{LOCAL}/health")).json()
        results["health_before_unload"] = h
        results["loaded_before_unload"] = h.get("loaded_engines", [])
    return results


def wait_public_dns(host: str, timeout_s: float = 180.0) -> tuple[bool, str]:
    """Poll Cloudflare DoH (not the local resolver) to avoid negative caching."""
    deadline = time.time() + timeout_s
    last = "no answer"
    with httpx.Client(timeout=5.0) as dns_client:
        while time.time() < deadline:
            try:
                r = dns_client.get(
                    "https://cloudflare-dns.com/dns-query",
                    params={"name": host, "type": "A"},
                    headers={"accept": "application/dns-json"},
                )
                data = r.json()
                answers = [a.get("data") for a in data.get("Answer", []) if a.get("type") in (1, 5)]
                if answers:
                    return True, f"answers={answers}"
                last = f"status={data.get('Status')} authority={data.get('Authority')}"
            except Exception as exc:
                last = f"{type(exc).__name__}: {exc}"
            time.sleep(0.5)
    return False, last


def check_tunnel(api_key: str, tunnel_url: str, english_png: bytes) -> dict:
    out: dict = {}
    auth = {"X-API-Key": api_key}
    host = tunnel_url.split("://", 1)[-1].split("/", 1)[0]
    dns_ok, dns_detail = wait_public_dns(host)
    record("Tunnel: hostname resolves via public DNS (DoH)", dns_ok, dns_detail)
    if dns_ok:
        time.sleep(1.0)  # let the edge route propagate before hitting system resolver
    with httpx.Client(timeout=60.0) as client:
        h_data = None
        last_err = ""
        for _attempt in range(20):
            try:
                r = client.get(f"{tunnel_url}/health")
                if r.status_code == 200:
                    h_data = r.json()
                    break
                last_err = f"http={r.status_code}"
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(1.0)
        ok = bool(h_data) and h_data.get("status") == "ok"
        record(
            "Tunnel: GET /health via public trycloudflare URL",
            ok,
            f"url={tunnel_url} last_err={last_err} body={json.dumps(h_data) if h_data else None}",
        )
        out["tunnel_health"] = h_data
        try:
            r = client.post(
                f"{tunnel_url}/ocr",
                headers=auth,
                files={"file": ("english.png", english_png, "image/png")},
                data={"engine": "rapidocr_en"},
            )
            body = r.json() if r.status_code == 200 else {}
            text = body.get("text", "")
            ok2 = (
                r.status_code == 200
                and body.get("ok") is True
                and all(tok in text for tok in ("INVOICE", "1500"))
            )
            record(
                "Tunnel: POST /ocr via public URL with X-API-Key",
                ok2,
                f"http={r.status_code} latency_ms={body.get('latency_ms')} text={text!r} body={r.text[:160] if not ok2 else ''}",
            )
            out["tunnel_ocr"] = body
        except Exception as exc:
            record(
                "Tunnel: POST /ocr via public URL with X-API-Key",
                False,
                f"{type(exc).__name__}: {exc}",
            )
    return out


def check_unload() -> dict:
    pid = int((BASE_DIR / "server.pid").read_text().strip())
    out: dict = {}
    with httpx.Client(timeout=30.0) as client:
        before = client.get(f"{LOCAL}/health").json()
        rss_before = before.get("rss_mb")
        loaded_before = before.get("loaded_engines", [])
        # Trigger the internal SIGUSR1 test hook -> unload all engines, gc + malloc_trim
        os.kill(pid, signal.SIGUSR1)
        after = {}
        for _ in range(40):
            time.sleep(0.25)
            after = client.get(f"{LOCAL}/health").json()
            if after.get("loaded_engines") == []:
                break
        rss_after = after.get("rss_mb")
        ok_unloaded = after.get("loaded_engines") == []
        record(
            "Memory: unload cycle releases engines",
            ok_unloaded,
            f"loaded_before={loaded_before} loaded_after={after.get('loaded_engines')}",
        )
        ok_drop = (
            isinstance(rss_before, (int, float))
            and isinstance(rss_after, (int, float))
            and rss_after <= rss_before
        )
        record(
            "Memory: RSS does not increase after unload + malloc_trim",
            ok_drop,
            f"rss_before_mb={rss_before} rss_after_mb={rss_after} "
            f"delta_mb={round(rss_after - rss_before, 1) if isinstance(rss_after, (int, float)) and isinstance(rss_before, (int, float)) else 'n/a'}",
        )
        out["rss_before_mb"] = rss_before
        out["rss_after_mb"] = rss_after
        out["loaded_before"] = loaded_before
        out["loaded_after"] = after.get("loaded_engines")

        # Confirm engine reload works after unload (on-demand)
        r = client.get(f"{LOCAL}/health")
        record(
            "Memory: /health still 200 after unload", r.status_code == 200, f"http={r.status_code}"
        )
    return out


def check_logs() -> None:
    server_log = (LOGS_DIR / "server.log").read_text(errors="replace")
    tunnel_log = (LOGS_DIR / "tunnel.log").read_text(errors="replace")
    ok_tb = "Traceback" not in server_log
    record(
        "Logs: zero tracebacks in server.log",
        ok_tb,
        f"traceback_count={server_log.count('Traceback')} lines={len(server_log.splitlines())}",
    )
    err_lines = [ln for ln in tunnel_log.splitlines() if re.search(r"\bERR\b", ln)]
    record("Logs: no ERR lines in tunnel.log", not err_lines, f"err_count={len(err_lines)}")
    ok_url = "trycloudflare.com" in tunnel_log
    record("Logs: tunnel.log contains trycloudflare URL", ok_url)


def main() -> int:
    api_key = load_api_key()
    tunnel_url = get_tunnel_url()
    mixed_png, mixed_expected = make_mixed_png()
    english_png, english_expected = make_english_png()

    print("=== 1. Isolation & socket ===")
    check_isolation()

    print("=== 2. Health & dynamic threads ===")
    with httpx.Client(timeout=60.0) as client:
        health = check_health_sync(client, api_key)
        print("=== 3. Auth, validation & CORS ===")
        check_auth_errors(client, api_key, english_png)

    print("=== 4. OCR accuracy, latency & concurrency ===")
    async_results = asyncio.run(
        async_ocr_checks(api_key, mixed_png, mixed_expected, english_png, english_expected, health)
    )

    print("=== 6. Live external tunnel ===")
    tunnel_results = check_tunnel(api_key, tunnel_url, english_png)

    print("=== 5. Memory & unload ===")
    unload_results = check_unload()

    print("=== 7. Log review ===")
    check_logs()

    summary = {
        "tunnel_url": tunnel_url,
        "health": health,
        "hi_latency_ms": async_results.get("hi_latency_ms"),
        "en_latency_ms": async_results.get("en_latency_ms"),
        "loaded_before_unload": unload_results.get("loaded_before"),
        "rss_before_mb": unload_results.get("rss_before_mb"),
        "rss_after_mb": unload_results.get("rss_after_mb"),
        "concurrent": async_results.get("concurrent"),
        "tunnel_health": tunnel_results.get("tunnel_health"),
        "tunnel_ocr": tunnel_results.get("tunnel_ocr"),
    }
    (LOGS_DIR / "test_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    failed = [r for r in RESULTS if not r[1]]
    print(f"\n=== SUMMARY: {len(RESULTS) - len(failed)}/{len(RESULTS)} passed ===")
    if failed:
        for name, _, detail in failed:
            print(f"FAILED: {name} — {detail}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
