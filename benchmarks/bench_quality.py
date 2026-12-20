#!/usr/bin/env python3
"""Extra quality/performance benchmark against the running local server."""

from __future__ import annotations

import io
import json
import statistics
import time
from pathlib import Path

import httpx
from PIL import Image, ImageDraw, ImageFilter, ImageFont

BASE = Path(__file__).resolve().parent
MODELS = BASE / "models"
URL = "http://127.0.0.1:8787"
LATIN = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
DEVA = str(MODELS / "NotoSansDevanagari.ttf")


def key() -> str:
    for line in (BASE / ".env").read_text().splitlines():
        if line.startswith("OCR_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError("no key")


def make(lines: list[tuple[str, str, int]], size=(1200, 360)) -> bytes:
    img = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(img)
    y = 30
    for text, font_path, px in lines:
        d.text((35, y), text, fill="black", font=ImageFont.truetype(font_path, px))
        y += px + 24
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def ocr(client: httpx.Client, png: bytes, engine: str, xerox: bool = False) -> dict:
    t0 = time.perf_counter()
    r = client.post(
        f"{URL}/ocr",
        headers={"X-API-Key": key()},
        files={"file": ("bench.png", png, "image/png")},
        data={"engine": engine, "xerox_clean": str(xerox).lower()},
        timeout=120,
    )
    wall = (time.perf_counter() - t0) * 1000
    body = r.json()
    body["_wall_ms"] = round(wall, 1)
    body["_http"] = r.status_code
    return body


def lev(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def similarity(expected: str, got: str) -> float:
    e = " ".join(expected.split())
    g = " ".join(got.split())
    return round(1 - lev(e, g) / max(1, len(e)), 3)


def token_recall(expected: list[str], got: str) -> float:
    return round(sum(1 for t in expected if t in got) / max(1, len(expected)), 3)


def main() -> None:
    hi_lines = [
        ("भारत सरकार", DEVA, 46),
        ("कुल राशि 1500", DEVA, 46),
        ("दिनांक 16-12-2026", DEVA, 46),
    ]
    en_lines = [
        ("TAX INVOICE", LATIN, 46),
        ("Invoice No: AB-1234", LATIN, 42),
        ("Date: 16/12/2026", LATIN, 42),
        ("Total Amount: 1500 INR", LATIN, 42),
    ]
    mixed_lines = [
        ("भारत 12345", DEVA, 46),
        ("INVOICE NO: AB-1234", LATIN, 42),
        ("कुल राशि 1500 INR", DEVA, 42),
    ]
    hi_png = make(hi_lines)
    en_png = make(en_lines)
    mixed_png = make(mixed_lines)

    # Degraded copy: slight rotation + blur + lower contrast.
    base = Image.open(io.BytesIO(en_png)).convert("RGB")
    degraded = base.rotate(2.0, expand=True, fillcolor="white")
    degraded = degraded.filter(ImageFilter.GaussianBlur(1.0))
    degraded = degraded.point(lambda p: int(150 + p * 0.4))
    b = io.BytesIO()
    degraded.save(b, format="PNG")
    degraded_png = b.getvalue()

    out: dict = {"cases": [], "timings": {}}
    with httpx.Client(timeout=120) as client:
        h0 = client.get(f"{URL}/health").json()
        out["health_before"] = h0

        # Cold first call for hi.
        cold = ocr(client, hi_png, "rapidocr_hi")
        out["timings"]["hi_cold_ms"] = cold.get("latency_ms")
        out["timings"]["hi_cold_wall_ms"] = cold.get("_wall_ms")

        # Warm repetitions.
        for engine, png in (("rapidocr_hi", hi_png), ("rapidocr_en", en_png)):
            vals = []
            last = {}
            for _ in range(6):
                r = ocr(client, png, engine)
                vals.append(r["latency_ms"])
                last = r
            out["timings"][f"{engine}_warm_ms"] = {
                "runs": vals,
                "median": statistics.median(vals),
                "mean": round(statistics.mean(vals), 1),
                "min": min(vals),
                "max": max(vals),
            }
            out["cases"].append(
                {
                    "case": f"{engine} clean synthetic",
                    "engine": last.get("engine_used"),
                    "model": last.get("model_used"),
                    "threads": last.get("threads_used"),
                    "text": last.get("text"),
                    "similarity": similarity(
                        "\n".join(
                            t for t, _, _ in (hi_lines if engine == "rapidocr_hi" else en_lines)
                        ),
                        last.get("text", ""),
                    ),
                    "token_recall": token_recall(
                        (
                            ["भारत", "1500", "16-12-2026"]
                            if engine == "rapidocr_hi"
                            else ["TAX", "INVOICE", "AB-1234", "16/12/2026", "1500"]
                        ),
                        last.get("text", ""),
                    ),
                    "lines": last.get("lines"),
                }
            )

        # Mixed image through both local engines.
        for engine in ("rapidocr_hi", "rapidocr_en"):
            r = ocr(client, mixed_png, engine)
            out["cases"].append(
                {
                    "case": f"{engine} mixed Hindi+English+digits",
                    "engine": r.get("engine_used"),
                    "model": r.get("model_used"),
                    "text": r.get("text"),
                    "similarity": similarity(
                        "भारत 12345\nINVOICE NO: AB-1234\nकुल राशि 1500 INR", r.get("text", "")
                    ),
                    "token_recall": token_recall(
                        ["भारत", "12345", "INVOICE", "AB-1234", "1500"], r.get("text", "")
                    ),
                    "lines": r.get("lines"),
                }
            )

        # xerox_clean and degraded image.
        for xerox, png, label in (
            (True, en_png, "rapidocr_en clean + xerox_clean=true"),
            (False, degraded_png, "rapidocr_en rotated 2deg + blur + low contrast"),
            (True, degraded_png, "rapidocr_en degraded + xerox_clean=true"),
        ):
            r = ocr(client, png, "rapidocr_en", xerox)
            out["cases"].append(
                {
                    "case": label,
                    "engine": r.get("engine_used"),
                    "text": r.get("text"),
                    "token_recall": token_recall(["INVOICE", "AB-1234", "1500"], r.get("text", "")),
                    "latency_ms": r.get("latency_ms"),
                    "lines": r.get("lines"),
                }
            )

        out["health_after"] = client.get(f"{URL}/health").json()

    print(json.dumps(out, indent=2, ensure_ascii=False))
    (BASE / "logs" / "quality_bench.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
