#!/usr/bin/env python3
"""Hindi accuracy variants: size, width, xerox_clean, per-line crops."""

import io
import json
from pathlib import Path

import httpx
from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parent
DEVA = str(BASE / "models" / "NotoSansDevanagari.ttf")
URL = "http://127.0.0.1:8787"
LINES = ["भारत सरकार", "कुल राशि 1500", "दिनांक 16-12-2026"]


def api_key() -> str:
    for line in (BASE / ".env").read_text().splitlines():
        if line.startswith("OCR_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError


def png(lines: list[str], px: int, width: int) -> bytes:
    img = Image.new("RGB", (width, len(lines) * (px + 26) + 40), "white")
    d = ImageDraw.Draw(img)
    y = 20
    for line in lines:
        d.text((30, y), line, fill="black", font=ImageFont.truetype(DEVA, px))
        y += px + 26
    b = io.BytesIO()
    img.save(b, format="PNG")
    return b.getvalue()


def run(client: httpx.Client, label: str, data: bytes, xerox: bool) -> dict:
    r = client.post(
        f"{URL}/ocr",
        headers={"X-API-Key": api_key()},
        files={"file": ("hi.png", data, "image/png")},
        data={"engine": "rapidocr_hi", "xerox_clean": str(xerox).lower()},
    )
    body = r.json()
    return {
        "case": label,
        "xerox": xerox,
        "text": body.get("text"),
        "latency_ms": body.get("latency_ms"),
        "lines": [ln["text"] for ln in body.get("lines", [])],
    }


with httpx.Client(timeout=120) as c:
    cases = []
    for px, width in ((46, 700), (46, 1200), (64, 1200), (64, 700), (80, 1600)):
        cases.append(run(c, f"font={px}px width={width}", png(LINES, px, width), False))
    cases.append(run(c, "font=46px width=1200 xerox", png(LINES, 46, 1200), True))
    cases.append(run(c, "font=64px width=1200 xerox", png(LINES, 64, 1200), True))
    for line in LINES:
        cases.append(run(c, f"single-line crop {line!r}", png([line], 46, 800), False))
    print(json.dumps(cases, indent=2, ensure_ascii=False))
