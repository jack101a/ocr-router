"""Spatial OCR normalization, reading-order sorting, and Indian KYC entity detectors."""

from __future__ import annotations

import json
import math
import re
from typing import Any

ENTITY_PATTERNS: list[tuple[str, re.Pattern[str], int, bool]] = [
    ("Aadhaar", re.compile(r"\b\d{4}[\s-]\d{4}[\s-]\d{4}\b"), 0, False),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), 0, False),
    ("RC", re.compile(r"\b[A-Z]{2}[\s-]?\d{1,2}[\s-]?[A-Z]{1,3}[\s-]?\d{4}\b"), 0, False),
    ("DL", re.compile(r"\b[A-Z]{2}\d{2}[\s-]?(?:19|20)\d{2}\d{7}\b"), 0, False),
    ("IFSC", re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b"), 0, False),
    ("GSTIN", re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b"), 0, False),
    ("UPI", re.compile(r"\b[A-Za-z0-9.\-_]{2,64}@[A-Za-z]{2,32}\b"), 0, False),
    ("Email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), 0, False),
    ("Phone", re.compile(r"(?:\+91[\s-]?)?\b[6-9]\d{9}\b"), 0, False),
    ("URL", re.compile(r"\bhttps?://[^\s<>()]+", re.IGNORECASE), 0, False),
    ("Amt", re.compile(r"(?:₹|Rs\.?|INR)\s*([\d,]+(?:\.\d{1,2})?)", re.IGNORECASE), 1, True),
    ("PIN", re.compile(r"\b[1-9]\d{5}\b"), 0, False),
    ("Date", re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-](?:19|20)\d{2}\b"), 0, False),
]


def _clamp_1000(val: float) -> int:
    return max(0, min(1000, int(round(val))))


def poly_to_box(
    poly: list[Any], img_w: int, img_h: int
) -> tuple[list[int], list[list[int]], float] | None:
    """Convert a 4-point polygon in pixel coords to normalized [ymin, xmin, ymax, xmax]."""
    if not poly or len(poly) < 2 or img_w <= 0 or img_h <= 0:
        return None
    pts: list[list[float]] = []
    for p in poly:
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            try:
                pts.append([float(p[0]), float(p[1])])
            except (TypeError, ValueError):
                continue
    if len(pts) < 2:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ymin = _clamp_1000((min(ys) / img_h) * 1000.0)
    xmin = _clamp_1000((min(xs) / img_w) * 1000.0)
    ymax = _clamp_1000((max(ys) / img_h) * 1000.0)
    xmax = _clamp_1000((max(xs) / img_w) * 1000.0)
    norm_poly = [[_clamp_1000((x / img_w) * 1000.0), _clamp_1000((y / img_h) * 1000.0)] for x, y in pts]
    dx = pts[1][0] - pts[0][0]
    dy = pts[1][1] - pts[0][1]
    angle = round(math.degrees(math.atan2(dy, dx)), 2) if (dx or dy) else 0.0
    return [ymin, xmin, ymax, xmax], norm_poly, angle


def normalize_lines_to_boxes(
    lines: list[dict[str, Any]], img_w: int, img_h: int
) -> list[dict[str, Any]]:
    """Normalize engine line dicts into unified [0..1000] Live Text box records."""
    out: list[dict[str, Any]] = []
    for ln in lines or []:
        text = str(ln.get("text") or "").strip()
        if not text:
            continue
        conf = float(ln.get("confidence", 1.0) or 0.0)
        box = ln.get("box")
        norm_poly = ln.get("poly_norm")
        angle = float(ln.get("angle", 0.0) or 0.0)

        if isinstance(box, (list, tuple)) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box):
            ymin, xmin, ymax, xmax = [_clamp_1000(float(v)) for v in box]
            rec: dict[str, Any] = {
                "text": text,
                "box": [ymin, xmin, ymax, xmax],
                "confidence": round(conf, 4),
            }
            if norm_poly:
                rec["poly"] = norm_poly
            if angle:
                rec["angle"] = angle
            out.append(rec)
            continue

        poly = ln.get("poly") or ln.get("bbox") or (box if isinstance(box, (list, tuple)) and box else None)
        if poly and img_w > 0 and img_h > 0:
            if (
                isinstance(poly, (list, tuple))
                and len(poly) == 4
                and isinstance(poly[0], (int, float))
            ):
                # [xmin, ymin, xmax, ymax] in pixels
                xmin_px, ymin_px, xmax_px, ymax_px = [float(v) for v in poly]
                rec = {
                    "text": text,
                    "box": [
                        _clamp_1000((ymin_px / img_h) * 1000.0),
                        _clamp_1000((xmin_px / img_w) * 1000.0),
                        _clamp_1000((ymax_px / img_h) * 1000.0),
                        _clamp_1000((xmax_px / img_w) * 1000.0),
                    ],
                    "confidence": round(conf, 4),
                }
                out.append(rec)
                continue
            conv = poly_to_box(list(poly), img_w, img_h)
            if conv:
                b, npoly, ang = conv
                rec = {
                    "text": text,
                    "box": b,
                    "poly": npoly,
                    "confidence": round(conf, 4),
                }
                if abs(ang) >= 0.5:
                    rec["angle"] = ang
                out.append(rec)
    return sort_reading_order(out)


def sort_reading_order(boxes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort normalized boxes top-to-bottom by line band, then left-to-right."""
    if len(boxes) <= 1:
        return boxes

    def _mid_y(b: dict[str, Any]) -> float:
        ymin, _, ymax, _ = b["box"]
        return (ymin + ymax) * 0.5

    def _h(b: dict[str, Any]) -> float:
        ymin, _, ymax, _ = b["box"]
        return max(8.0, float(ymax - ymin))

    ordered = sorted(boxes, key=_mid_y)
    bands: list[list[dict[str, Any]]] = []
    band_mid: list[float] = []
    band_h: list[float] = []

    for item in ordered:
        my = _mid_y(item)
        ih = _h(item)
        placed = False
        if bands and abs(my - band_mid[-1]) < max(band_h[-1], ih) * 0.55:
            bands[-1].append(item)
            n = len(bands[-1])
            band_mid[-1] = ((band_mid[-1] * (n - 1)) + my) / n
            band_h[-1] = max(band_h[-1], ih)
            placed = True
        if not placed:
            bands.append([item])
            band_mid.append(my)
            band_h.append(ih)

    result: list[dict[str, Any]] = []
    for band in bands:
        band.sort(key=lambda b: b["box"][1])
        result.extend(band)
    return result


def build_gemini_boxes_prompt(base_prompt: str) -> str:
    """Instruct Gemini to return text lines with normalized [ymin, xmin, ymax, xmax] boxes."""
    return (
        f"{base_prompt}\n\n"
        "Return ONLY valid JSON (no markdown fences) as an array of objects, one per text line in reading order:\n"
        '[{"text":"exact visible line","box_2d":[ymin,xmin,ymax,xmax]}]\n'
        "Use integer coordinates normalized to 0..1000. Preserve Hindi, English, and numbers verbatim."
    )


def parse_gemini_boxes_response(raw_text: str) -> tuple[str, list[dict[str, Any]]]:
    """Parse Gemini box_2d JSON into (plain_text, boxes[]); fallback gracefully."""
    cleaned = (raw_text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        data = json.loads(cleaned)
    except Exception:
        return raw_text.strip(), []
    if not isinstance(data, list):
        return raw_text.strip(), []
    boxes: list[dict[str, Any]] = []
    lines_txt: list[str] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        txt = str(item.get("text") or "").strip()
        if not txt:
            continue
        lines_txt.append(txt)
        coords = item.get("box_2d") or item.get("box")
        if isinstance(coords, list) and len(coords) == 4:
            try:
                ymin, xmin, ymax, xmax = [_clamp_1000(float(v)) for v in coords]
                boxes.append({"text": txt, "box": [ymin, xmin, ymax, xmax], "confidence": 1.0})
            except (TypeError, ValueError):
                continue
    return "\n".join(lines_txt), sort_reading_order(boxes)


def detect_entities(text: str, boxes: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Detect Indian KYC & action entities, anchored to bounding boxes when available."""
    src = text or ""
    entities: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    box_list = boxes or []

    for label, pattern, grp, strip_commas in ENTITY_PATTERNS:
        for match in pattern.finditer(src):
            val = (match.group(grp) if grp else match.group(0)).strip()
            if strip_commas:
                val = val.replace(",", "")
            if not val:
                continue
            # Avoid duplicate Email misclassified as UPI
            if label == "UPI" and "." in val.split("@", 1)[-1]:
                continue
            key = (label, val)
            if key in seen:
                continue
            seen.add(key)
            entry: dict[str, Any] = {"type": label, "value": val}
            for b in box_list:
                if val in (b.get("text") or "") or match.group(0).strip() in (b.get("text") or ""):
                    entry["box"] = b["box"]
                    break
            entities.append(entry)
            if len(entities) >= 24:
                return entities
    return entities


def merge_text_from_boxes(
    boxes: list[dict[str, Any]], fallback_text: str, merge_mode: str = "raw"
) -> str:
    """Reconstruct text according to merge_mode: raw | paragraph | code | singleline."""
    mode = (merge_mode or "raw").strip().lower()
    if mode == "raw":
        return fallback_text
    if mode == "singleline":
        src = (
            " ".join(b.get("text", "").strip() for b in boxes if b.get("text"))
            if boxes
            else fallback_text
        )
        return re.sub(r"\s+", " ", src or "").strip()

    if mode == "code":
        if not boxes:
            return fallback_text
        ordered = sort_reading_order(boxes)
        min_x = min(b["box"][1] for b in ordered)
        char_widths = [
            (b["box"][3] - b["box"][1]) / max(1, len(b["text"]))
            for b in ordered
            if len(b.get("text") or "") >= 4 and (b["box"][3] - b["box"][1]) > 0
        ]
        unit_w = max(4.0, float(sorted(char_widths)[len(char_widths) // 2])) if char_widths else 12.0
        lines_out: list[str] = []
        for b in ordered:
            indent = max(0, int(round((b["box"][1] - min_x) / unit_w)))
            lines_out.append((" " * min(indent, 40)) + b["text"])
        return "\n".join(lines_out)

    if mode == "paragraph":
        if not boxes:
            paras: list[str] = []
            buf: list[str] = []
            for raw_ln in (fallback_text or "").splitlines():
                ln = raw_ln.strip()
                if not ln:
                    if buf:
                        paras.append(" ".join(buf))
                        buf = []
                else:
                    buf.append(ln)
            if buf:
                paras.append(" ".join(buf))
            return "\n\n".join(paras)

        ordered = sort_reading_order(boxes)
        heights = [max(1, b["box"][2] - b["box"][0]) for b in ordered]
        med_h = float(sorted(heights)[len(heights) // 2]) if heights else 20.0
        paras = []
        cur: list[str] = []
        prev: dict[str, Any] | None = None
        for b in ordered:
            txt = b["text"].strip()
            if not txt:
                continue
            if prev is not None:
                v_gap = b["box"][0] - prev["box"][2]
                new_para = v_gap > med_h * 0.9
                if new_para and cur:
                    paras.append(" ".join(cur))
                    cur = []
            cur.append(txt)
            prev = b
        if cur:
            paras.append(" ".join(cur))
        return "\n\n".join(paras)

    return fallback_text
