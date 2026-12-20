"""Fast pre-flight image triage and preprocessing pipelines (CPU-only)."""

from __future__ import annotations

import io
from typing import Any

import numpy as np
from PIL import Image, ImageFilter, ImageOps

try:
    import cv2

    _HAS_CV2 = True
except Exception:
    cv2 = None  # type: ignore[assignment]
    _HAS_CV2 = False


def _estimate_skew_deg(gray_arr: np.ndarray) -> float:
    """Estimate small document skew angle in degrees using minAreaRect."""
    if not _HAS_CV2:
        return 0.0
    try:
        inv = 255 - gray_arr
        _, thresh = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        coords = np.column_stack(np.where(thresh > 0))
        if coords.shape[0] < 80:
            return 0.0
        # Limit points for speed on dense pages.
        if coords.shape[0] > 4000:
            step = max(1, coords.shape[0] // 4000)
            coords = coords[::step]
        rect = cv2.minAreaRect(coords[:, ::-1].astype(np.float32))
        angle = float(rect[-1])
        if angle < -45.0:
            angle += 90.0
        elif angle > 45.0:
            angle -= 90.0
        if abs(angle) < 0.8 or abs(angle) > 18.0:
            return 0.0
        return round(angle, 2)
    except Exception:
        return 0.0


def analyze_image_quality(img: Image.Image) -> dict[str, Any]:
    """Classify image quality & archetype in ~5-15 ms on a 512px grayscale copy.

    Archetypes:
      - crisp_screenshot: sharp, flat digital background, ~0 skew
      - xerox_paper: low contrast span or uneven shadowed paper background
      - blurry_photo: low Laplacian variance (out-of-focus / motion blur)
      - dense_document: high edge density / large printed document
      - photo: general camera photo
    """
    pixels = img.width * img.height
    scale = min(1.0, 512.0 / float(max(img.width, img.height, 1)))
    sw = max(16, int(round(img.width * scale)))
    sh = max(16, int(round(img.height * scale)))
    gray = img.convert("L").resize((sw, sh), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.uint8)
    arr_f = arr.astype(np.float32)

    p5, p50, p95 = [float(x) for x in np.percentile(arr_f, [5, 50, 95])]
    contrast_span = round(p95 - p5, 1)
    edge_arr = np.asarray(gray.filter(ImageFilter.FIND_EDGES), dtype=np.float32)
    edge_density = round(float((edge_arr > 40).mean()), 4)
    flat_bg_ratio = round(float((edge_arr < 8).mean()), 4)

    if _HAS_CV2:
        blur_var = round(float(cv2.Laplacian(arr, cv2.CV_64F).var()), 1)
        bg = cv2.GaussianBlur(arr_f, (51, 51), 0)
        bg_unevenness = round(float(bg.std()), 1)
    else:
        gx = np.diff(arr_f, axis=1)
        gy = np.diff(arr_f, axis=0)
        blur_var = round(float((gx.var() + gy.var()) * 4.0), 1)
        bg_unevenness = round(float(arr_f.std() * 0.5), 1)

    skew_deg = _estimate_skew_deg(arr) if flat_bg_ratio < 0.85 else 0.0

    # Archetype classification (deterministic, explainable heuristics)
    if flat_bg_ratio >= 0.72 and bg_unevenness < 28.0 and blur_var >= 180.0 and abs(skew_deg) < 1.0:
        archetype = "crisp_screenshot"
        recommended_preprocess = "none"
    elif blur_var < 95.0:
        archetype = "blurry_photo"
        recommended_preprocess = "soft"
    elif (contrast_span < 120.0 and p50 < 225.0) or bg_unevenness >= 42.0:
        archetype = "xerox_paper"
        recommended_preprocess = "xerox"
    elif edge_density >= 0.16 and pixels >= 450_000:
        archetype = "dense_document"
        recommended_preprocess = "soft" if abs(skew_deg) >= 1.2 or bg_unevenness >= 30.0 else "none"
    else:
        archetype = "photo"
        recommended_preprocess = "soft" if bg_unevenness >= 32.0 or abs(skew_deg) >= 1.2 else "none"

    return {
        "archetype": archetype,
        "recommended_preprocess": recommended_preprocess,
        "blur_var": blur_var,
        "contrast_span": contrast_span,
        "bg_unevenness": bg_unevenness,
        "flat_bg_ratio": flat_bg_ratio,
        "edge_density": edge_density,
        "skew_deg": skew_deg,
        "pixels": pixels,
    }


def deskew_image(img: Image.Image, angle_deg: float) -> Image.Image:
    """Rotate image to correct small skew angles (white background fill)."""
    if abs(angle_deg) < 0.8 or abs(angle_deg) > 18.0:
        return img
    return img.rotate(
        angle_deg,
        resample=Image.Resampling.BICUBIC,
        expand=True,
        fillcolor=(255, 255, 255),
    )


def soft_clean_pipeline(img: Image.Image, skew_deg: float = 0.0) -> Image.Image:
    """Gentle cleanup for blurry/low-light photos sent to VLMs (no binarization)."""
    out = deskew_image(img, skew_deg)
    if _HAS_CV2:
        try:
            rgb = np.asarray(out)
            lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
            l_norm = clahe.apply(l_ch)
            merged = cv2.cvtColor(cv2.merge((l_norm, a_ch, b_ch)), cv2.COLOR_LAB2RGB)
            out = Image.fromarray(merged)
        except Exception:
            out = ImageOps.autocontrast(out, cutoff=0.5)
    else:
        out = ImageOps.autocontrast(out, cutoff=0.5)
    return out.filter(ImageFilter.UnsharpMask(radius=1.0, percent=80, threshold=4))


def xerox_clean_pipeline(img: Image.Image, skew_deg: float = 0.0) -> Image.Image:
    """Shadow removal + contrast stretch + sharpen for faded xerox / newspaper scans."""
    out = deskew_image(img, skew_deg)
    gray = ImageOps.grayscale(out)
    if _HAS_CV2:
        try:
            arr = np.asarray(gray, dtype=np.float32)
            bg = cv2.GaussianBlur(arr, (0, 0), sigmaX=25, sigmaY=25)
            norm = np.clip((arr / np.maximum(bg, 1.0)) * 245.0, 0, 255).astype(np.uint8)
            gray = Image.fromarray(norm)
        except Exception:
            pass
    gray = ImageOps.autocontrast(gray, cutoff=1)
    gray = gray.filter(ImageFilter.UnsharpMask(radius=1.5, percent=150, threshold=3))
    gray = gray.point(lambda p: 255 if p >= 215 else min(254, int(p * 255 / 215)))
    return gray.convert("RGB")


def encode_image_bytes(img: Image.Image, mime_hint: str | None = None) -> tuple[bytes, str]:
    """Encode a prepared Pillow RGB image into compact bytes for cloud APIs."""
    buf = io.BytesIO()
    hint = (mime_hint or "").lower()
    if "png" in hint:
        img.save(buf, format="PNG", optimize=True)
        return buf.getvalue(), "image/png"
    img.save(buf, format="JPEG", quality=90, optimize=True)
    return buf.getvalue(), "image/jpeg"


def auto_orient_image(img: Image.Image) -> tuple[Image.Image, int]:
    """Detect 90°/270° sideways text orientation via projection variance.

    Returns (oriented_img, rotated_deg). Conservative threshold avoids false
    rotations on square icons or sparse crops.
    """
    w, h = img.size
    if min(w, h) < 120:
        return img, 0
    scale = min(1.0, 512.0 / float(max(w, h, 1)))
    sw = max(32, int(round(w * scale)))
    sh = max(32, int(round(h * scale)))
    gray = np.asarray(img.convert("L").resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32)
    # Ink map (dark text on light background or vice versa via high-pass deviation)
    ink = np.abs(gray - float(np.median(gray)))
    ink = (ink > max(18.0, float(ink.std()) * 0.9)).astype(np.float32)
    if float(ink.mean()) < 0.015:
        return img, 0

    row_profile = ink.mean(axis=1)
    col_profile = ink.mean(axis=0)
    horiz_score = float(np.var(row_profile))
    vert_score = float(np.var(col_profile))

    # Horizontal text lines produce strong variance across rows (horiz_score).
    # Sideways text produces strong variance across columns (vert_score).
    if vert_score > horiz_score * 2.2 and vert_score > 0.002:
        # Rotate 90° clockwise (270° CCW) to bring vertical lines horizontal
        return img.rotate(-90, expand=True), 90
    return img, 0


def parse_ignore_regions(raw: Any) -> list[list[float]]:
    """Parse ignore_regions as list of [ymin, xmin, ymax, xmax] normalized boxes."""
    if not raw:
        return []
    val = raw
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return []
        import json
        try:
            val = json.loads(s)
        except Exception:
            return []
    if not isinstance(val, list):
        return []
    out: list[list[float]] = []
    for item in val[:32]:
        if isinstance(item, (list, tuple)) and len(item) == 4:
            try:
                coords = [float(v) for v in item]
            except (TypeError, ValueError):
                continue
            # Support both 0..1 and 0..1000 normalized ranges
            if max(coords) <= 1.0 and min(coords) >= 0.0:
                coords = [c * 1000.0 for c in coords]
            ymin, xmin, ymax, xmax = [max(0.0, min(1000.0, c)) for c in coords]
            if ymax > ymin and xmax > xmin:
                out.append([ymin, xmin, ymax, xmax])
    return out


def apply_ignore_regions(
    img: Image.Image, regions: list[list[float]]
) -> tuple[Image.Image, int]:
    """Paint solid white masks over normalized [ymin, xmin, ymax, xmax] regions."""
    if not regions:
        return img, 0
    from PIL import ImageDraw

    out = img.copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    applied = 0
    for ymin, xmin, ymax, xmax in regions:
        x0 = int(round((xmin / 1000.0) * w))
        y0 = int(round((ymin / 1000.0) * h))
        x1 = int(round((xmax / 1000.0) * w))
        y1 = int(round((ymax / 1000.0) * h))
        if x1 > x0 and y1 > y0:
            draw.rectangle([x0, y0, x1, y1], fill=(255, 255, 255))
            applied += 1
    return out, applied


def detect_codes(img: Image.Image) -> list[dict[str, Any]]:
    """Decode QR codes (and barcodes when OpenCV barcode module is present)."""
    if not _HAS_CV2:
        return []
    w, h = img.size
    if w < 16 or h < 16:
        return []
    rgb = np.asarray(img)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    found: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    def _norm_box(pts: Any) -> list[int] | None:
        try:
            arr = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
            if arr.shape[0] < 4:
                return None
            xs = arr[:, 0]
            ys = arr[:, 1]
            return [
                max(0, min(1000, int(round((float(ys.min()) / h) * 1000.0)))),
                max(0, min(1000, int(round((float(xs.min()) / w) * 1000.0)))),
                max(0, min(1000, int(round((float(ys.max()) / h) * 1000.0)))),
                max(0, min(1000, int(round((float(xs.max()) / w) * 1000.0)))),
            ]
        except Exception:
            return None

    # 1. QR codes via built-in OpenCV QRCodeDetector
    try:
        qr = cv2.QRCodeDetector()
        ok, decoded_list, points, _ = qr.detectAndDecodeMulti(bgr)
        if ok and decoded_list:
            for idx, val in enumerate(decoded_list):
                txt = (val or "").strip()
                if not txt:
                    continue
                key = ("qr", txt)
                if key in seen:
                    continue
                seen.add(key)
                rec: dict[str, Any] = {"type": "qr", "value": txt}
                if points is not None and idx < len(points):
                    box = _norm_box(points[idx])
                    if box:
                        rec["box"] = box
                found.append(rec)
    except Exception:
        pass

    # 2. Barcodes (if cv2.barcode.BarcodeDetector is compiled in)
    try:
        barcode_cls = getattr(getattr(cv2, "barcode", None), "BarcodeDetector", None)
        if barcode_cls is not None:
            bd = barcode_cls()
            ok, decoded_list, decoded_types, points = bd.detectAndDecodeWithType(bgr)
            if ok and decoded_list:
                for idx, val in enumerate(decoded_list):
                    txt = (val or "").strip()
                    if not txt:
                        continue
                    btype = (
                        str(decoded_types[idx]).lower()
                        if decoded_types and idx < len(decoded_types) and decoded_types[idx]
                        else "barcode"
                    )
                    key = (btype, txt)
                    if key in seen:
                        continue
                    seen.add(key)
                    rec = {"type": btype, "value": txt}
                    if points is not None and idx < len(points):
                        box = _norm_box(points[idx])
                        if box:
                            rec["box"] = box
                    found.append(rec)
    except Exception:
        pass

    return found
