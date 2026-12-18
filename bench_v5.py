#!/usr/bin/env python3
"""Compare PP-OCRv5 Devanagari rec against the deployed v4 rec, same det/cls."""

import io
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rapidocr import RapidOCR

BASE = Path(__file__).resolve().parent
MODELS = BASE / "models"
DEVA = str(MODELS / "NotoSansDevanagari.ttf")
LATIN = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
LINES = ["भारत सरकार", "कुल राशि 1500", "दिनांक 16-12-2026"]
MIXED = ["भारत 12345", "INVOICE NO: AB-1234", "कुल राशि 1500 INR"]
ENGLISH = ["TAX INVOICE", "Invoice No: AB-1234", "Date: 16/12/2026", "Total Amount: 1500 INR"]


def png(lines: list[str], px: int, width: int, font: str | None = None) -> bytes:
    img = Image.new("RGB", (width, len(lines) * (px + 26) + 40), "white")
    d = ImageDraw.Draw(img)
    y = 20
    for line in lines:
        f = ImageFont.truetype(
            font or (DEVA if any("\u0900" <= ch <= "\u097f" for ch in line) else LATIN), px
        )
        d.text((30, y), line, fill="black", font=f)
        y += px + 26
    b = io.BytesIO()
    img.save(b, format="PNG")
    return b.getvalue()


params = {
    "Global.model_root_dir": str(MODELS),
    "Global.log_level": "warning",
    "Global.max_side_len": 2400,
    "Det.model_path": str(MODELS / "det_ch_PP-OCRv5_mobile.onnx"),
    "Det.limit_type": "max",
    "Det.limit_side_len": 736,
    "Cls.model_path": str(MODELS / "cls_mobile.onnx"),
    "Rec.model_path": str(MODELS / "rec_devanagari_v5_mobile.onnx"),
    "Rec.rec_keys_path": str(MODELS / "ppocrv5_devanagari_dict.txt"),
    "Rec.rec_batch_num": 1,
    "EngineConfig.onnxruntime.intra_op_num_threads": 2,
    "EngineConfig.onnxruntime.inter_op_num_threads": 1,
    "EngineConfig.onnxruntime.enable_cpu_mem_arena": False,
    "EngineConfig.onnxruntime.use_cuda": False,
}
t0 = time.perf_counter()
engine = RapidOCR(params=params)
print(json.dumps({"load_s": round(time.perf_counter() - t0, 3)}))

out = []
for label, lines, px, width in (
    ("46px/1200", LINES, 46, 1200),
    ("64px/1200", LINES, 64, 1200),
    ("single भारत सरकार", ["भारत सरकार"], 46, 800),
    ("single कुल राशि 1500", ["कुल राशि 1500"], 46, 800),
    ("single दिनांक 16-12-2026", ["दिनांक 16-12-2026"], 46, 800),
    ("mixed हिन्दी+English+digits 46px/1200", MIXED, 46, 1200),
    ("English receipt 46px/1200", ENGLISH, 46, 1200),
):
    arr = np.asarray(Image.open(io.BytesIO(png(lines, px, width))).convert("RGB"))
    t = time.perf_counter()
    res = engine(arr)
    dt = int((time.perf_counter() - t) * 1000)
    out.append({"case": label, "text": "\n".join(res.txts or ()), "latency_ms": dt})
print(json.dumps(out, indent=2, ensure_ascii=False))
