#!/usr/bin/env python3
"""Download and SHA256-verify PP-OCRv5 EN + Devanagari ONNX models and dicts."""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

BASE = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0"

FILES = [
    (
        "det_ch_PP-OCRv5_mobile.onnx",
        f"{BASE}/onnx/PP-OCRv5/det/ch_PP-OCRv5_det_mobile.onnx",
        "4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae",
    ),
    (
        "cls_mobile.onnx",
        f"{BASE}/onnx/PP-OCRv4/cls/ch_ppocr_mobile_v2.0_cls_mobile.onnx",
        "e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c",
    ),
    (
        "rec_en_v5_mobile.onnx",
        f"{BASE}/onnx/PP-OCRv5/rec/en_PP-OCRv5_rec_mobile.onnx",
        "c3461add59bb4323ecba96a492ab75e06dda42467c9e3d0c18db5d1d21924be8",
    ),
    (
        "en_v5_dict.txt",
        f"{BASE}/paddle/PP-OCRv5/rec/en_PP-OCRv5_rec_mobile/ppocrv5_en_dict.txt",
        None,
    ),
    (
        "rec_devanagari_v5_mobile.onnx",
        f"{BASE}/onnx/PP-OCRv5/rec/devanagari_PP-OCRv5_rec_mobile.onnx",
        "d6f0a906580e3fa6b324a318718f1f31f268b6ea8ef985f91c2012a37f52c91e",
    ),
    (
        "ppocrv5_devanagari_dict.txt",
        f"{BASE}/paddle/PP-OCRv5/rec/devanagari_PP-OCRv5_rec_mobile/ppocrv5_devanagari_dict.txt",
        None,
    ),
]


def main() -> int:
    out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "models")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, url, expected_sha in FILES:
        dest = out_dir / name
        if dest.is_file() and expected_sha:
            if hashlib.sha256(dest.read_bytes()).hexdigest() == expected_sha:
                print(f"Already verified {name}")
                continue
        data = urllib.request.urlopen(url, timeout=120).read()
        if expected_sha and hashlib.sha256(data).hexdigest() != expected_sha:
            raise RuntimeError(f"SHA256 mismatch for {name}")
        dest.write_bytes(data)
        print(f"Cached {name} ({len(data)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
