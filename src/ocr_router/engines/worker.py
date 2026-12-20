"""Isolated 1-CPU local OCR worker subprocess (newline-delimited JSON stdio).

Run strictly as a single child process managed by SingleWorkerEngineManager so
stopping/swapping the worker lets the OS kernel reclaim 100% of engine RSS.
Supported engine arguments: ``indra`` | ``local_en`` | ``local``.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

# Hard-pin single-thread execution before importing numpy/onnxruntime/cv2/indra.
for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "ORT_INTRA_OP_NUM_THREADS",
    "ORT_INTER_OP_NUM_THREADS",
):
    os.environ[_var] = "1"


def _setup_protocol_stream():
    """Reserve the original stdout fd for JSON framing; redirect fd 1 -> stderr."""
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    return os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)


_PROTO_OUT = _setup_protocol_stream()


def _emit(obj: dict[str, Any]) -> None:
    _PROTO_OUT.write(json.dumps(obj, ensure_ascii=False) + "\n")
    _PROTO_OUT.flush()


class _IndraAdapter:
    def __init__(self, variant: str = "default") -> None:
        import indra_ocr

        self.engine_used = "indra"
        self.model_used = f"indra_ocr_{getattr(indra_ocr, '__version__', 'latest')}"
        self._conv = indra_ocr.load(threads=1, variant=variant)

    def run(self, image_path: str) -> tuple[str, list[dict[str, Any]]]:
        pages = list(self._conv.convert(image_path))
        texts: list[str] = []
        lines_out: list[dict[str, Any]] = []
        for pg in (p for _, p in pages):
            md = (getattr(pg, "markdown", None) or "").strip()
            if md:
                texts.append(md)
            for ln in getattr(pg, "lines", None) or ():
                ltxt = str(getattr(ln, "text", "") or "").strip()
                if not ltxt:
                    continue
                rec: dict[str, Any] = {
                    "text": ltxt,
                    "confidence": round(float(getattr(ln, "conf", 1.0) or 1.0), 4),
                }
                bbox = getattr(ln, "bbox", None)
                if bbox is not None and len(bbox) == 4:
                    rec["bbox"] = [float(v) for v in bbox]
                lines_out.append(rec)
        return "\n\n---\n\n".join(texts).strip(), lines_out


class _PaddleAdapter:
    def __init__(self, lang: str, models_dir: Path) -> None:
        import cv2

        cv2.setNumThreads(1)
        from rapidocr import RapidOCR

        self.lang = "en" if lang == "en" else "hi"
        if self.lang == "en":
            rec_model = models_dir / "rec_en_v5_mobile.onnx"
            rec_dict = models_dir / "en_v5_dict.txt"
            self.engine_used = "local_en"
            self.model_used = "ppocr_v5_en"
        else:
            rec_model = models_dir / "rec_devanagari_v5_mobile.onnx"
            rec_dict = models_dir / "ppocrv5_devanagari_dict.txt"
            self.engine_used = "local"
            self.model_used = "ppocr_v5_devanagari"
        params = {
            "Global.model_root_dir": str(models_dir),
            "Global.log_level": "warning",
            "Global.max_side_len": 2400,
            "Det.model_path": str(models_dir / "det_ch_PP-OCRv5_mobile.onnx"),
            "Det.limit_type": "max",
            "Det.limit_side_len": 736,
            "Cls.model_path": str(models_dir / "cls_mobile.onnx"),
            "Rec.model_path": str(rec_model),
            "Rec.rec_keys_path": str(rec_dict),
            "Rec.rec_batch_num": 1,
            "EngineConfig.onnxruntime.intra_op_num_threads": 1,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            "EngineConfig.onnxruntime.enable_cpu_mem_arena": False,
            "EngineConfig.onnxruntime.use_cuda": False,
        }
        self._ocr = RapidOCR(params=params)

    def run(self, image_path: str) -> tuple[str, list[dict[str, Any]]]:
        import numpy as np
        from PIL import Image, ImageOps

        img = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
        arr = np.asarray(img)
        result = self._ocr(arr)
        txts = getattr(result, "txts", None) or ()
        scores = getattr(result, "scores", None) or ()
        raw_boxes = getattr(result, "boxes", None)
        if raw_boxes is None:
            raw_boxes = ()
        lines: list[dict[str, Any]] = []
        for idx, (txt, score) in enumerate(zip(txts, scores, strict=False)):
            t = str(txt).strip()
            if not t:
                continue
            try:
                conf = round(float(score), 4)
            except (TypeError, ValueError):
                conf = 0.0
            entry: dict[str, Any] = {"text": t, "confidence": conf}
            try:
                if idx < len(raw_boxes):
                    entry["poly"] = [[float(pt[0]), float(pt[1])] for pt in raw_boxes[idx]]
            except Exception:
                pass
            lines.append(entry)
        return "\n".join(item["text"] for item in lines), lines


def _worker_rss_mb() -> float:
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("VmRSS:"):
                    return round(int(ln.split()[1]) / 1024.0, 1)
    except Exception:
        pass
    return 0.0


def main() -> int:
    engine_name = (sys.argv[1] if len(sys.argv) > 1 else "indra").strip().lower()
    models_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("models")
    indra_variant = (os.environ.get("INDRA_VARIANT") or "default").strip().lower()

    try:
        if engine_name == "indra":
            adapter: Any = _IndraAdapter(variant=indra_variant)
        elif engine_name == "local_en":
            adapter = _PaddleAdapter("en", models_dir)
        elif engine_name == "local":
            adapter = _PaddleAdapter("hi", models_dir)
        else:
            _emit({"ok": False, "error": f"Unknown worker engine: {engine_name}"})
            return 2
    except Exception as exc:
        _emit({"ok": False, "error": f"Engine '{engine_name}' init failed: {type(exc).__name__}: {exc}"})
        return 1

    _emit(
        {
            "ok": True,
            "ready": True,
            "engine_used": adapter.engine_used,
            "model_used": adapter.model_used,
            "rss_mb": _worker_rss_mb(),
        }
    )

    for raw_line in sys.stdin:
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        try:
            req = json.loads(raw_line)
        except Exception:
            _emit({"ok": False, "error": "Invalid JSON request"})
            continue
        cmd = req.get("cmd")
        if cmd == "quit":
            _emit({"ok": True, "bye": True})
            return 0
        if cmd == "ping":
            _emit({"ok": True, "pong": True, "rss_mb": _worker_rss_mb()})
            continue
        if cmd != "ocr":
            _emit({"ok": False, "error": f"Unknown cmd: {cmd}"})
            continue
        img_path = req.get("image_path")
        tmp_cleanup = False
        if not img_path or not os.path.exists(img_path):
            b64 = req.get("image_base64")
            if b64:
                import base64

                tf = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
                tf.write(base64.b64decode(b64))
                tf.close()
                img_path = tf.name
                tmp_cleanup = True
            else:
                _emit({"ok": False, "error": "Missing image_path"})
                continue
        try:
            text, lines = adapter.run(img_path)
            _emit(
                {
                    "ok": True,
                    "engine_used": adapter.engine_used,
                    "model_used": adapter.model_used,
                    "text": text,
                    "lines": lines,
                    "rss_mb": _worker_rss_mb(),
                }
            )
        except Exception as exc:
            _emit({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            if tmp_cleanup and img_path and os.path.exists(img_path):
                try:
                    os.unlink(img_path)
                except OSError:
                    pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
