"""Isolated single-worker local OCR engines (Indra default + lazy PaddleOCR)."""

from ocr_router.engines.registry import SingleWorkerEngineManager

__all__ = ["SingleWorkerEngineManager"]
