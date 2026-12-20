"""Unit tests for SingleWorkerEngineManager (warm hours, zero startup imports, canonical names)."""

from __future__ import annotations

import sys
import unittest
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ocr_router.engines.registry import SingleWorkerEngineManager  # noqa: E402


class TestEngineRegistry(unittest.TestCase):
    def setUp(self) -> None:
        self.mgr = SingleWorkerEngineManager(
            models_dir=Path("/tmp/nonexistent-models"),
            warm_start_hour=10,
            warm_end_hour=20,
            offhours_idle_unload_sec=1800,
            warm_tz="Asia/Kolkata",
        )

    def test_zero_heavy_imports_at_startup(self) -> None:
        for mod in ("indra_ocr", "rapidocr", "onnxruntime", "cv2"):
            self.assertNotIn(mod, sys.modules, f"{mod} must not be imported in gateway process")

    def test_warm_hours_ist_schedule(self) -> None:
        ist = ZoneInfo("Asia/Kolkata")
        self.assertFalse(self.mgr.is_warm_hours(datetime(2026, 12, 20, 9, 59, tzinfo=ist)))
        self.assertTrue(self.mgr.is_warm_hours(datetime(2026, 12, 20, 10, 0, tzinfo=ist)))
        self.assertTrue(self.mgr.is_warm_hours(datetime(2026, 12, 20, 15, 30, tzinfo=ist)))
        self.assertTrue(self.mgr.is_warm_hours(datetime(2026, 12, 20, 19, 59, tzinfo=ist)))
        self.assertFalse(self.mgr.is_warm_hours(datetime(2026, 12, 20, 20, 0, tzinfo=ist)))
        self.assertFalse(self.mgr.is_warm_hours(datetime(2026, 12, 20, 23, 30, tzinfo=ist)))
        self.assertFalse(self.mgr.is_warm_hours(datetime(2026, 12, 20, 3, 0, tzinfo=ist)))

    def test_canonical_engine_names(self) -> None:
        self.assertEqual(self.mgr._canonical("indra"), "indra")
        self.assertEqual(self.mgr._canonical("indra_ocr"), "indra")
        self.assertEqual(self.mgr._canonical("local_en"), "local_en")
        self.assertEqual(self.mgr._canonical("en"), "local_en")
        self.assertEqual(self.mgr._canonical("ppocr_v5_en"), "local_en")
        self.assertEqual(self.mgr._canonical("local"), "local")
        self.assertEqual(self.mgr._canonical("hi"), "local")
        self.assertEqual(self.mgr.loaded_names(), [])
        self.assertEqual(self.mgr.offhours_idle_unload_sec, 1800)


if __name__ == "__main__":
    unittest.main()
