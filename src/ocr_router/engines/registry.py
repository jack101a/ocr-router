"""Strict single-worker subprocess lease manager for local OCR engines.

Guarantees:
- Zero OCR model/runtime imports inside the FastAPI gateway process.
- At most ONE local OCR worker subprocess alive at any moment.
- Warm hours schedule (default 10:00–20:00 IST): keeps the active worker warm.
- Off-hours (20:00–10:00 IST): spawns on-demand and terminates after idle TTL
  (default 1800s = 30 min) so Linux reclaims 100% of worker RAM.
- Swap semantics: drains active call, stops & reaps old worker, then spawns new.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import select
import signal
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from fastapi import HTTPException
from PIL import Image

log = logging.getLogger("ocr-router.engines")


class SingleWorkerEngineManager:
    def __init__(
        self,
        *,
        models_dir: Path,
        warm_start_hour: int = 10,
        warm_end_hour: int = 20,
        offhours_idle_unload_sec: int = 1800,
        warm_tz: str = "Asia/Kolkata",
        src_dir: Path | None = None,
        ready_timeout_sec: float = 45.0,
        request_timeout_sec: float = 60.0,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.src_dir = Path(src_dir) if src_dir else Path(__file__).resolve().parents[2]
        self.warm_start_hour = max(0, min(23, int(warm_start_hour)))
        self.warm_end_hour = max(0, min(24, int(warm_end_hour)))
        self.offhours_idle_unload_sec = max(1, int(offhours_idle_unload_sec))
        self.idle_unload_sec = self.offhours_idle_unload_sec
        self.ready_timeout_sec = max(1.0, float(ready_timeout_sec))
        self.request_timeout_sec = max(1.0, float(request_timeout_sec))
        try:
            self.tz = ZoneInfo(warm_tz or "Asia/Kolkata")
        except Exception:
            self.tz = ZoneInfo("Asia/Kolkata")

        self.sem = asyncio.Semaphore(1)
        self.force_unload = asyncio.Event()
        self._proc: subprocess.Popen[str] | None = None
        self._active_name: str | None = None
        self._model_used: str | None = None
        self._last_used: float = 0.0
        self._worker_rss_mb: float = 0.0
        self._lock = asyncio.Lock()

    def is_warm_hours(self, now: datetime | None = None) -> bool:
        dt = now.astimezone(self.tz) if now else datetime.now(self.tz)
        h = dt.hour
        if self.warm_start_hour <= self.warm_end_hour:
            return self.warm_start_hour <= h < self.warm_end_hour
        # Overnight wrap (e.g. 22 -> 6)
        return h >= self.warm_start_hour or h < self.warm_end_hour

    def loaded_names(self) -> list[str]:
        if self._proc is not None and self._proc.poll() is None and self._active_name:
            return [self._active_name]
        return []

    def worker_rss_mb(self) -> float:
        return self._worker_rss_mb if self.loaded_names() else 0.0

    def _canonical(self, engine_or_lang: str) -> str:
        val = (engine_or_lang or "").strip().lower()
        if val in ("indra", "indra_ocr"):
            return "indra"
        if val in ("local_en", "en", "rapidocr_en", "ppocr_v5_en"):
            return "local_en"
        return "local"

    def _kill_worker_sync(self, reason: str) -> bool:
        proc = self._proc
        name = self._active_name
        self._proc = None
        self._active_name = None
        self._model_used = None
        self._worker_rss_mb = 0.0
        if proc is None:
            return False
        if proc.poll() is None:
            try:
                if proc.stdin:
                    proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    proc.stdin.flush()
            except Exception:
                pass
            try:
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                self._signal_group(proc, signal.SIGTERM)
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    self._signal_group(proc, signal.SIGKILL)
                    proc.wait(timeout=2.0)
        else:
            try:
                proc.wait(timeout=0.5)
            except Exception:
                pass
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if pipe:
                    pipe.close()
            except Exception:
                pass
        log.info("Stopped local worker engine=%s reason=%s", name, reason)
        return True

    @staticmethod
    def _signal_group(proc: subprocess.Popen[str], sig: int) -> None:
        try:
            os.killpg(os.getpgid(proc.pid), sig)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.send_signal(sig)
            except Exception:
                pass

    @staticmethod
    def _readline_with_timeout(proc: subprocess.Popen[str], timeout_sec: float) -> str:
        assert proc.stdout is not None
        ready, _, _ = select.select([proc.stdout], [], [], timeout_sec)
        if not ready:
            raise TimeoutError(f"Worker stdout timed out after {timeout_sec:.1f}s")
        return proc.stdout.readline().strip()

    def _spawn_worker_sync(self, name: str) -> None:
        self._kill_worker_sync(reason=f"swap_to_{name}")
        env = os.environ.copy()
        for var in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "ORT_INTRA_OP_NUM_THREADS",
            "ORT_INTER_OP_NUM_THREADS",
        ):
            env[var] = "1"
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{self.src_dir}{os.pathsep}{existing_pp}" if existing_pp else str(self.src_dir)

        cmd = [sys.executable, "-m", "ocr_router.engines.worker", name, str(self.models_dir)]
        t0 = time.monotonic()
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env=env,
            start_new_session=True,
        )
        try:
            ready_line = self._readline_with_timeout(proc, self.ready_timeout_sec)
        except TimeoutError as exc:
            self._signal_group(proc, signal.SIGKILL)
            proc.wait(timeout=2.0)
            raise RuntimeError(f"Worker '{name}' timed out during startup: {exc}") from exc
        if not ready_line:
            self._signal_group(proc, signal.SIGKILL)
            proc.wait(timeout=2.0)
            raise RuntimeError(f"Worker '{name}' exited before signaling ready")
        try:
            ready = json.loads(ready_line)
        except Exception as exc:
            self._signal_group(proc, signal.SIGKILL)
            proc.wait(timeout=2.0)
            raise RuntimeError(f"Worker '{name}' sent invalid ready message: {exc}") from exc
        if not ready.get("ok"):
            self._signal_group(proc, signal.SIGKILL)
            proc.wait(timeout=2.0)
            raise RuntimeError(ready.get("error") or f"Worker '{name}' failed to initialize")

        self._proc = proc
        self._active_name = name
        self._model_used = str(ready.get("model_used") or name)
        self._worker_rss_mb = float(ready.get("rss_mb") or 0.0)
        self._last_used = time.monotonic()
        log.info(
            "Spawned local worker engine=%s model=%s pid=%s load_s=%.2f worker_rss_mb=%.1f",
            name,
            self._model_used,
            proc.pid,
            time.monotonic() - t0,
            self._worker_rss_mb,
        )

    def _run_sync(self, name: str, img: Image.Image) -> dict[str, Any]:
        if self._proc is None or self._proc.poll() is not None or self._active_name != name:
            self._spawn_worker_sync(name)

        proc = self._proc
        assert proc is not None and proc.stdin is not None and proc.stdout is not None

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tmp_path = tf.name
        try:
            img.save(tmp_path, format="PNG")
            proc.stdin.write(json.dumps({"cmd": "ocr", "image_path": tmp_path}) + "\n")
            proc.stdin.flush()
            try:
                resp_line = self._readline_with_timeout(proc, self.request_timeout_sec)
            except TimeoutError as exc:
                self._kill_worker_sync("request_timeout")
                raise RuntimeError(f"Worker '{name}' timed out during OCR: {exc}") from exc
            if not resp_line:
                self._kill_worker_sync("worker_crashed")
                raise RuntimeError(f"Worker '{name}' died during OCR request")
            resp = json.loads(resp_line)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        if not resp.get("ok"):
            raise RuntimeError(resp.get("error") or f"Worker '{name}' returned error")

        self._last_used = time.monotonic()
        if resp.get("rss_mb"):
            self._worker_rss_mb = float(resp["rss_mb"])
        return {
            "engine_used": str(resp.get("engine_used") or name),
            "model_used": str(resp.get("model_used") or self._model_used or name),
            "key_label": "local",
            "provider": "local",
            "text": str(resp.get("text") or ""),
            "lines": list(resp.get("lines") or []),
        }

    async def run_local(self, img: Image.Image, lang_or_engine: str = "indra") -> dict[str, Any]:
        name = self._canonical(lang_or_engine)
        async with self.sem:
            async with self._lock:
                try:
                    return await asyncio.to_thread(self._run_sync, name, img)
                except HTTPException:
                    raise
                except Exception as exc:
                    raise HTTPException(
                        status_code=503,
                        detail=f"Local OCR engine ({name}) unavailable on this host: {exc}",
                    ) from exc

    def _unload_sync(self, name: str | None = None, reason: str = "idle") -> bool:
        if name is not None and self._active_name != self._canonical(name):
            return False
        return self._kill_worker_sync(reason=reason)

    def unload_all_sync(self) -> None:
        self._kill_worker_sync(reason="shutdown")

    async def monitor_loop(self) -> None:
        """Keep worker warm during warm hours (10 AM–8 PM IST); unload after idle off-hours."""
        while True:
            try:
                try:
                    await asyncio.wait_for(self.force_unload.wait(), timeout=15.0)
                except TimeoutError:
                    pass
                if self.force_unload.is_set():
                    self.force_unload.clear()
                    async with self._lock:
                        await asyncio.to_thread(self._kill_worker_sync, "force_unload")
                    continue
                if self._proc is None:
                    continue
                if self._proc.poll() is not None:
                    async with self._lock:
                        await asyncio.to_thread(self._kill_worker_sync, "exited")
                    continue
                # During warm hours (10:00–20:00 IST), keep the worker warm & online.
                if self.is_warm_hours():
                    continue
                idle_s = time.monotonic() - self._last_used
                if idle_s >= self.offhours_idle_unload_sec:
                    async with self._lock:
                        if self._proc is not None and (time.monotonic() - self._last_used) >= self.offhours_idle_unload_sec:
                            await asyncio.to_thread(self._kill_worker_sync, f"offhours_idle_{int(idle_s)}s")
            except asyncio.CancelledError:
                return
            except Exception as exc:
                log.warning("Engine monitor loop error: %s", exc)
