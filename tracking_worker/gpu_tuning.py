"""GPU worker tuning decisions (plan 06 §4.2, §4.4).

Pure functions, no torch import, so the rules are unit-testable without a GPU.
Every knob is an environment setting with an ``auto`` default.
"""

from __future__ import annotations

import queue
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable

# Rough size of SAM 2's mask memory for one object on one frame (1024x1024 features).
PER_OBJECT_FRAME_BYTES = 10 * 1024 * 1024
# Keep state on the GPU only while it would use less than this share of free VRAM.
STATE_BUDGET_SHARE = 0.5


def autocast_dtype(capability: tuple[int, int] | None, setting: str = "auto") -> str:
    """``bf16``, ``fp16`` or ``fp32`` for the given compute capability.

    ``auto``: bf16 from Ampere (8.0) up, fp16 on Turing/Volta (7.x, no fast bf16),
    fp32 without a GPU.
    """
    setting = (setting or "auto").lower()
    if setting in ("bf16", "fp16", "fp32"):
        return setting
    if setting != "auto":
        raise ValueError(f"SAM2_AUTOCAST_DTYPE must be auto, bf16, fp16 or fp32, got {setting!r}")
    if capability is None:
        return "fp32"
    return "bf16" if capability[0] >= 8 else "fp16"


def tf32_enabled(capability: tuple[int, int] | None) -> bool:
    """TF32 matmuls are a free speed-up on Ampere and newer."""
    return capability is not None and capability[0] >= 8


def offload_state(setting: str, free_vram_bytes: int | None, objects: int, chunk_frames: int) -> bool:
    """Whether to keep SAM 2's per-object memory bank on the CPU.

    ``true``/``false`` are explicit. ``auto`` offloads unless the estimated bank
    (objects x frames x ~10 MB) fits in half of the free VRAM. Without a reading
    of free VRAM it offloads (the safe choice).
    """
    setting = (setting or "auto").lower()
    if setting in ("true", "1", "yes", "on"):
        return True
    if setting in ("false", "0", "no", "off"):
        return False
    if setting != "auto":
        raise ValueError(f"offload setting must be auto, true or false, got {setting!r}")
    if not free_vram_bytes:
        return True
    estimate = max(1, objects) * max(1, chunk_frames) * PER_OBJECT_FRAME_BYTES
    return estimate > free_vram_bytes * STATE_BUDGET_SHARE


# Frames per chunk by GPU memory class when SAM2_TRACKING_CHUNK_SIZE is not set.
def default_chunk_frames(total_vram_bytes: int | None) -> int:
    if not total_vram_bytes:
        return 240
    gib = total_vram_bytes / 1024**3
    if gib <= 17:
        return 240
    if gib <= 40:
        return 360
    return 1000


def chunk_frames(configured: int | None, total_vram_bytes: int | None, frame_bytes: int, ram_budget_bytes: int) -> int:
    """How many frames to track per chunk.

    ``configured`` (SAM2_TRACKING_CHUNK_SIZE) wins when set, otherwise the GPU
    memory class decides. Either way the chunk is cut down so its decoded frames
    (``frame_bytes`` each) stay inside ``ram_budget_bytes``: host memory then
    depends on the budget, not on the video length or resolution.
    """
    wanted = configured if configured else default_chunk_frames(total_vram_bytes)
    fit = ram_budget_bytes // max(1, frame_bytes)
    return max(8, min(wanted, fit))


def boundary_prompt_mode(setting: str) -> str:
    """How an object is carried into the next chunk: ``mask`` (its last mask) or ``box``."""
    setting = (setting or "mask").lower()
    if setting not in ("mask", "box"):
        raise ValueError(f"SAM2_BOUNDARY_PROMPT must be mask or box, got {setting!r}")
    return setting


class WriterPool:
    """Runs output writes (mask PNGs, previews, labels) off the GPU loop.

    Bounded: ``submit`` blocks once ``max_pending`` writes are waiting, so memory
    stays flat. The first write error is kept and raised by :meth:`drain`.
    """

    def __init__(self, threads: int = 4, max_pending: int = 64) -> None:
        self._pool = ThreadPoolExecutor(max_workers=max(1, threads), thread_name_prefix="writer")
        self._slots = threading.BoundedSemaphore(max(1, max_pending))
        self._futures: queue.SimpleQueue[Future] = queue.SimpleQueue()
        self._error: BaseException | None = None

    def submit(self, fn: Callable, *args, **kwargs) -> None:
        self._slots.acquire()
        try:
            future = self._pool.submit(fn, *args, **kwargs)
        except BaseException:
            self._slots.release()
            raise
        future.add_done_callback(self._done)
        self._futures.put(future)

    def _done(self, future: Future) -> None:
        self._slots.release()
        error = future.exception()
        if error is not None and self._error is None:
            self._error = error

    def drain(self) -> None:
        """Wait for every submitted write; raise the first failure."""
        while True:
            try:
                future = self._futures.get_nowait()
            except queue.Empty:
                break
            future.exception()  # waits for the write; failures are kept by _done
        if self._error is not None:
            raise self._error

    def close(self) -> None:
        try:
            self.drain()
        finally:
            self._pool.shutdown(wait=True)
