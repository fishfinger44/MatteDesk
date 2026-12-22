# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""Jammed-card watchdog for a Comfy prompt (user request 2026-12-14).

SH180 monster: MatAnyone2 on a 2064 px crop filled the 24 GB card and stood still for 45 min – nvidia-smi showed
"100 %" GPU but 0 % memory load and ~105 W (a computing RTX 4090 draws 300-450 W, memory load 30-80 %); the spill
counter stayed near 0, Comfy's /interrupt never reached the node (it checks between frames, the frame never ended).

`watching()` (used around the MatAnyone2 prompts in engine/refine.py) makes comfy_client's wait loop call `check()`:
the card is nearly full (>= FULL_FRAC) AND its memory controller is idle (<= MEM_LOAD_MAX %) for STALL_S in a row ->
the message; the loop then removes / interrupts our prompt and fails the pass with kind "gpu_stall" (the error names
a lower MatAnyone2 scale – refine.comfy_failure_hint). nvidia-smi only; without it (or MD_GPU_STALL=0) nothing happens.
"""
from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import threading
import time
from typing import Any, Callable, Iterator, Optional, Tuple

STALL_S = 120.0       # jammed this long -> give up
EVERY_S = 5.0         # nvidia-smi at most this often
FULL_FRAC = 0.95      # memory used / total
MEM_LOAD_MAX = 2.0    # % memory controller load ("utilization.memory")

MESSAGE = ("karta zapchana: pamięć GPU pełna, a model od {m:.0f} min nic nie liczy (0 % obciążenia pamięci) – przerwane. "
           "Zrestartuj ComfyUI (zablokowany węzeł nie reaguje na przerwanie)")

_local = threading.local()


def read_nvsmi(run: Optional[Callable[..., Any]] = None) -> Optional[Tuple[float, float, float]]:
    """(memory load %, used MB, total MB) of GPU 0; None without nvidia-smi."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = (run or subprocess.run)([exe, "--query-gpu=utilization.memory,memory.used,memory.total",
                                       "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2.0)
        if getattr(out, "returncode", 1) != 0:
            return None
        p = [float(x) for x in (out.stdout or "").strip().splitlines()[0].split(",")]
        return p[0], p[1], p[2]
    except Exception:
        return None


class StallWatch:
    def __init__(self, read: Callable[[], Optional[Tuple[float, float, float]]] = read_nvsmi,
                 clock: Callable[[], float] = time.monotonic, stall_s: float = STALL_S, every_s: float = EVERY_S):
        self.read, self.clock, self.stall_s, self.every_s = read, clock, stall_s, every_s
        self.since: Optional[float] = None
        self.last: Optional[float] = None

    def jammed(self, sample: Optional[Tuple[float, float, float]]) -> bool:
        if not sample:
            return False
        load, used, total = sample
        return total > 0 and used / total >= FULL_FRAC and load <= MEM_LOAD_MAX

    def check(self) -> Optional[str]:
        """None while fine; the message once the card has been jammed for stall_s."""
        now = self.clock()
        if self.last is not None and now - self.last < self.every_s:
            return None
        self.last = now
        if not self.jammed(self.read()):
            self.since = None
            return None
        self.since = now if self.since is None else self.since
        if now - self.since >= self.stall_s:
            return MESSAGE.format(m=(now - self.since) / 60)
        return None


def enabled() -> bool:
    return os.environ.get("MD_GPU_STALL") != "0"


@contextlib.contextmanager
def watching(factory: Callable[[], StallWatch] = StallWatch) -> Iterator[Optional[StallWatch]]:
    """Comfy prompts waited for inside the block (this thread) get the watchdog."""
    prev = getattr(_local, "watch", None)
    _local.watch = factory() if enabled() else None
    try:
        yield _local.watch
    finally:
        _local.watch = prev


def current() -> Optional[StallWatch]:
    return getattr(_local, "watch", None)
