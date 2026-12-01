# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""Clean-up of `<work>/matte_desk/comfy_io/` (user decision 2026-11-24).

comfy_io holds the files handed to ComfyUI for one call (SAM 3.1 `detect_*` / `track_*` frames, MatAnyone2 `ma_*`,
VideoMaMa `vmm_*`, LTX-2.5 `ltx_*`, inpainting inputs …). Every result is read back into the object folders right
after the call, so nothing in comfy_io is needed once the call is over – but nothing deleted it either: SD160_150
reached 16.9 GB in one day, SH010 29 GB.

One sweep for every module (no per-module clean-up to forget):
- `schedule(io_dir)` – after every heavy job (app.long_job): a timer `DELAY_S` later sweeps, if still idle;
- `sweep_async(io_dir)` – on project open (left-overs of a crash / an older version).
`sweep` removes only entries untouched for `MIN_AGE_S` (a call that is writing its frames right now keeps them),
and only while no job runs and nobody holds or waits for the GPU (a Comfy prompt reading its inputs).
Config `comfy_io_cleanup: false` (config.json / config.local.json) keeps the files for debugging.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Optional, Union

log = logging.getLogger(__name__)

DELAY_S = 60.0       # after a job: wait this long, then sweep (another job started meanwhile -> skipped)
MIN_AGE_S = 45.0     # an entry modified more recently than this is in use

_timers: Dict[str, threading.Timer] = {}
_lock = threading.Lock()


def enabled() -> bool:
    if os.environ.get("MD_COMFY_IO_CLEANUP") == "0":   # tests (conftest): no background timers
        return False
    try:
        from engine.config import load_config
        return bool(load_config().get("comfy_io_cleanup", True))
    except Exception:
        return True


def default_busy() -> bool:
    """A heavy job runs or someone holds / waits for the GPU."""
    try:
        from engine.jobs import JOBS
        if JOBS.running():
            return True
    except Exception:
        return True
    try:
        from engine.gpu_manager import GPU
        return GPU.held()
    except Exception:
        return True


def _newest_mtime(p: Path) -> float:
    newest = 0.0
    try:
        newest = p.lstat().st_mtime
        if p.is_dir() and not p.is_symlink():
            for root, dirs, files in os.walk(p):
                for n in dirs + files:
                    try:
                        newest = max(newest, os.lstat(os.path.join(root, n)).st_mtime)
                    except OSError:
                        pass
    except OSError:
        pass
    return newest


def sweep(io_dir: Union[str, Path], min_age_s: float = MIN_AGE_S, busy: Optional[Callable[[], bool]] = None,
          now: Optional[float] = None) -> Dict[str, int]:
    """Delete the entries of comfy_io untouched for `min_age_s`. Returns {removed, kept, freed} (bytes)."""
    from engine.deletion import remove
    d = Path(io_dir)
    out = {"removed": 0, "kept": 0, "freed": 0}
    if d.name != "comfy_io" or not d.is_dir():      # never anything else, whatever the caller passes
        return out
    busy = busy or default_busy
    now = time.time() if now is None else now
    for e in sorted(d.iterdir()):
        if busy():
            log.info("comfy_io: sprzątanie przerwane – trwa liczenie")
            break
        if now - _newest_mtime(e) < min_age_s:
            out["kept"] += 1
            continue
        try:
            out["freed"] += remove(e, inside=d)
            out["removed"] += 1
        except (OSError, ValueError) as ex:          # a file still open (Comfy on Windows) -> next sweep
            log.warning("comfy_io: nie usunięto %s: %s", e.name, ex)
            out["kept"] += 1
    if out["removed"]:
        from engine.deletion import human
        log.info("comfy_io: usunięto %d plików tymczasowych Comfy (%s)", out["removed"], human(out["freed"]))
    return out


def _run(io_dir: str) -> None:
    with _lock:
        _timers.pop(io_dir, None)
    if not enabled():
        return
    try:
        sweep(io_dir)
    except Exception as ex:  # pragma: no cover - clean-up must never break anything
        log.warning("comfy_io: sprzątanie nie powiodło się: %s", ex)


def schedule(io_dir: Union[str, Path, None], delay_s: float = DELAY_S) -> None:
    """Sweep `io_dir` `delay_s` from now (a newer call for the same folder restarts the timer)."""
    if not io_dir or not enabled():
        return
    key = str(io_dir)
    with _lock:
        old = _timers.pop(key, None)
        if old:
            old.cancel()
        t = threading.Timer(delay_s, _run, args=(key,))
        t.daemon = True
        _timers[key] = t
        t.start()


def sweep_async(io_dir: Union[str, Path, None]) -> None:
    """Sweep now in a background thread (project open)."""
    if io_dir and enabled():
        threading.Thread(target=_run, args=(str(io_dir),), daemon=True, name="comfy_io-sweep").start()
