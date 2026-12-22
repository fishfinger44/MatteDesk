# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""engine/proxy_background.py - a plate's missing proxies rendered in the background (user request 2026-12-15).

A new project shows its first frame at once (GET /api/frame renders a missing proxy on demand), the user names the object
and SAM 3.1 runs on that frame; only then the rest of the proxies are rendered here. This is NOT a job of engine/jobs:
it locks nothing, and no new frame starts while a job runs. Another project / plate = the run ends by itself.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, Iterable, Optional


class ProxyBackground:
    """One run at a time; a new `start` replaces the previous run."""

    def __init__(self, poll_s: float = 0.25):
        self._lock = threading.Lock()
        self._run: Optional[Dict[str, Any]] = None
        self._poll_s = poll_s

    def start(self, plate: str, frames: Iterable[int], render: Callable[[int], Any], valid: Callable[[], bool],
              busy: Callable[[], bool], workers: int = 2) -> Dict[str, Any]:
        """render(frame) makes one proxy (a cached one returns at once); valid() False = project / plate changed, the run
        ends; busy() True = a job runs, the next frames wait."""
        todo = list(frames)
        run: Dict[str, Any] = {"plate": plate, "done": 0, "total": len(todo), "failed": 0, "state": "running",
                               "waiting": False, "stop": threading.Event(), "started": time.time()}
        with self._lock:
            if self._run:
                self._run["stop"].set()
            self._run = run
        run["thread"] = threading.Thread(target=self._work, args=(run, todo, render, valid, busy, max(1, workers)),
                                         daemon=True, name=f"proxy-{plate}")
        run["thread"].start()
        return self.snapshot() or {}

    def _work(self, run, todo, render, valid, busy, workers) -> None:
        it = iter(todo)
        lock = threading.Lock()

        def loop():
            while True:
                while busy() and not run["stop"].is_set():
                    run["waiting"] = True
                    run["stop"].wait(self._poll_s)
                run["waiting"] = False
                if run["stop"].is_set():
                    return
                if not valid():
                    run["stop"].set()
                    return
                with lock:
                    f = next(it, None)
                if f is None:
                    return
                ok = True
                try:
                    ok = render(f) is not None
                except Exception:   # one unreadable frame never ends the run (the view shows its error)
                    ok = False
                with lock:
                    run["done"] += 1
                    run["failed"] += 0 if ok else 1

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for fut in [pool.submit(loop) for _ in range(workers)]:
                fut.exception()
        run["state"] = "stopped" if run["stop"].is_set() else "done"

    def stop(self) -> None:
        with self._lock:
            if self._run:
                self._run["stop"].set()

    def join(self, timeout: Optional[float] = None) -> None:
        run = self._run
        if run:
            run["thread"].join(timeout)

    def snapshot(self) -> Optional[Dict[str, Any]]:
        """The running pass for the status bar (GET /api/jobs -> proxy); None = nothing running."""
        run = self._run
        if not run or run["state"] != "running" or run["stop"].is_set():
            return None
        return {k: run[k] for k in ("plate", "done", "total", "failed", "waiting")} | {
            "elapsed_s": round(time.time() - run["started"], 1)}


PROXY_BG = ProxyBackground()
