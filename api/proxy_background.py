# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""POST /api/project/proxy_background – the missing proxies of a plate in the background (engine/proxy_background.py):
no job, nothing locked, waits while a job runs. Progress: GET /api/jobs -> `proxy`."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException

from engine.exposure import get as get_exposure
from engine.jobs import JOBS
from engine.proxy_background import PROXY_BG


def make(*, STATE, fresh_proxy):
    """Build the router. fresh_proxy(work_dir, manifest, plate, frame) = the on-demand proxy of the view (one path)."""
    router = APIRouter()

    def _now(plate: str):
        m = STATE.get("manifest") or {}
        return str(STATE.get("work_dir") or ""), (m.get("plates") or {}).get(plate), get_exposure(m, plate)   # another EV = another run

    @router.post("/api/project/proxy_background")
    def proxy_background(plate: str = "beauty", frame: Optional[int] = None):
        """frame = the shown one: the pass starts there and wraps round."""
        from engine.qa import default_workers
        start = _now(plate)
        if not start[0]:
            raise HTTPException(status_code=400, detail="Brak otwartego projektu")
        if not start[1]:
            raise HTTPException(status_code=400, detail=f"Brak plate'u „{plate}” w projekcie")
        manifest = dict(STATE["manifest"])
        first, last = int(manifest.get("first", 1)), int(manifest.get("last", 100))
        work = Path(start[0])
        frames = list(range(first, last + 1))
        if frame is not None:
            frames = [f for f in frames if f >= frame] + [f for f in frames if f < frame]
        run = PROXY_BG.start(plate, frames, lambda f: fresh_proxy(work, manifest, plate, f),
                             valid=lambda: _now(plate) == start, busy=lambda: bool(JOBS.running()),
                             workers=max(1, default_workers() // 2))
        return {"success": True, "proxy": run or None}

    return router, {}
