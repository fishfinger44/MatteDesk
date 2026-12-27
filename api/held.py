# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""Held frames of the shot (engine/held.py, user 2026-12-26)

    GET  /api/project/held         groups, the switch, the running scan
    POST /api/project/held/scan    compare the frames of the beauty in the background (no job, nothing locked)
    PUT  /api/project/held         {"mode": auto | on | off} and / or {"action": join | cut | split | reset, "frame"}
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from engine import held
from engine.jobs import JOBS


class HeldRequest(BaseModel):
    mode: Optional[str] = None
    action: Optional[str] = None
    frame: int = 0


def make(*, STATE):
    router = APIRouter()

    def _open():
        proj = STATE.get("shot_project")
        if not proj:
            raise HTTPException(status_code=400, detail="Brak otwartego projektu")
        return proj, proj.effective_manifest()

    def _tag(proj, m):
        return str(proj.work_dir), held.source(proj.data, m), int(m.get("first", 1)), int(m.get("last", 1))

    def _payload(proj, m) -> Dict[str, Any]:
        return {**held.summary(proj.data, m), "scan": held.HELD_SCAN.snapshot(_tag(proj, m))}

    @router.get("/api/project/held")
    def get_held():
        """Groups [first, last] of frames with the same picture; `active` = the switch with auto resolved."""
        return _payload(*_open())

    @router.post("/api/project/held/scan")
    def scan_held(force: bool = False):
        """Not for ordinary film (mode off); starts only without a valid scan of today's beauty (force = again)."""
        from engine.qa import default_workers
        proj, m = _open()
        tag = _tag(proj, m)
        if not tag[1]:
            raise HTTPException(status_code=400, detail="Brak plate'u beauty w projekcie")

        def valid() -> bool:
            p = STATE.get("shot_project")          # the same shot opened again is another object, still this scan
            return p is not None and _tag(p, p.effective_manifest()) == tag

        def done(res):
            p = STATE["shot_project"]
            held.store_scan(p.data, res)
            p.save()
        off = held.summary(proj.data, m)["mode"] == "off"          # ordinary film: nothing is read
        if force or (not off and held.valid_scan(proj.data, m) is None):
            held.HELD_SCAN.start(tag, tag[1], tag[2], tag[3], valid, lambda: bool(JOBS.running()), done,
                                 workers=max(1, default_workers() // 3))
        return _payload(proj, m)

    @router.put("/api/project/held")
    def put_held(req: HeldRequest):
        """The switch and the user's joins / cuts; project.json only."""
        proj, m = _open()
        if req.mode is not None:
            if req.mode not in held.MODES:
                raise HTTPException(status_code=400, detail="mode = auto | on | off")
            proj.data.setdefault(held.KEY, {})["mode"] = req.mode
        if req.action is not None:
            try:
                held.edit(proj.data, m, req.action, req.frame)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
        proj.save()
        return _payload(proj, m)

    return router, {}
