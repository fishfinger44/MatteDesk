# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""EV + gamma of the picture the user and the models see (engine/exposure.py, user decision 2026-12-21)

    GET /api/project/exposure    {"beauty": {"ev", "gamma"}, "backlit": {…}, "available", "ranges"}
    PUT /api/project/exposure    {"plate", "ev", "gamma"} → project.json only; objects computed with another value go stale
"""
from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from engine import exposure as ex


class ExposureRequest(BaseModel):
    plate: str = "beauty"
    ev: float = 0.0
    gamma: float = 1.0


def make(*, STATE, when_idle, refresh_manifest, objects):
    """Build the router. when_idle = refuse while a job runs; refresh_manifest() = STATE manifest from the project."""
    router = APIRouter()

    def _payload() -> Dict[str, Any]:
        m = STATE.get("manifest") or {}
        out: Dict[str, Any] = {g: dict(zip(("ev", "gamma"), ex.get(m, g))) for g in ("beauty", "backlit")}
        out["available"] = ex.source_ok((m.get("plates") or {}).get("beauty", ""), m.get("colorspace", "ACES2065-1"))
        out["ranges"] = {"ev": list(ex.EV_RANGE), "gamma": list(ex.GAMMA_RANGE)}
        return out

    @router.get("/api/project/exposure")
    def get_exposure():
        """EV + gamma of the shot; available = the beauty is scene-linear EXR."""
        if not STATE.get("shot_project"):
            raise HTTPException(status_code=400, detail="Brak otwartego projektu")
        return _payload()

    @router.put("/api/project/exposure")
    @when_idle("Zmiana ekspozycji dla modeli")
    def put_exposure(req: ExposureRequest):
        """Stored in project.json -> plate_exposure; `stale_objects` = results computed from another picture."""
        from engine.picture import stale_objects
        proj = STATE.get("shot_project")
        if not proj:
            raise HTTPException(status_code=400, detail="Brak otwartego projektu")
        if not _payload()["available"]:
            raise HTTPException(status_code=400, detail="Ekspozycja działa tylko na plate'ach EXR (scene-linear)")
        before = ex.get(proj.data, req.plate)
        try:
            v = ex.put(proj.data, req.plate, req.ev, req.gamma)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        proj.save()
        refresh_manifest()
        return {**_payload(), "changed": v != before, "stale_objects": stale_objects(objects())}

    return router, {}
