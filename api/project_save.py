# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""„Projekt → Zapisz / Zapisz jako…” (UI v4, docs/PLAN_UI_PROSTY.md p. 1 + decision 1, engine/project_save.py)

    POST /api/project/save  {}                         -> writes the open project's project.json now („Zapisz”, Ctrl+S)
                            {dry_run: true}            -> sizes of both „Zapisz jako…” variants (full / light)
                            {target, mode: full|light} -> copies <work>/matte_desk/ to <target>/matte_desk/ + a new
                                                          manifest copy in <target> (the user's manifest is never written);
                                                          a job with progress and „Przerwij”. The UI then opens <target>.

Built by `make(*, ...)` like the other api/ routers (nothing imported from app.py).
"""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel


class SaveProjectRequest(BaseModel):
    target: Optional[str] = ""
    mode: Optional[str] = "full"
    dry_run: Optional[bool] = False
    manifest_name: Optional[str] = ""   # the copy's manifest file name (shot_manifest_*.json; empty = as the original)


def make(*, when_idle, get_project, jobs):
    """Build the router. `get_project()` -> the open ShotProject or None; `jobs` = engine.jobs.JOBS.
    Returns (router, exports) – no exports."""
    router = APIRouter()

    @router.post("/api/project/save")
    @when_idle("Zapis projektu")
    def save_project(req: SaveProjectRequest):
        from engine import project_save
        from engine.jobs import JobBusy, JobCancelled
        proj = get_project()
        if proj is None:
            raise HTTPException(status_code=400, detail="Brak otwartego projektu")
        if req.dry_run:
            return {"success": True, "work_dir": str(proj.work_dir).replace("\\", "/"),
                    "manifest_name": proj.manifest_path.name, "sizes": project_save.sizes(proj.work_dir)}
        if not (req.target or "").strip():
            path = proj.save()
            return {"success": True, "saved": str(path).replace("\\", "/")}
        try:
            jid = jobs.try_start("save_project", "Zapisz jako…")
        except JobBusy as e:
            raise HTTPException(status_code=409, detail=str(e))
        jobs.bind(jid)
        try:
            proj.save()   # the copy starts from the state on disk
            res = project_save.save_as(proj.manifest_path, proj.work_dir, req.target.strip(), req.mode or "full",
                                       progress=jobs.progress, manifest_name=req.manifest_name)
        except JobCancelled:
            jobs.finish(jid, "cancelled")
            raise HTTPException(status_code=409, detail="Zapisz jako…: przerwane przez użytkownika (kopia usunięta)")
        except project_save.SaveAsError as e:
            jobs.finish(jid, "error", str(e))
            raise HTTPException(status_code=409, detail=str(e))
        except Exception as e:
            jobs.finish(jid, "error", str(e))
            raise
        finally:
            jobs.bind(None)
        jobs.finish(jid, "done")
        return {"success": True, **res}

    return router, {}
