# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""Scan / recover a moved MatteDesk work folder (user decision 2026-11-24, engine/project_scan.py)

    POST /api/project/scan     {dir_path}          -> what MatteDesk data is there (objects, computed stages,
                                                      beauty candidates); never writes
    POST /api/project/recover  {dir_path, beauty}  -> creates the missing shot manifest + repoints the tool's
                                                      files; the UI then opens the folder via open_or_create

Built by `make(*, ...)` like the other api/ routers (nothing imported from app.py).
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel


class ScanRequest(BaseModel):
    dir_path: str


class RecoverRequest(BaseModel):
    dir_path: str
    beauty: str = ""


def make(*, when_idle):
    """Build the router. Returns (router, exports) – no exports."""
    router = APIRouter()

    @router.post("/api/project/scan")
    def scan_project(req: ScanRequest):
        from engine.project_scan import scan
        return scan(req.dir_path)

    @router.post("/api/project/recover")
    @when_idle("Odtworzenie manifestu ujęcia")
    def recover_project(req: RecoverRequest):
        from engine.project_scan import RecoverError, recover
        try:
            return recover(req.dir_path, req.beauty)
        except (RecoverError, FileExistsError) as e:
            raise HTTPException(status_code=409, detail=str(e))

    return router, {}
