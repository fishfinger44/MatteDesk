# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""„Rdzeń z” / „Krawędź z”: the plate the models of an object look at (engine/picture.py, user decision 2026-12-21)

    GET /api/object/{name}/picture            {"core", "edge", "core_has", "available", "plate", "group"}
    PUT /api/object/{name}/picture            {"phase": "core" | "edge", "source": "beauty" | "backlit"}
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from engine import picture as pic

VISIBLE_MIN = 0.10      # share of the outline visible on the backlit (engine/picture.outline_visible): below = a warning


class PictureRequest(BaseModel):
    phase: str
    source: str
    frame: Optional[int] = None      # the shown frame: is the object's outline there on the backlit?


def make(*, STATE, object_edit, objects, plate_size):
    """Build the router. object_edit = refuse while this object is being computed."""
    router = APIRouter()

    def _backlit() -> Optional[str]:
        """Plate key of a usable backlit (as ObjectPipeline: the aligned one first, the beauty's resolution)."""
        from engine.pipeline import aux_plate_mismatch
        plates = (STATE.get("manifest") or {}).get("plates") or {}
        key = "backlit_align" if plates.get("backlit_align") else "backlit"
        return key if plates.get(key) and not aux_plate_mismatch(plates[key], *plate_size()) else None

    def _payload(name: str) -> Dict[str, Any]:
        from engine.stages import _core_json
        store = objects()
        obj = store.get(name)
        has = _core_json(store.dir(name))
        return {"core": pic.source_of(obj, "core"), "edge": pic.source_of(obj, "edge"),
                "core_has": pic.split_tag(has.get("exposure")) if has else None,
                "plate": _backlit(), "available": _backlit() is not None, "group": obj.get("kind") == "group"}

    def _cover(name: str, frame: int) -> Optional[float]:
        """How much of the object's outline is an edge on the backlit in this frame; None = no mask to tell by."""
        from engine.pipeline import PlateCropLoader, identity_display
        m = cv2.imread(str(objects().dir(name) / "core" / f"c_{frame:04d}.png"), cv2.IMREAD_GRAYSCALE)
        if m is None or not (m > 127).any():
            return None
        try:
            img = PlateCropLoader(STATE["manifest"]["plates"][_backlit()], identity_display).read(frame)
        except (OSError, FileNotFoundError):
            return None
        s = min(1.0, 2048.0 / max(m.shape))      # the outline at this size is enough and faster
        size = (max(1, round(m.shape[1] * s)), max(1, round(m.shape[0] * s)))
        return round(pic.outline_visible(cv2.resize(m, size, interpolation=cv2.INTER_AREA) > 127,
                                         cv2.resize(np.asarray(img, np.float32), size, interpolation=cv2.INTER_AREA)), 3)

    @router.get("/api/object/{name}/picture")
    def get_picture(name: str):
        """The plate of both phases, the one the present core was made from, and whether a usable backlit is loaded."""
        return _payload(name)

    @router.put("/api/object/{name}/picture")
    @object_edit
    def put_picture(name: str, req: PictureRequest):
        """Stored in object.json; results made from the other plate become "to recompute", none is deleted. `warning` =
        the outline of the present mask is hardly visible on the backlit (the object is not on it?)."""
        if req.phase not in pic.FIELDS or req.source not in pic.SOURCES:
            raise HTTPException(status_code=400, detail="phase: core | edge, source: beauty | backlit")
        store = objects()
        obj = store.get(name)
        if req.phase == "core" and obj.get("kind") == "group":
            raise HTTPException(status_code=409, detail="Grupa nie ma własnego rdzenia – ustaw „Rdzeń z” w jej obiektach")
        if req.source == "backlit" and not _backlit():
            raise HTTPException(status_code=409, detail="Brak backlitu w projekcie (albo inna rozdzielczość niż beauty)")
        changed = pic.source_of(obj, req.phase) != req.source
        store.update(name, **{pic.FIELDS[req.phase]: req.source})
        cover = _cover(name, req.frame) if req.source == "backlit" and req.frame is not None else None
        return {**_payload(name), "changed": changed, "cover": cover,
                "warning": cover is not None and cover < VISIBLE_MIN}

    return router, {}
