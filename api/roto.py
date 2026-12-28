# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage Roto (engine/roto.py, docs/PLAN_ROTO_KRZYWE.md): a finished matte as Bezier shapes, corrected in key frames.

    GET    /api/object/{name}/roto                         state: source, settings, shapes (= layers) with their key frames
    POST   /api/object/{name}/roto/convert                 {source, run, tol, parts, fingers} - the source matte -> curves + the version (job)
    POST   /api/object/{name}/roto/save                    the version written again after corrections (job)
    PUT    /api/object/{name}/roto                         {mode: mask | curves, reach}
    PUT    /api/object/{name}/roto/shapes/{sid}            {name, on, lock, feather (+ points), soft: measured | same, widths}
    GET    /api/object/{name}/roto/curves/{frame}          the curves of a frame (engine/curves.py format)
    PUT    /api/object/{name}/roto/shapes/{sid}/keys/{frame}   {spline | off | copy_from (+ as_shape) | zero}
    DELETE /api/object/{name}/roto/shapes/{sid}/keys/{frame}
    POST   /api/object/{name}/roto/shapes/{sid}/split      {a, b, frame} - cut between two points; POST .../roto/unsplit = undo
    PUT    /api/object/{name}/roto/shapes/{sid}/spans      {frame, spline, a, b | remove | spans} - the correction of a range of frames
    POST   /api/object/{name}/roto/shapes/{sid}/points     {after, t | remove} - a point added / taken out in every frame
    POST   /api/object/{name}/roto/undo_points             {token} - Ctrl+Z of it
    POST   /api/object/{name}/roto/export                  {program: nuke | nuke_all | ae | fusion} -> {text, path}
    GET    /api/object/{name}/roto/frame/{frame}           proxy PNG of the matte with today's corrections
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

from engine import roto


class ConvertRequest(BaseModel):
    source: Optional[str] = None     # engine/roto.SOURCES; None = the last thing done
    run: Optional[str] = None        # the version for source "version"
    parts: Optional[bool] = None     # „Podziel na części ciała” (engine/roto_parts.py); None = as last time
    fingers: Optional[bool] = None   # „Palce” (engine/roto_fingers.py), with or without `parts`; None = as last time
    tol: Optional[float] = None      # how far (px) the arcs may stand from the matte's outline


class OptionsRequest(BaseModel):
    mode: Optional[str] = None
    reach: Optional[int] = None


class ShapeRequest(BaseModel):
    name: Optional[str] = None
    on: Optional[bool] = None
    lock: Optional[bool] = None
    feather: Optional[float] = None
    points: Optional[List[int]] = None                  # `feather` for these points only
    soft: Optional[str] = None                          # measured | same
    widths: Optional[List[Optional[float]]] = None      # all the points' own ones ([] = none): undo


class SplitRequest(BaseModel):
    a: int
    b: int
    frame: int


class PointsRequest(BaseModel):
    after: Optional[int] = None      # a new point after this one ...
    t: float = 0.5                   # ... at this part of its arc
    remove: Optional[int] = None     # or: this one taken out


class UndoPointsRequest(BaseModel):
    token: str


class SpanRequest(BaseModel):
    frame: Optional[int] = None      # the curve `spline` drawn in this frame changes the frames a-b (None = to the shape's end)
    spline: Optional[Dict[str, Any]] = None
    a: Optional[int] = None
    b: Optional[int] = None
    remove: Optional[int] = None     # or: this one taken away
    spans: Optional[List[Dict[str, Any]]] = None       # or: all of them as they were (undo)


class RotoExportRequest(BaseModel):
    program: str = "nuke"            # nuke (our key frames) | nuke_all (a key in every frame) | ae | fusion


class LiveRequest(BaseModel):
    sid: str
    spline: Dict[str, Any]


class RotoKeyRequest(BaseModel):
    spline: Optional[Dict[str, Any]] = None
    off: Optional[Any] = None
    copy_from: Optional[int] = None
    as_shape: bool = False
    zero: bool = False


def make(*, STATE, long_job, object_edit, objects: Callable, shot_frames: Callable, plate_size: Callable, proxy_scale: Callable,
         require_stage: Callable, pose: Callable = lambda: None):
    router = APIRouter()

    def _store(name: str):
        if not STATE.get("work_dir"):
            raise HTTPException(status_code=400, detail="Brak otwartego projektu")
        s = objects()
        if not (s.dir(name) / "object.json").exists():
            raise HTTPException(status_code=404, detail=f"nieznany obiekt / grupa: {name}")
        return s

    def _info(name: str) -> Dict[str, Any]:
        return roto.info(objects(), name, *plate_size())

    def _do(fn: Callable) -> Any:
        try:
            return fn()
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e.args[0]))
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=f"brak pliku krzywych: {e}")
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

    @router.get("/api/object/{name}/roto")
    def get_roto(name: str):
        _store(name)
        return _info(name)

    @router.post("/api/object/{name}/roto/convert")
    @long_job("Roto – zamiana na krzywe: {name}")
    def convert_roto(name: str, req: ConvertRequest):
        s = _store(name)
        require_stage(name, "roto")
        was = roto.load(s.dir(name)) or {}
        parts = bool(was.get("parts")) if req.parts is None else req.parts
        fingers = bool(was.get("fingers")) if req.fingers is None else req.fingers
        try:
            res = _do(lambda: roto.convert(s, name, shot_frames(), *plate_size(), source=req.source, run=req.run, tol=req.tol,
                                           pose=pose() if parts or fingers else None, parts=parts, fingers=fingers))
        except RuntimeError as e:                       # Sapiens2-pose cannot run here: the Doctor's item is in the text
            raise HTTPException(status_code=409, detail=str(e))
        return {**res, "info": _info(name)}

    @router.post("/api/object/{name}/roto/save")
    @long_job("Roto – zapis wyniku: {name}")
    def save_roto(name: str):
        s = _store(name)
        return {"run": _do(lambda: roto.write_run(s, name)), "info": _info(name)}

    @router.post("/api/object/{name}/roto/export")
    @object_edit
    def export_roto(name: str, req: RotoExportRequest = RotoExportRequest()):
        """The curves with today's corrections -> objects/<o>/roto/ROTO_<o>.nk | .jsx | .setting (text for the clipboard too)."""
        from engine import roto_apps, roto_nuke
        s = _store(name)
        if req.program not in ("nuke", "nuke_all", "ae", "fusion"):
            raise HTTPException(status_code=400, detail="program: nuke | nuke_all | ae | fusion")
        c = _do(lambda: roto.curves(s.dir(name)))
        a, b = c.d["coverage"][0][0], c.d["coverage"][-1][1]
        node, n = f"ROTO_{roto_nuke.ascii_name(name)}", {}
        label = f"Roto · {name} · F{a}–{b}"
        if req.program == "ae":
            text, end = roto_apps.jsx_text(c, node, label), ".jsx"
        elif req.program == "fusion":
            (text, k), end = roto_apps.fusion_text(c, node), ".setting"
            n = {"curves": k}
        else:
            text, n = roto_nuke.nk_text(c, node, label, req.program == "nuke_all")
            end = "_klucz_co_klatke.nk" if req.program == "nuke_all" else ".nk"
        p = s.dir(name) / "roto" / f"{node}{end}"
        # ExtendScript reads a script without a BOM as the system's code page (Polish letters)
        p.write_text(text, "utf-8-sig" if end == ".jsx" else "utf-8", newline="\n")
        return {"text": text, "path": str(p).replace("\\", "/"), **n}

    @router.put("/api/object/{name}/roto")
    @object_edit
    def put_roto(name: str, req: OptionsRequest):
        s = _store(name)
        _do(lambda: roto.set_options(s.dir(name), req.mode, req.reach))
        return _info(name)

    @router.put("/api/object/{name}/roto/shapes/{sid}")
    @object_edit
    def put_roto_shape(name: str, sid: str, req: ShapeRequest):
        s = _store(name)
        _do(lambda: roto.set_shape(s.dir(name), sid, **req.model_dump()))
        return _info(name)

    @router.post("/api/object/{name}/roto/shapes/{sid}/split")
    @object_edit
    def split_roto_shape(name: str, sid: str, req: SplitRequest):
        s = _store(name)
        return {"new": _do(lambda: roto.split(s.dir(name), sid, req.a, req.b, req.frame)), "info": _info(name)}

    @router.post("/api/object/{name}/roto/unsplit")
    @object_edit
    def unsplit_roto(name: str):
        s = _store(name)
        _do(lambda: roto.unsplit(s.dir(name)))
        return _info(name)

    @router.put("/api/object/{name}/roto/shapes/{sid}/spans")
    @object_edit
    def put_roto_spans(name: str, sid: str, req: SpanRequest):
        """The curve drawn in `frame` moves the shape's points the same way in all frames `a`-`b`. `prev` = `spans` for Ctrl+Z."""
        od = _store(name).dir(name)
        if req.spline is not None and req.frame is not None:
            prev = _do(lambda: roto.set_span(od, sid, req.frame, req.spline, req.a, req.b))
        elif req.remove is not None:
            prev = _do(lambda: roto.drop_span(od, sid, req.remove))
        elif req.spans is not None:
            prev = _do(lambda: roto.put_spans(od, sid, req.spans))
        else:
            raise HTTPException(status_code=400, detail="podaj: frame + spline | remove | spans")
        return {"prev": prev, "info": _info(name)}

    @router.post("/api/object/{name}/roto/shapes/{sid}/points")
    @object_edit
    def edit_roto_points(name: str, sid: str, req: PointsRequest):
        s = _store(name)
        return {**_do(lambda: roto.edit_points(s.dir(name), sid, req.after, req.t, req.remove)), "info": _info(name)}

    @router.post("/api/object/{name}/roto/undo_points")
    @object_edit
    def undo_roto_points(name: str, req: UndoPointsRequest):
        s = _store(name)
        _do(lambda: roto.undo_points(s.dir(name), req.token))
        return _info(name)

    @router.get("/api/object/{name}/roto/curves/{frame}")
    def get_roto_curves(name: str, frame: int):
        s = _store(name)
        return _do(lambda: roto.shapes_at(s.dir(name), frame))

    @router.put("/api/object/{name}/roto/shapes/{sid}/keys/{frame}")
    @object_edit
    def put_roto_key(name: str, sid: str, frame: int, req: RotoKeyRequest):
        """`prev` = the key that was there (null = none): Ctrl+Z puts its `off` back or deletes the new key."""
        s = _store(name)
        prev = _do(lambda: roto.set_key(s.dir(name), sid, frame, **req.model_dump()))
        return {"prev": prev, "info": _info(name)}

    @router.delete("/api/object/{name}/roto/shapes/{sid}/keys/{frame}")
    @object_edit
    def delete_roto_key(name: str, sid: str, frame: int):
        s = _store(name)
        return {"prev": _do(lambda: roto.delete_key(s.dir(name), sid, frame)), "info": _info(name)}

    @router.get("/api/object/{name}/roto/frame/{frame}")
    def get_roto_frame(name: str, frame: int, c: Optional[str] = None):
        """`c` = the state's signature (cache buster only)."""
        s = _store(name)
        d = _do(lambda: roto._need(s.dir(name)))
        if not any(a <= frame <= b for a, b in d["coverage"]):
            raise HTTPException(status_code=404, detail=f"krzywe nie obejmują klatki {frame}")
        return _png(_do(lambda: roto.alpha_loader(s.dir(name), d)(frame)), proxy_scale())

    @router.post("/api/object/{name}/roto/live/{frame}")
    def live_roto_frame(name: str, frame: int, req: LiveRequest):
        """The matte while a point is dragged: the curve as it is under the mouse; nothing is written."""
        s = _store(name)
        return _png(_do(lambda: roto.live_alpha(s.dir(name), frame, req.sid, req.spline, proxy_scale())), 1.0)

    def _png(a: np.ndarray, k: float) -> Response:
        small = cv2.resize(a, (max(1, round(a.shape[1] * k)), max(1, round(a.shape[0] * k))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".png", np.round(np.clip(small, 0, 1) * 255).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        return Response(content=buf.tobytes(), media_type="image/png")

    return router, {}
