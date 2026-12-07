# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""Plate repair chain (UI v4, docs/PLAN_UI_PROSTY.md section 2) – the routes of engine/plate_chain.py.

GET  /api/plate/chain           options + steps of every plate (the project dialog's „Naprawa plate'u” and the view)
PUT  /api/plate/chain/options   the plate's choices -> project.json `plate_repair` (never the shot manifest)
POST /api/plate/chain/run       one job „Naprawa plate'ów” (progress window, „Przerwij”): per plate QA -> `_fix` ->
                                deflicker / denoise -> align / camera / depth, until done or a stop (QA decisions)

The steps call the existing stage-0 endpoints (plate QA / fix, clean, align measure, camera, depth) in-process – one
implementation; nested long jobs run inside this job (app.long_job).
"""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from fastapi.routing import APIRoute
from pydantic import BaseModel

from engine import plate_chain as pc
from engine.jobs import JOBS, JobCancelled


class ChainOptionsRequest(BaseModel):
    plate: str
    options: Dict[str, bool] = {}


class ChainRunRequest(BaseModel):
    plates: Optional[List[str]] = None     # None = every plate of the project with something to do
    confirm_exr: bool = False              # the user confirmed full EXR writes (denoise of clear plate / backlit)


def find_endpoint(routes: Any, method: str, path: str) -> Optional[Callable]:
    """The endpoint function of route `method path` (included routers flattened, like tests/test_app_routers.py)."""
    for r in routes:
        if isinstance(r, APIRoute):
            if r.path == path and method in r.methods:
                return r.endpoint
        elif getattr(r, "original_router", None) is not None:
            fn = find_endpoint(r.original_router.routes, method, path)
            if fn is not None:
                return fn
    return None


def depth_missing() -> str:
    """Why DepthCrafter cannot run ("" = its node pack is on disk; the model downloads itself on first use)."""
    from engine import stage_models
    from engine.config import load_config
    if not stage_models.enabled():
        return ""
    try:
        miss = stage_models._missing_packs(load_config(), {"ComfyUI-DepthCrafter-Nodes": "DepthCrafter"})
    except Exception as e:   # a broken check never blocks silently
        return f"sprawdzenie nie powiodło się: {e}"
    return "Brak modelu DepthCrafter (ComfyUI-DepthCrafter-Nodes) – Doktor → Zainstaluj" if miss else ""


def make(*, STATE, long_job, project_stages, app_routes):
    """Build the router. project_stages() = GET /api/project/stages (the facts), app_routes() = the app's routes (the
    stage-0 endpoints the steps call). Returns (router, exports) – exports: none."""
    router = APIRouter()

    def _proj():
        proj = STATE.get("shot_project")
        if proj is None or not STATE.get("work_dir"):
            raise HTTPException(status_code=400, detail="Brak otwartego projektu")
        return proj

    def _saved(proj) -> Dict[str, Any]:
        return proj.data.get("plate_repair") or {}

    def _facts(name: str, info: Dict[str, Any], proj) -> Dict[str, Any]:
        from engine.plate_qa import _norm
        plates = {p["name"]: p for p in info.get("plates") or []}
        pattern = (plates.get(name) or {}).get("pattern") or ""
        rec = ((proj.data.get("plate_repair_done") or {}).get(name) or {}).get("clean")
        rep = (info.get("clean") or {}).get(name) or {}
        if rec:
            clean = {"done": _norm(rec.get("pattern")) == _norm(pattern), "stale": _norm(rec.get("pattern")) != _norm(pattern)}
        else:   # cleaned before the chain existed (stage-0 window): the report counts
            clean = {"done": bool(rep.get("done")), "stale": False}
        g = (info.get("plate_qa") or {}).get(name) or {"state": "none"}
        f: Dict[str, Any] = {"present": name in plates, "qa": g, "flagged": len(g.get("flagged") or []), "clean": clean,
                             "align": (info.get("align") or {}).get(name) or {},
                             "camera_done": bool((info.get("camera") or {}).get("done"))}
        pl = plates.get(name) or {}
        n = int(info.get("n_frames") or 0)
        f["proxy_done"] = bool(n) and int(pl.get("proxy_count") or 0) >= n
        f["proxy_note"] = f"{int(pl.get('proxy_count') or 0)}/{n} kl." if n else ""
        if name == "depth":
            f.update(depth_given="depth" in plates, depth_done=bool((info.get("depth") or {}).get("done")),
                     depth_missing="" if "depth" in plates else depth_missing())
        return f

    def _status_all(info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        proj = _proj()
        info = info or project_stages()
        saved = _saved(proj)
        out = {}
        for k in pc.KINDS:
            opts = pc.options(k, saved.get(k))
            st = pc.status(k, opts, _facts(k, info, proj))
            mode = pc.clean_mode(k, opts)
            out[k] = {"options": opts, **st, "writes_exr": bool(mode and mode["writes_exr"]),
                      "error": ((proj.data.get("plate_repair_done") or {}).get(k) or {}).get("error")}
        running = any(j.get("kind") == "plate_chain_run" for j in JOBS.running())
        return {"plates": out, "running": running,
                "mask_plate_denoise": info.get("mask_plate_denoise"), "plate_qa_block": info.get("plate_qa_block")}

    @router.get("/api/plate/chain")
    def plate_chain_status():
        return _status_all()

    @router.put("/api/plate/chain/options")
    def plate_chain_options(req: ChainOptionsRequest):
        if req.plate not in pc.KINDS:
            raise HTTPException(status_code=400, detail=f"plate: {' | '.join(pc.KINDS)}")
        bad = [k for k in req.options if k not in pc.DEFAULTS[req.plate]]
        if bad:
            raise HTTPException(status_code=400, detail=f"nieznane opcje {req.plate}: {', '.join(bad)}")
        proj = _proj()
        cur = proj.data.setdefault("plate_repair", {})
        cur[req.plate] = pc.options(req.plate, {**(cur.get(req.plate) or {}), **req.options})
        proj.save()
        return _status_all()

    # ------------------------------------------------------------------ the steps (existing endpoints, in-process)
    async def _call(method: str, path: str, req: Any = None, **kw) -> Any:
        fn = find_endpoint(app_routes(), method, path)
        if fn is None:
            raise pc.ChainError(f"brak route'u {method} {path}")
        return await (fn(req=req) if req is not None else fn(**kw))

    async def _do_step(name: str, step: str, opts: Dict[str, bool], confirm_exr: bool) -> None:
        from api.camera import CameraTrackRequest
        from api.depth import DepthComputeRequest
        from api.plate_align import AlignMeasureRequest
        from api.plate_clean import CleanRunRequest
        from api.plate_qa import PlateFixRequest, PlateQARequest
        JOBS.update(step=f"{name}: {pc.LABELS[step]}")
        if step == "qa":
            await _call("POST", "/api/plate/qa", PlateQARequest(plate=name))
        elif step == "fix":
            g = (project_stages().get("plate_qa") or {}).get(name) or {}
            await _call("POST", "/api/plate/fix", PlateFixRequest(plate=name, decisions=g.get("decisions") or {}, confirmed=True))
        elif step == "proxy":
            await _call("POST", "/api/project/generate_proxies", plate=name, max_side=1920)
        elif step == "clean":
            mode = pc.clean_mode(name, opts) or {}
            if mode.get("writes_exr") and not confirm_exr:
                raise pc.ChainError("odszumianie zapisuje pełne klatki EXR – potwierdź zapis („Napraw” w oknie projektu)")
            body = {k: v for k, v in mode.items() if k != "writes_exr"}
            await _call("POST", "/api/plate/clean/run", CleanRunRequest(plate=name, confirmed=bool(mode.get("writes_exr")), **body))
            proj = _proj()
            pattern = ((STATE.get("manifest") or {}).get("plates") or {}).get(name)
            proj.data.setdefault("plate_repair_done", {}).setdefault(name, {})["clean"] = {"pattern": pattern, "at": time.time(),
                                                                                           "mode": body["export_mode"]}
            proj.save()
        elif step == "align":
            if name != "cleanplate":   # backlit = the same pass as beauty, 1:1 – never aligned by the chain
                raise pc.ChainError(f"wyrównanie tylko dla clear plate'u, nie „{name}”")
            await _call("POST", "/api/plate/align/measure", AlignMeasureRequest(plate=name, aux_plate_type="cleanplate"))
        elif step == "camera":
            await _call("POST", "/api/camera/track", CameraTrackRequest())
        elif step == "depth":
            await _call("POST", "/api/depth/compute", DepthComputeRequest(plate="beauty"))
        else:
            raise pc.ChainError(f"nieznany krok {step}")

    @router.post("/api/plate/chain/run")
    @long_job("Naprawa plate'ów")
    async def plate_chain_run(req: ChainRunRequest):
        proj = _proj()
        first = _status_all()["plates"]
        names = [n for n in (req.plates or pc.KINDS) if n in first]
        unknown = [n for n in (req.plates or []) if n not in pc.KINDS]
        if unknown:
            raise HTTPException(status_code=400, detail=f"plate: {' | '.join(pc.KINDS)}")
        results: Dict[str, Any] = {}
        for name in names:
            opts = first[name]["options"]
            done_rec = proj.data.setdefault("plate_repair_done", {}).setdefault(name, {})
            done_rec.pop("error", None)
            try:
                r = await pc.run_plate(lambda: _status_all()["plates"][name],
                                       lambda step: _do_step(name, step, opts, req.confirm_exr), JOBS.check)
                results[name] = {"ran": r["ran"], "state": r["state"]}
            except (JobCancelled, KeyboardInterrupt):
                raise
            except Exception as e:   # any step failure (also OSError of a model output) = the plate's error state, never a 500
                if isinstance(e, HTTPException) and JOBS.cancelled():
                    raise
                msg = str(e.detail) if isinstance(e, HTTPException) else (str(e) or type(e).__name__)
                step = getattr(e, "step", "")
                done_rec["error"] = f"{pc.LABELS[step]}: {msg}" if step in pc.LABELS and not msg.startswith(pc.LABELS[step]) else msg
                results[name] = {"state": "error", "error": done_rec["error"]}
            proj.save()
        return {"success": True, "results": results, **_status_all()}

    return router, {}
