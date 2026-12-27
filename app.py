# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""app.py - FastAPI backend server for MatteDesk.

Complies with SPEC_INTERACTIVE_MATTE_TOOL.md (Section 3, 10, 11, 12: Stage E1):
- Runs locally at 127.0.0.1:8765
- Project lifecycle endpoints (/api/project/open, /api/project/current, /api/project/generate_proxies)
- Frame proxy serving (/api/frame/{frame_num})
- Doctor environment endpoint (/api/doctor)
- WebSocket event stream (/ws/events)
- Serves interactive browser frontend
"""

from __future__ import annotations

import asyncio
import json
import zlib
import re
import threading
import uuid
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")   # must precede the first `import cv2` (EXR alpha / plates)
import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from comfy_client import ComfyClient
import engine.config as engine_config
from engine.config import load_config
from engine.jobs import CURRENT_JOB, JOBS, JobBusy, JobCancelled
from engine.lru import LockedLRU
from engine.objects import ObjectNotFound
from doctor import EnvironmentDoctor
from engine.coords import CoordTransformer, FrameMapper
from engine import beauty_swap  # noqa: E402 - after the OPENCV_IO_ENABLE_OPENEXR line above
from engine.ingest import (VIDEO_EXT, MediaInspector, ProjectCreator, ProxyGenerator, is_video_file, renumber_sequence,
                           video_to_sequence)
from engine.export import EXPORT_FALLBACK, EXPORT_SOURCE_LABEL, EXPORT_SOURCES
from engine.project import ShotProject, StateFileError, load_defaults

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("matte_desk.app")
from engine.report import install_log_buffer  # noqa: E402
install_log_buffer()   # last log lines for "Zgłoś problem" (the start_v*.bat console is not a file)


class _QuietPolling(logging.Filter):
    """Hide successful UI polling (job progress, Comfy health) from the uvicorn access log; errors still show."""
    PATHS = ("/api/jobs", "/api/jobs/details", "/api/jobs/thumb", "/api/comfy/health")

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if not isinstance(args, tuple) or len(args) < 5:
            return True
        path = str(args[2]).split("?", 1)[0]
        try:
            ok = int(args[4]) < 400
        except (TypeError, ValueError):
            ok = False
        return not (args[1] == "GET" and ok and path in self.PATHS)


logging.getLogger("uvicorn.access").addFilter(_QuietPolling())



def _comfy_client() -> ComfyClient:
    """The open project's ComfyClient – rebuilt when the ComfyUI address in config changed since it was made (Doctor:
    port / ComfyUI in use, adopted port of a running ComfyUI). MatteDesk-dev issue 18: the port was set to 8000 in the
    Doctor, the client of the open project still asked 8189 and VideoMaMa reported every node as missing."""
    c = STATE.get("comfy_client")
    cfg = load_config()
    addr = (getattr(c, "host", None), getattr(c, "port", None))
    if c is None or (addr[1] is not None and (addr[0], int(addr[1])) != (cfg.get("comfy_host"),
                                                                         int(cfg.get("comfy_port") or 8188))):
        c = ComfyClient.from_config()
        if STATE.get("comfy_client") is not None:
            STATE["comfy_client"] = c
    return c


def _comfy_idle() -> bool:
    """Nothing computes: no MatteDesk job and an empty ComfyUI queue (a ComfyUI that does not answer counts as busy)."""
    from engine.jobs import JOBS
    if JOBS.running():
        return False
    q = _comfy_client().get_queue()
    return not q.get("busy") and "error" not in q


def _comfy_handover_loop() -> None:
    import time as _time
    from engine import comfy_launch
    while True:
        _time.sleep(3.0)
        try:
            if comfy_launch.handover_tick(load_config(), _comfy_idle) == "handed":
                logging.getLogger("matte_desk").info("ComfyUI: serwer MatteDesk zamknięty – przejmuje Comfy Desktop")
        except Exception as e:  # noqa: BLE001 – never kill the loop
            logging.getLogger("matte_desk").debug("comfy handover: %s", e)


def _comfy_port_changed(_port: int) -> None:
    """engine.comfy_launch adopted the port of an already running ComfyUI: the open project's client follows it."""
    if STATE.get("comfy_client") is not None:
        STATE["comfy_client"] = ComfyClient.from_config()


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    try:   # weights outside ComfyUI's folders (HF cache): set before any worker / ComfyUI autostart inherits the env
        engine_config.apply_weights_dir(load_config())
    except Exception as e:  # noqa: BLE001
        logging.getLogger("matte_desk").warning("weights dir: %s", e)
    _reopen_last_project()
    try:   # ComfyUI chosen in the Doctor, started in the background when it is not running (comfy_autostart)
        from engine import comfy_launch
        if _comfy_port_changed not in comfy_launch.PORT_LISTENERS:
            comfy_launch.PORT_LISTENERS.append(_comfy_port_changed)
        comfy_launch.autostart(load_config())
        if comfy_launch._finder_on():   # Comfy Desktop opened later: our server of its install gives way when idle
            threading.Thread(target=_comfy_handover_loop, daemon=True, name="comfy-handover").start()
    except Exception as e:  # never block the MatteDesk start
        logging.getLogger("matte_desk").warning("autostart ComfyUI: %s", e)
    # other programs on the GPU while a job computes (engine/gpu_users, 2026-12-14); off in tests (MD_GPU_USERS=0)
    if os.environ.get("MD_GPU_USERS", "1") != "0":
        try:
            from engine import gpu_users
            gpu_users.start_watch()
        except Exception as e:  # noqa: BLE001
            logging.getLogger("matte_desk").warning("gpu users watch: %s", e)
    # the slow ComfyUI-Python checks of the Doctor, in the background: the first „Doktor” then opens in ~1–3 s
    if os.environ.get("MD_DOCTOR_PREWARM", "1") != "0":
        threading.Thread(target=lambda: _quiet(lambda: EnvironmentDoctor().prewarm_python_checks()), daemon=True,
                         name="doctor-prewarm").start()
    yield


def _quiet(fn):
    try:
        fn()
    except Exception as e:  # the Doctor reports it when opened
        logging.getLogger("matte_desk").info("doctor prewarm: %s", e)


def _read_version() -> str:
    try:
        return (Path(__file__).resolve().parent / "VERSION").read_text(encoding="utf-8").strip() or "0"
    except OSError:
        return "0"


APP_VERSION = _read_version()   # file VERSION = single source (bump: tools/bump_version.py)
app = FastAPI(title="MatteDesk", version=APP_VERSION, lifespan=_lifespan)


_STARTED_AT = __import__("time").time()


def _code_changed_since_start() -> bool:
    """True when the Python code on disk is newer than this server process (git pull / edits without a restart)."""
    root = Path(__file__).resolve().parent
    # the routers in api/ and the engine's subpackages too (2026-11-11: a new route in api/cleanup.py was not seen –
    # the button of the new static JS hit the old server and got „Brak kotwicy”)
    files = [root / "app.py", root / "doctor.py", root / "comfy_client.py", root / "VERSION",
             *(root / "engine").rglob("*.py"), *(root / "api").glob("*.py")]
    try:
        return max(f.stat().st_mtime for f in files if f.exists()) > _STARTED_AT + 1
    except ValueError:
        return False


@app.get("/api/version")
def get_version():
    """Running version + whether the server runs older code than on disk (the UI then asks for a restart)."""
    root = Path(__file__).resolve().parent
    # checkout = a git copy started by start_v<version>.bat (the installer's copy has its own python\ and no .git):
    # the UI then names the .bat, not the Start-menu shortcut (that one runs the installed copy)
    from engine.features import all_features
    return {"version": APP_VERSION, "on_disk": _read_version(), "stale": _code_changed_since_start(),
            "checkout": (root / ".git").exists() and not (root / "python").is_dir(), "features": all_features()}


@app.middleware("http")
async def _feature_gate(request: Request, call_next):
    """Parts switched off in this release (engine/features.py): Cleanup 3D routes `/api/cleanup3d/...` answer 404 with
    the reason; `GET /api/cleanup3d` stays (the stage bar reads the C1 state from it)."""
    if request.url.path.startswith("/api/cleanup3d/"):
        from engine.features import OFF_WHY, enabled
        if not enabled("cleanup3d"):
            return JSONResponse(status_code=404, content={"detail": OFF_WHY["cleanup3d"]})
    return await call_next(request)

app.add_middleware(
    CORSMiddleware,
    # only the tool's own origins: with "*" any page open in the browser could call the API (audit 2026-11-02 #7)
    allow_origins=["http://127.0.0.1:8765", "http://localhost:8765"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# a group entity (PLAN_GROUP_COMPOSE) has no stages 1 + 2 of its own – its mask is the composition of its members: the
# SAM 3.1 / key / crop / core / brush actions are refused on it (409), the members get them
_GROUP_NO_OWN = re.compile(r"^/api/object/([^/]+)/(points|detect|choose|keys|crops|run|compute_all|rerun_from|preview_frame|"
                           r"core_fix|core_import|life|correct|interval_engine|import_review)(/|$)")


@app.middleware("http")
async def _group_has_no_own_core(request, call_next):
    m = _GROUP_NO_OWN.match(request.url.path) if request.method in ("POST", "PUT", "DELETE") else None
    if m and STATE.get("work_dir"):
        try:
            p = Path(STATE["work_dir"]) / "objects" / m.group(1) / "object.json"
            grp = p.exists() and json.loads(p.read_text(encoding="utf-8")).get("kind") == "group"
        except (OSError, ValueError):
            grp = False
        if grp:
            from fastapi.responses import JSONResponse
            return JSONResponse(status_code=409, content={"detail": f"„{m.group(1)}” to grupa – jej maska to złożenie członków "
                                                                    "(„Do grupy z:”); punkty, klucze, rdzeń i poprawki pędzlem robi się na członkach"})
    return await call_next(request)


@app.middleware("http")
async def _api_no_heuristic_cache(request, call_next):
    """/api/* URLs (frames, object PNGs, reports) are the same across projects, and without Cache-Control the browser
    treats an old FileResponse (Last-Modified days ago) as fresh and shows the PREVIOUS project's frame. no-cache =
    always revalidate (ETag / Last-Modified), unchanged images still come from the cache via 304."""
    response = await call_next(request)
    path = request.url.path
    # also the page and its scripts: an old cached index.html / *.js mixed with new files broke the page init after an
    # update (buttons dead, "v…" in the corner) – always revalidate, unchanged files still come back as 304
    if (path.startswith("/api/") or path.startswith("/static/") or path == "/") and "cache-control" not in response.headers:
        response.headers["Cache-Control"] = "no-cache"
    return response

@app.exception_handler(Exception)
async def _unhandled_error_as_json(request, exc):
    """An unhandled exception in an /api/* handler used to give a plain-text "Internal Server Error", which the UI
    failed to parse. Same shape as HTTPException ({"detail": ...}) so the UI can show the real reason."""
    if isinstance(exc, StateFileError):   # corrupt project.json / outputs.json: the file is kept, the user repairs it (audit 2026-11-02 #3)
        logging.getLogger(__name__).error("%s %s: %s", request.method, request.url.path, exc)
        return JSONResponse(status_code=409, content={"detail": str(exc)})
    missing = _work_dir_missing() if isinstance(exc, OSError) else None
    if missing:   # the project folder vanished (deleted / moved / drive unplugged): one clear line, not a traceback per request
        logging.getLogger(__name__).warning("%s %s: %s", request.method, request.url.path, missing["detail"])
        return JSONResponse(status_code=409, content={"detail": missing})
    if isinstance(exc, ObjectNotFound):   # e.g. a request of the previous project that arrives after a project switch
        return JSONResponse(status_code=404, content={"detail": str(exc)})
    logging.getLogger(__name__).error("Unhandled error in %s %s", request.method, request.url.path, exc_info=exc)
    return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {exc}"})


def _work_dir_missing() -> Optional[Dict[str, Any]]:
    """409 detail when the open project's work folder no longer exists (user report 2026-10-28: every request failed
    with a 500 mkdir traceback), else None."""
    wd = STATE.get("work_dir")
    if not wd or Path(wd).is_dir():
        return None
    return {"code": "work_dir_missing", "work_dir": str(wd),
            "detail": f"Folder roboczy projektu jest niedostępny: {wd} – podłącz dysk albo otwórz projekt ponownie"}


REPO_DIR = Path(__file__).resolve().parent
STATIC_DIR = REPO_DIR / "static"
STATIC_DIR.mkdir(exist_ok=True)

# Application state
STATE: Dict[str, Any] = {
    "project": None,
    "manifest": None,
    "manifest_path": None,
    "work_dir": None,
    "shot_project": None,
    "frame_mapper": None,
    "coord_transformer": None,
    "comfy_client": None,
    "active_plate": "beauty"
}

# WebSocket connection manager
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: Dict[str, Any]):
        for connection in list(self.active_connections):
            try:
                await connection.send_json(message)
            except Exception:
                self.disconnect(connection)

ws_manager = ConnectionManager()


import concurrent.futures
import contextvars
import functools
import inspect

_IN_JOB: contextvars.ContextVar = CURRENT_JOB     # engine/jobs: the GPU manager reads the job of a request from it
# objects that every object job touches as a whole (export reads all active runs)
_ALL_OBJECTS_JOBS = {"export_mattes", "recompute_dependents"}


class _ContextExecutor(concurrent.futures.ThreadPoolExecutor):
    """The loop's default executor, running each call in a copy of the submitting task's context: endpoints call
    `loop.run_in_executor(None, …)` directly, and without the copy the work lost its job (CURRENT_JOB) – the GPU
    manager then took it for background work (no „czeka na GPU” on the job, a separate owner of the card)."""

    def submit(self, fn, /, *args, **kwargs):
        return super().submit(contextvars.copy_context().run, fn, *args, **kwargs)


def _ensure_context_executor() -> None:
    loop = asyncio.get_running_loop()
    if not getattr(loop, "_md_ctx_executor", False):
        loop.set_default_executor(_ContextExecutor(thread_name_prefix="md-exec"))
        loop._md_ctx_executor = True


def _comfy_io_sweep_later(now: bool = False) -> None:
    """Temporary ComfyUI inputs of the open project (<work>/comfy_io) are removed once idle – engine/comfy_scratch.py."""
    wd = STATE.get("work_dir")
    if not wd:
        return
    from engine import comfy_scratch
    (comfy_scratch.sweep_async if now else comfy_scratch.schedule)(Path(wd) / "comfy_io")


def long_job(label: str, quiet: bool = False):
    """Heavy endpoint (GPU / Comfy / long CPU): one at a time. Registers the job (status bar, GET /api/jobs);
    another heavy request meanwhile -> HTTP 409 "Trwa: …"; a user cancel ("Przerwij") -> HTTP 409 "przerwane".
    Nested calls (e.g. 'Przelicz zależne' -> run + finalize) run inside the outer job."""

    def deco(fn):
        is_async = inspect.iscoroutinefunction(fn)

        async def call(*args, **kwargs):
            if is_async:
                return await fn(*args, **kwargs)
            ctx = contextvars.copy_context()
            return await asyncio.get_running_loop().run_in_executor(None, lambda: ctx.run(fn, *args, **kwargs))

        @functools.wraps(fn)
        async def wrapper(*args, **kwargs):
            _ensure_context_executor()
            if _IN_JOB.get() is not None:
                return await call(*args, **kwargs)
            try:   # fields of a request model (e.g. {plate} of PlateQARequest) fill the label too
                fmt = {k: v for m in kwargs.values() if isinstance(m, BaseModel) for k, v in m.__dict__.items()}
                text = label.format(**{**fmt, **kwargs})
            except (KeyError, IndexError, AttributeError):
                text = label
            obj = "*" if fn.__name__ in _ALL_OBJECTS_JOBS else kwargs.get("name")
            try:
                jid = JOBS.try_start(fn.__name__, text, obj, quiet=quiet)
            except JobBusy as e:
                raise HTTPException(status_code=409, detail=str(e))
            token = _IN_JOB.set(jid)
            try:
                res = await call(*args, **kwargs)
            except JobCancelled:
                JOBS.finish(jid, "cancelled")
                raise HTTPException(status_code=409, detail=f"{text}: przerwane przez użytkownika")
            except HTTPException as e:
                cancelled = JOBS.cancelled()
                JOBS.finish(jid, "cancelled" if cancelled else "error",
                            str(e.detail.get("detail", e.detail)) if isinstance(e.detail, dict) else str(e.detail))
                if cancelled:
                    raise HTTPException(status_code=409, detail=f"{text}: przerwane przez użytkownika")
                raise
            except Exception as e:
                JOBS.finish(jid, "error", str(e))
                raise
            finally:
                _IN_JOB.reset(token)
                _comfy_io_sweep_later()
            JOBS.finish(jid, "done")
            return res
        wrapper.md_long_job = {"label": label, "quiet": quiet}   # docs/AGENT_API.md (tools/md.py api-doc)
        return wrapper
    return deco


def object_edit(fn):
    """Edits of an object (keys, zones, settings, crops…) are refused while that object is being computed –
    the running job read its inputs at the start and would overwrite / mix them."""
    def check(kwargs):
        j = JOBS.busy_object(kwargs.get("name", ""))
        if j:
            raise HTTPException(status_code=409, detail=f"Obiekt „{kwargs.get('name')}” jest teraz liczony ({j['label']}) – "
                                                         "zmiany możliwe po zakończeniu albo po „Przerwij”")
    if inspect.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def awrapper(*args, **kwargs):
            check(kwargs)
            return await fn(*args, **kwargs)
        awrapper.md_object_edit = True
        return awrapper

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        check(kwargs)
        return fn(*args, **kwargs)
    wrapper.md_object_edit = True
    return wrapper


def when_idle(what: str):
    """Project-level changes (switch project, plates, installs) only when nothing is being computed."""
    def deco(fn):
        def check():
            run = JOBS.running()
            if run:
                raise HTTPException(status_code=409, detail=f"{what}: niemożliwe w trakcie liczenia ({run[-1]['label']}) – "
                                                             "poczekaj albo kliknij „Przerwij”")
        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def awrapper(*args, **kwargs):
                check()
                return await fn(*args, **kwargs)
            awrapper.md_when_idle = what
            return awrapper

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            check()
            return fn(*args, **kwargs)
        wrapper.md_when_idle = what
        return wrapper
    return deco


@app.get("/api/jobs")
def list_jobs():
    """What is being computed now (status bar) + who holds / waits for the GPU (engine/gpu_manager: a job waiting
    has `gpu_wait`; background work without a job – band tracking – is only in `gpu.waiting` / `gpu.holder`).
    `proxy` = proxies being rendered in the background (engine/proxy_background), null = none."""
    from engine.gpu_manager import GPU
    from engine.proxy_background import PROXY_BG
    return {"jobs": JOBS.snapshot(), "gpu": GPU.snapshot(), "proxy": PROXY_BG.snapshot()}


_DETAILS = None


@app.get("/api/jobs/details")
def jobs_details():
    """'Szczegóły' of the running job (Z19): GPU (nvidia-smi; null without it), Comfy RAM / VRAM / queue (foreign prompts),
    our step with frames and ETA, Comfy state of our prompt. Cached <= 1 s."""
    global _DETAILS
    from engine.sysinfo import DetailsCache, job_details
    if _DETAILS is None:
        _DETAILS = DetailsCache(1.0)

    def build():
        try:
            client = _comfy_client()
        except Exception:
            client = None
        return job_details(client, JOBS.snapshot())
    return _DETAILS.get(build)


JOB_THUMB_SIDE = 320   # px, longer side of the progress window's thumbnail


def _job_thumb_image(t: Dict[str, Any]) -> Optional[np.ndarray]:
    """BGR uint8 thumbnail of a job's last finished frame (JOBS.thumb_of): the plate proxy around the mask (its crop,
    or the mask's bbox + 15 % margin for a full-frame mask) with the mask tinted green and outlined. None = no proxy."""
    try:
        base = _load_proxy_display(int(t["frame"]))
    except HTTPException:
        return None
    ph, pw = base.shape[:2]
    W, _H = _plate_size()
    s = pw / float(W)
    m = t["mask"].astype(np.float32) / 255.0
    full = np.zeros((ph, pw), np.float32)
    if t.get("crop"):
        x, y, w, h = t["crop"]
        X0, Y0 = int(round(x * s)), int(round(y * s))
        cw, ch = max(1, int(round(w * s))), max(1, int(round(h * s)))
        mm = cv2.resize(m, (cw, ch), interpolation=cv2.INTER_AREA)
        ax0, ay0, ax1, ay1 = max(0, X0), max(0, Y0), min(pw, X0 + cw), min(ph, Y0 + ch)
        if ax1 > ax0 and ay1 > ay0:
            full[ay0:ay1, ax0:ax1] = mm[ay0 - Y0:ay1 - Y0, ax0 - X0:ax1 - X0]
        rx0, ry0, rx1, ry1 = ax0, ay0, ax1, ay1
    else:
        full = cv2.resize(m, (pw, ph), interpolation=cv2.INTER_AREA)
        ys, xs = np.nonzero(full > 0.5)
        if xs.size:
            mg = int(0.15 * max(xs.max() - xs.min(), ys.max() - ys.min())) + 8
            rx0, ry0 = max(0, int(xs.min()) - mg), max(0, int(ys.min()) - mg)
            rx1, ry1 = min(pw, int(xs.max()) + 1 + mg), min(ph, int(ys.max()) + 1 + mg)
        else:
            rx0, ry0, rx1, ry1 = 0, 0, pw, ph
    if rx1 <= rx0 or ry1 <= ry0:
        rx0, ry0, rx1, ry1 = 0, 0, pw, ph
    img = (base[ry0:ry1, rx0:rx1] * 255.0).astype(np.float32)
    a = full[ry0:ry1, rx0:rx1][..., None]
    img = img * (1.0 - 0.45 * a) + np.array([80.0, 220.0, 80.0], np.float32) * (0.45 * a)
    img = np.clip(img, 0, 255).astype(np.uint8)
    k = min(1.0, JOB_THUMB_SIDE / float(max(img.shape[:2])))
    if k < 1.0:
        img = cv2.resize(img, (max(1, round(img.shape[1] * k)), max(1, round(img.shape[0] * k))), interpolation=cv2.INTER_AREA)
        a = cv2.resize(a[..., 0], (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
    else:
        a = a[..., 0]
    cnts, _ = cv2.findContours((a > 0.5).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cnts, -1, (80, 255, 80), 1)
    return img


@app.get("/api/jobs/thumb")
def jobs_thumb(job: Optional[int] = None):
    """Progress window thumbnail (user request 2026-11-23): JPEG of the last frame the running job finished – the plate
    proxy with that frame's mask. 204 = nothing yet (no per-frame result, no project, no proxy)."""
    from fastapi.responses import Response
    t = JOBS.thumb_of(job)
    if t is None or not STATE.get("work_dir"):
        return Response(status_code=204)
    img = _job_thumb_image(t)
    if img is None:
        return Response(status_code=204)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return Response(content=buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.post("/api/jobs/cancel")
def cancel_jobs():
    """'Przerwij': stop the running job(s) at the next safe point; our Comfy prompt is removed / interrupted."""
    QUEUE_STATE["stop"] = True
    return {"success": True, "cancelled": JOBS.cancel()}


# Request models
class OpenProjectRequest(BaseModel):
    manifest_path: str


class CreateProjectRequest(BaseModel):
    shot_name: str
    work_dir: str
    beauty_pattern: str
    first_frame: int
    last_frame: int
    plate_w: int
    plate_h: int
    fps: float = 24.0
    colorspace: str = "ACES2065-1"
    source_type: str = "exr_seq"
    bit_depth: int = 16
    backlit_pattern: str = ""
    cleanplate_pattern: str = ""


class UpdatePlateRequest(BaseModel):
    plate_name: str
    pattern: str
    generate_proxies: bool = False
    confirm: bool = False   # beauty replaced by another clip: the objects are deleted (409 + needs_confirm first)


class InspectPathRequest(BaseModel):
    path: str


class PickFolderRequest(BaseModel):
    initial_dir: Optional[str] = ""
    title: Optional[str] = "Wybierz katalog roboczy projektu"


class InspectWorkingDirRequest(BaseModel):
    dir_path: str


class OpenOrCreateProjectRequest(BaseModel):
    work_dir: str
    shot_name: Optional[str] = ""
    plates: Dict[str, str] = {}
    fps: Optional[float] = 24.0
    colorspace: Optional[str] = "ACES2065-1"
    # new shot only: None = keep the frame numbers of the files (e.g. 1001-1100); N = renumber so the shot starts at N
    first_frame: Optional[int] = None
    confirm_beauty_swap: bool = False   # an existing shot with another beauty clip: objects deleted (409 first)


def _activate_project(data: Dict[str, Any]) -> Dict[str, Any]:
    """Store an opened ShotProject in STATE. STATE["manifest"] is the *effective* manifest
    (user manifest + project.json overrides); the manifest file itself is never written."""
    proj: ShotProject = data["shot_project"]
    project = proj.to_dict()
    STATE["shot_project"] = proj
    STATE["project"] = project
    STATE["manifest"] = proj.effective_manifest()
    STATE["manifest_path"] = str(proj.manifest_path.resolve())
    STATE["work_dir"] = str(proj.work_dir)
    STATE["frame_mapper"] = FrameMapper(project["first_frame"], project["last_frame"])
    STATE["coord_transformer"] = CoordTransformer(project["plate_w"], project["plate_h"])
    STATE["comfy_client"] = ComfyClient.from_config()
    STATE.pop("linear_cache", None)
    STATE.pop("display_cache", None)   # Z8 tiles: full-frame display images of the previous project are stale
    STATE["open_id"] = uuid.uuid4().hex   # one open = one id: the page applies its response + WS event once (audit #15)
    try:   # legacy parts (part_of) -> group entities, once, on open (PLAN_GROUP_COMPOSE step 6); never fails the open
        from engine.groups import migrate_part_of
        for d in migrate_part_of(_objects()):
            logger.info(f"Części -> grupa {d['group']}: {', '.join(d['members'])} (wersje całości: {', '.join(d['runs']) or 'brak'})")
    except Exception as e:  # pragma: no cover - a broken old object must not block the project
        logger.warning(f"Migracja części do grup nie powiodła się: {e}")
    _comfy_io_sweep_later(now=True)   # left-overs of earlier sessions / a crash
    return project


def _refresh_manifest_view() -> Dict[str, Any]:
    proj: Optional[ShotProject] = STATE.get("shot_project")
    if proj is None:
        raise HTTPException(status_code=400, detail="Brak otwartego projektu")
    STATE["manifest"] = proj.effective_manifest()
    STATE["project"] = proj.to_dict()
    return STATE["manifest"]


def _plate_size() -> tuple:
    proj: Optional[ShotProject] = STATE.get("shot_project")
    if proj is None:
        raise HTTPException(status_code=400, detail="Brak otwartego projektu")
    return proj.plate_size


@app.get("/api/doctor")
def get_doctor_report():
    doc = EnvironmentDoctor()
    report = doc.run_all_checks()
    data = report.to_dict()
    data["config"] = {
        "comfy_host": doc.config.get("comfy_host", "127.0.0.1"),
        "comfy_port": doc.config.get("comfy_port", 8000),
        "comfy_flavor": doc.config.get("comfy_flavor", "desktop")
    }
    return data


# ----------------------------------------------------------------------------- "Zgłoś problem" (engine/report.py)
class ReportRequest(BaseModel):
    what: str = ""
    steps: str = ""
    email: str = ""
    screenshot: Optional[str] = None            # data:image/png;base64,… of the window (optional)
    context: Dict[str, Any] = Field(default_factory=dict)   # source / error_title / error_text of the error window


class ReportSendRequest(BaseModel):
    id: str
    consent: bool = False


def _report_package(req: ReportRequest):
    from engine import report
    cfg = load_config()
    objs: List[str] = []
    obj_data: List[Dict[str, Any]] = []
    key_prompts: Dict[str, List[str]] = {}
    if STATE.get("work_dir"):
        try:
            store = _objects()
            obj_data = store.list()
            objs = [o["name"] for o in obj_data]
            for n in objs:   # SAM 3.1 prompts typed on keys (the detect prompts are in object.json)
                key_prompts[n] = [k["prompt"] for k in store.keys(n).values() if k.get("prompt")]
        except Exception:
            objs, obj_data, key_prompts = [], [], {}
    anon = report.secrets_of(cfg, STATE, objs, engine_config.REPO_DIR)
    project = report.project_summary(obj_data, key_prompts, (STATE.get("manifest") or {}).get("plates") or {}, anon)
    client = _comfy_client()
    from engine.sysinfo import gpu_info

    def doctor():
        return EnvironmentDoctor().run_all_checks().to_dict()
    pkg = report.build_package(req.model_dump(), version=APP_VERSION, anon=anon, gpu=gpu_info(),
                               comfy=report.comfy_summary(client), doctor=report._doctor_items(doctor),
                               jobs=JOBS.snapshot(), log=report.log_tail(engine_config.REPO_DIR), context=req.context,
                               project=project)
    return pkg, report._screenshot(req.screenshot), report.endpoint(cfg)


@app.post("/api/report/preview")
async def report_preview(req: ReportRequest):
    """The whole package, anonymised, as it will be sent – kept under `id` for /api/report/send."""
    from engine import report
    try:
        pkg, shot, url = await asyncio.get_running_loop().run_in_executor(None, lambda: _report_package(req))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    rid = report.STORE.put(pkg, shot)
    return {"id": rid, "package": pkg, "text": report.preview_text(pkg, shot), "screenshot_kb": len(shot) // 1024 if shot else 0,
            "configured": bool(url)}


@app.post("/api/report/send")
async def report_send(req: ReportSendRequest):
    """Sends exactly the previewed package (only with the user's consent) to the report proxy."""
    from engine import report
    if not req.consent:
        raise HTTPException(status_code=400, detail="Zaznacz zgodę na wysłanie zgłoszenia")
    item = report.STORE.pop(req.id)
    if item is None:
        raise HTTPException(status_code=404, detail="Podgląd zgłoszenia wygasł – kliknij „Pokaż, co zostanie wysłane” jeszcze raz")
    pkg, shot = item
    url = report.endpoint(load_config())
    try:
        res = await asyncio.get_running_loop().run_in_executor(None, lambda: report.send(pkg, shot, url))
    except RuntimeError as e:
        report.STORE.restore(req.id, pkg, shot)   # the user can retry the same package
        raise HTTPException(status_code=502, detail=str(e))
    return res


class ComfyFlavorRequest(BaseModel):
    flavor: str                                   # desktop | git (ComfyUI from git or the portable package)
    comfy_dir: Optional[str] = None               # git / portable: folder with main.py
    comfy_port: Optional[int] = None
    shared_models: Optional[bool] = None          # git: use ComfyUI Desktop's models folder
    autostart: Optional[bool] = None              # start ComfyUI with MatteDesk (comfy_autostart)
    desktop: Optional[Dict[str, Any]] = None      # Desktop: {comfy_dir, models_dir, comfy_port}; "" = autodetect


@app.get("/api/config/comfy")
def get_comfy_config():
    """Doctor: which ComfyUI is used (Desktop / from git), its folders, port and autostart."""
    cfg = load_config()
    local = engine_config._read(engine_config.LOCAL)
    from engine.comfy_portable import kind
    return {"flavor": cfg.get("comfy_flavor"), "kind": kind(cfg), "comfy_dir": cfg.get("comfy_dir"),
            "models_dir": cfg.get("models_dir"),
            "comfy_port": cfg.get("comfy_port"), "git": local.get("comfy_git") or {},
            "desktop": {k: local.get(k) or "" for k in engine_config.DESKTOP_KEYS},
            "desktop_auto": engine_config.desktop_autodetect(),
            "autostart": bool(cfg.get("comfy_autostart", True)),
            "update_check": cfg.get("update_check", True) is not False,
            "app_browser": "edge" if str(cfg.get("app_browser") or "") == "edge" else "default"}


@app.post("/api/config/comfy")
@when_idle("Zmiana ComfyUI")
def set_comfy_config(req: ComfyFlavorRequest):
    """Doctor's switch: ComfyUI Desktop <-> ComfyUI from git. Installs/downloads go to the active one."""
    prof = {k: v for k, v in (("comfy_dir", req.comfy_dir), ("comfy_port", req.comfy_port),
                              ("shared_models", req.shared_models)) if v is not None}
    try:
        if req.desktop is not None:
            engine_config.set_desktop_paths(req.desktop)
        engine_config.set_comfy_flavor(req.flavor, prof or None)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if req.autostart is not None:
        engine_config.write_local({"comfy_autostart": bool(req.autostart)})
    return get_comfy_config()


class WeightsDirRequest(BaseModel):
    path: str = ""          # "" = back to the default (HF_HOME variable / <models_dir>/huggingface)
    move: bool = True       # move the weights already downloaded (hub/) from the old folder


def _dir_gb(p: Path) -> float:
    try:
        return round(sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e9, 2)
    except OSError:
        return 0.0


@app.get("/api/config/weights")
def get_weights_dir():
    """Doctor: where MatteDesk keeps the weights it downloads outside ComfyUI (Hugging Face cache) – the folder, why
    it is that one, its size and the free space of its drive (user decision 2026-11-10)."""
    import shutil as _sh
    cfg = load_config()
    d, src = engine_config.weights_dir(cfg)
    p = Path(d)
    probe = next((q for q in [p, *p.parents] if q.exists()), None)
    free = round(_sh.disk_usage(probe).free / 1e9, 1) if probe else None
    default = engine_config.weights_dir({**cfg, "hf_home": ""})
    return {"path": d, "source": src, "default": default[0], "default_source": default[1],
            "used_gb": _dir_gb(p / "hub") if (p / "hub").is_dir() else 0.0, "free_gb": free,
            "active": os.environ.get("HF_HOME", "").replace("\\", "/") == d}


@app.post("/api/config/weights")
@when_idle("Zmiana folderu wag")
def set_weights_dir(req: WeightsDirRequest):
    """Set the folder (config.local `hf_home`), move what is already downloaded (hub/, xet/) when asked – a move,
    nothing deleted; items that already exist in the new folder stay in the old one – and use it from now on
    (HF_HOME of this process and its workers; a ComfyUI started outside MatteDesk keeps its own variable)."""
    import shutil as _sh
    cfg = load_config()
    old = Path(engine_config.weights_dir(cfg)[0])
    new_raw = (req.path or "").strip()
    if new_raw and not (os.path.isabs(new_raw) or (len(new_raw) > 1 and new_raw[1] == ":")):
        raise HTTPException(status_code=400, detail="Podaj pełną ścieżkę folderu (np. F:/hf_cache)")
    new = Path(engine_config.resolve_path(new_raw)) if new_raw else Path(engine_config.weights_dir({**cfg, "hf_home": ""})[0])
    try:
        new.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise HTTPException(status_code=400, detail=f"Nie można utworzyć folderu {new}: {e}")
    moved, kept = [], []
    if req.move and old.resolve() != new.resolve() and old.is_dir():
        for sub in ("hub", "xet"):
            src = old / sub
            if not src.is_dir():
                continue
            (new / sub).mkdir(parents=True, exist_ok=True)
            for item in src.iterdir():
                dst = new / sub / item.name
                if dst.exists():
                    kept.append(str(item).replace("\\", "/"))
                    continue
                _sh.move(str(item), str(dst))
                moved.append(item.name)
    engine_config.write_local({"hf_home": new_raw})
    engine_config.apply_weights_dir(load_config())
    return {**get_weights_dir(), "moved": moved, "kept_in_old": kept, "old": str(old).replace("\\", "/")}


@app.get("/api/models/removable")
def models_removable():
    """Doctor's 🗑: optional models whose weights are on disk, with every path and its size (engine/model_trash.py)."""
    from engine import model_trash
    return {"models": model_trash.listing(load_config())}


class ModelRemoveRequest(BaseModel):
    key: str


@app.post("/api/models/remove")
@when_idle("Usuwanie modelu")
def models_remove(req: ModelRemoveRequest):
    """Removes ONLY the weights of one optional model (the user confirmed the listed files in the Doctor)."""
    from engine import model_trash
    try:
        return model_trash.remove(load_config(), req.key)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


class UpdateSkipRequest(BaseModel):
    version: str


class UpdateSettingsRequest(BaseModel):
    enabled: bool


@app.get("/api/update")
def update_check(force: bool = False):
    """Newer MatteDesk in the public GitHub releases? (at most once a day unless force; engine/updates.py)"""
    from engine import updates
    return updates.check(APP_VERSION, load_config(), engine_config.REPO_DIR, force=force, save=engine_config.write_local)


@app.post("/api/update/skip")
def update_skip(req: UpdateSkipRequest):
    engine_config.write_local({"update_skip": req.version})
    return {"ok": True}


@app.post("/api/update/settings")
def update_settings(req: UpdateSettingsRequest):
    engine_config.write_local({"update_check": bool(req.enabled)})
    return {"ok": True, "enabled": bool(req.enabled)}


class AppBrowserRequest(BaseModel):
    app_browser: str                              # default (system default browser) | edge


@app.post("/api/config/app_browser")
def set_app_browser(req: AppBrowserRequest):
    """Where the desktop shortcut opens MatteDesk (tools/launch_app.py reads it at the next start)."""
    if req.app_browser not in ("default", "edge"):
        raise HTTPException(status_code=400, detail="app_browser: default | edge")
    engine_config.write_local({"app_browser": req.app_browser})
    return {"ok": True, "app_browser": req.app_browser}


@app.get("/api/update/progress")
def update_progress():
    from engine import updates
    return dict(updates.STATE)


@app.post("/api/update/install")
@when_idle("Aktualizacja MatteDesk")
def update_install():
    """Installer copy only: download the new setup, start it, then stop this server (the setup replaces the files)."""
    from engine import updates
    info = updates.check(APP_VERSION, load_config(), engine_config.REPO_DIR, force=True)
    if not info.get("can_install"):
        raise HTTPException(status_code=409, detail="Brak instalatora do pobrania (kopia z gita: git pull; kopia z ZIP-a: nowy ZIP albo instalator).")

    import threading
    import time as _t

    def work():
        try:
            updates.download_and_run(info["setup"])
        except Exception as e:
            updates.STATE.update(state="failed", error=str(e))
            return
        _t.sleep(2)
        os._exit(0)
    threading.Thread(target=work, daemon=True).start()
    return {"ok": True, "version": info["version"]}


@app.get("/api/comfy/launch")
def comfy_launch_state():
    """State of the ComfyUI start by MatteDesk: idle | starting | running | failed (+ how / error)."""
    from engine import comfy_launch
    return dict(comfy_launch.STATE)


@app.post("/api/comfy/start")
def comfy_start():
    """Doctor button "Uruchom ComfyUI": start the chosen ComfyUI (Desktop app / ComfyUI from git) in the background."""
    from engine import comfy_launch
    return comfy_launch.start_comfy(load_config())


@app.get("/api/comfy/health")
def comfy_health():
    """Banner 'ComfyUI nie odpowiada': up | down | busy + the launch state (polled every few seconds by comfy_watch.js)."""
    from engine import comfy_launch
    cfg = load_config()
    port = int(cfg.get("comfy_port") or 8188)
    own = comfy_launch.owned()
    return {"comfy": comfy_launch.comfy_probe(cfg), "launch": comfy_launch.STATE.get("state", "idle"),
            "local": str(cfg.get("comfy_host") or "127.0.0.1").lower() in comfy_launch._LOCAL_HOSTS,
            "port": port,
            # who owns the process (2026-12-03): MatteDesk restarts / closes only its own server
            "owned": bool(own and int(own.get("port") or 0) == port), "desktop_app": comfy_launch.desktop_app_running(),
            "handover": comfy_launch.STATE.get("handover")}


@app.post("/api/comfy/reload")
def comfy_reload(force: bool = False):
    """Banner button 'Przeładuj ComfyUI': start a closed ComfyUI again; a silent one is closed only when MatteDesk
    started it and the user confirmed (`force=1` after the `busy` answer); someone else's process is never closed."""
    from engine import comfy_launch
    try:
        return comfy_launch.reload_comfy(load_config(), force=force)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/install/progress")
def install_progress():
    """Live state of the running "Zainstaluj" (step, file, done/total bytes) - the Doctor polls it for the progress bar."""
    from engine import installer
    return dict(installer.PROGRESS)


@app.post("/api/install/{what}")
@when_idle("Instalacja")
def install_component(what: str):
    """Doctor's "Zainstaluj" button (user-triggered): our Comfy node packages, third-party packs, weights, CoTracker3."""
    from engine import installer, tools_install
    cfg = load_config()
    installer.progress_begin(what)
    try:
        tools_install.prepare_env(cfg)   # git / ffmpeg installed by the Doctor -> on PATH for git clone, pip git+https
        if what in tools_install.TOOLS:
            res = tools_install.install_tool(cfg, what)
        elif what == "restart_comfy":
            res = installer.restart_comfy(cfg)
        elif what == "nodes":
            res = installer.install_nodes(cfg)
        elif what == "cotracker":
            res = installer.install_cotracker(cfg)
        elif what == "vitmatte":
            res = installer.install_vitmatte(cfg)
        elif what == "birefnet":
            res = installer.install_birefnet(cfg)
        elif what == "sapiens2":
            res = installer.install_sapiens2(cfg)
        elif what == "sapiens2_pose":
            res = installer.install_sapiens2(cfg, pose=True)
        elif what == "ltx":
            res = installer.install_ltx(cfg)
        elif what == "videomama":
            res = installer.install_videomama(cfg)
        elif what in ("sam3", "matanyone2_weights", "lama") or what in installer.HF_FOLDERS:
            res = installer.install_model(cfg, what)
        elif what in installer.INSTALL_ACTIONS:      # Cleanup 3D: flux3_klein | klein_restore_lora | qwen21 | colmap
            res = installer.INSTALL_ACTIONS[what](cfg)
        elif what in installer.GIT_NODE_PACKS:
            res = installer.install_git_node(cfg, what)
        else:
            installer.progress_end(False, "unknown")
            raise HTTPException(status_code=404, detail="ffmpeg | git | nodes | cotracker | vitmatte | birefnet | sapiens2 | sapiens2_pose | ltx | videomama | sam3 | matanyone2_weights | lama | flux3_klein | klein_restore_lora | qwen21 | colmap | matanyone2_node | inpaint_nodes | vhs_nodes | restart_comfy")
    except HTTPException:
        raise
    except Exception as e:  # report, the doctor re-checks afterwards
        installer.progress_end(False, str(e))
        raise HTTPException(status_code=400, detail=str(e))
    installer.progress_end(bool(res.get("success", True)))
    if res.get("restart_comfy") and res.get("success", True):
        installer.mark_pending_restart(what)
    return res


@app.post("/api/project/open")
@when_idle("Otwarcie projektu")
async def open_project(req: OpenProjectRequest):
    creator = ProjectCreator()
    try:
        data = creator.init_project_from_manifest(req.manifest_path)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    manifest = data["manifest"]
    project = _activate_project(data)
    _remember_work_dir(Path(req.manifest_path).resolve().parent)
    first_f = project["first_frame"]
    last_f = project["last_frame"]

    await ws_manager.broadcast({
        "type": "project_opened",
        "open_id": STATE["open_id"],
        "shot": manifest.get("shot"),
        "first_frame": first_f,
        "last_frame": last_f
    })

    return {
        "success": True,
        "project": data["project"],
        "manifest": manifest,
        "work_dir": data["work_dir"],
        "open_id": STATE["open_id"]
    }


@app.post("/api/project/new")
@when_idle("Nowy projekt")
async def create_new_project(req: CreateProjectRequest):
    creator = ProjectCreator()
    manifest_file = Path(req.work_dir) / f"shot_manifest_{req.shot_name}.json"
    if manifest_file.exists():
        raise HTTPException(status_code=409, detail="Manifest ujęcia już istnieje – otwórz go zamiast tworzyć nowy (manifest jest tylko do odczytu)")
    creator.create_manifest(
        shot_name=req.shot_name,
        work_dir=req.work_dir,
        beauty_pattern=req.beauty_pattern,
        first_frame=req.first_frame,
        last_frame=req.last_frame,
        plate_w=req.plate_w,
        plate_h=req.plate_h,
        fps=req.fps,
        colorspace=req.colorspace,
        source_type=req.source_type,
        bit_depth=req.bit_depth,
        backlit_pattern=req.backlit_pattern,
        cleanplate_pattern=req.cleanplate_pattern
    )

    data = creator.init_project_from_manifest(manifest_file)
    project = _activate_project(data)
    _remember_work_dir(req.work_dir)

    return {"success": True, "manifest_path": str(manifest_file), "project": project}


try:
    import tkinter as tk
    from tkinter import filedialog
except ImportError:
    tk = None
    filedialog = None


@app.post("/api/dialog/pick_folder")
async def pick_folder_dialog(req: PickFolderRequest):
    loop = asyncio.get_running_loop()
    def _ask():
        if not filedialog or not tk:
            return ""
        try:
            root = tk.Tk()
            root.withdraw()
            root.attributes('-topmost', True)
            init_d = req.initial_dir if req.initial_dir and Path(req.initial_dir).exists() else None
            folder = filedialog.askdirectory(title=req.title, initialdir=init_d)
            root.destroy()
            return folder or ""
        except Exception as e:
            logger.warning(f"Native folder dialog error: {e}")
            return ""
    folder = await loop.run_in_executor(None, _ask)
    return {"folder": folder.replace("\\", "/")}


class PickFileRequest(BaseModel):
    initial_dir: Optional[str] = ""
    title: Optional[str] = "Choose a file"
    kind: Optional[str] = ""   # "manifest" = Projekt → Otwórz…; "save_manifest" = Zapisz jako… (UI v4, user 2026-12-05)
    initial_file: Optional[str] = ""   # save_manifest: the proposed file name


@app.post("/api/dialog/pick_file")
async def pick_file_dialog(req: PickFileRequest):
    """Native file picker (a single image / video: target background BG, MP4 plates); "" when cancelled."""
    loop = asyncio.get_running_loop()
    def _ask():
        if not filedialog or not tk:
            return ""
        try:
            root = tk.Tk()
            root.withdraw()
            root.attributes('-topmost', True)
            init_d = req.initial_dir if req.initial_dir and Path(req.initial_dir).exists() else None
            if req.kind == "save_manifest":   # a save dialog: folder + file name of the copy's manifest at once
                path = filedialog.asksaveasfilename(title=req.title, initialdir=init_d, initialfile=req.initial_file or "",
                                                    defaultextension=".json",
                                                    filetypes=[("Manifest ujęcia", "shot_manifest_*.json"), ("JSON", "*.json")])
                root.destroy()
                return path or ""
            types = ([("Manifest ujęcia", "shot_manifest_*.json"), ("Projekt MatteDesk", "project.json"), ("JSON", "*.json")]
                     if req.kind == "manifest" else
                     [("Images / video", "*.exr *.png *.jpg *.jpeg *.tif *.tiff *.dpx *.mp4 *.mov *.mxf *.avi *.mkv")])
            path = filedialog.askopenfilename(title=req.title, initialdir=init_d, filetypes=types + [("All files", "*.*")])
            root.destroy()
            return path or ""
        except Exception as e:
            logger.warning(f"Native file dialog error: {e}")
            return ""
    path = await loop.run_in_executor(None, _ask)
    return {"path": path.replace("\\", "/")}


@app.post("/api/project/inspect_working_dir")
def inspect_working_dir_endpoint(req: InspectWorkingDirRequest):
    info = ProjectCreator.inspect_working_dir(req.dir_path)
    return {"success": True, "info": info}


# ---- scan / recover a moved work folder (api/project_scan.py, 2026-11-24)
from api.project_scan import make as _make_project_scan   # noqa: E402
_r, _ = _make_project_scan(when_idle=when_idle)
app.include_router(_r)


def _open_work_dir(req: OpenOrCreateProjectRequest) -> Dict[str, Any]:
    """Open the shot in `req.work_dir` (manifest found -> read only, plates that differ -> project.json) or create
    a new manifest (wizard). Activates the project in STATE and returns the opened data. Shared by the
    open_or_create endpoint and the startup reopen of the last project."""
    work_p = Path(req.work_dir)
    if not work_p.exists():
        work_p.mkdir(parents=True, exist_ok=True)

    creator = ProjectCreator()
    inspection = creator.inspect_working_dir(work_p)

    if inspection.get("manifest_found"):
        # Existing manifest = user input, read-only. Plates given in the form that differ from
        # the manifest are stored as project overrides in project.json.
        manifest_file = Path(inspection["manifest_path"])
        data = creator.init_project_from_manifest(manifest_file)
        proj: ShotProject = data["shot_project"]
        manifest_plates = proj.manifest.get("plates") or {}
        new_beauty = (req.plates.get("beauty") or "").strip()
        if new_beauty and beauty_swap.is_swap(proj, new_beauty, proj.work_dir):
            # another beauty clip (user decision 2026-12-08): objects deleted after the user's yes, new range / size
            if not req.confirm_beauty_swap and beauty_swap.needs_confirm(proj):
                raise HTTPException(status_code=409, detail={"needs_confirm": True, "beauty_swap": beauty_swap.plan(proj)})
            vinfo: Dict[str, Any] = {}
            if is_video_file(new_beauty):
                vinfo = video_to_sequence(new_beauty, proj.work_dir, int(proj.manifest.get("first", 1)))
                new_beauty = vinfo["pattern"]
            binfo = MediaInspector.resolve_sequence_pattern(new_beauty)
            if not binfo.get("frame_count"):
                raise HTTPException(status_code=400, detail=f"Beauty: brak klatek w {new_beauty}")
            beauty_swap.apply(proj, binfo.get("pattern", new_beauty), {**vinfo, **{k: v for k, v in binfo.items() if v is not None}})
            manifest_plates = {**manifest_plates, "beauty": proj.effective_manifest()["plates"]["beauty"]}
            req.plates = {k: v for k, v in req.plates.items() if k != "beauty"}
        for k, v in req.plates.items():
            if v and v.strip():
                v = v.strip()
                if k != "bg" and is_video_file(v):   # video plate -> decoded sequence in the work folder
                    v = video_to_sequence(v, proj.work_dir, int(proj.manifest.get("first", 1)))["pattern"]
                resolved = MediaInspector.resolve_sequence_pattern(v).get("pattern", v)
                if manifest_plates.get(k) != resolved:
                    # 2026-10-23: form fields left over from SH010 were saved into the sh060 project
                    _reject_aux_mismatch(k, resolved, proj.effective_manifest())
                    proj.set_plate(k, resolved)
        data["manifest"] = proj.effective_manifest()
    else:
        beauty_raw = req.plates.get("beauty", "").strip()
        if not beauty_raw:
            raise HTTPException(status_code=400, detail="Beauty Plate is required to initialize project")

        shot_name = req.shot_name.strip() or work_p.name or "SHOT"
        if Path(beauty_raw).suffix.lower() in VIDEO_EXT and Path(beauty_raw).is_file():
            # video -> sequence in the shot work folder (ffmpeg), bit depth from the header (SPEC 1.0)
            from engine.project import work_subdir_name
            beauty_info = video_to_sequence(beauty_raw, work_p / work_subdir_name(),
                                            req.first_frame if req.first_frame is not None else 1)
            if not req.fps or req.fps == 24.0:
                req.fps = beauty_info["fps"]
            if not req.colorspace or req.colorspace == "ACES2065-1":
                req.colorspace = beauty_info.get("colorspace", "sRGB")
        else:
            beauty_info = MediaInspector.resolve_sequence_pattern(beauty_raw)
        beauty_pat = beauty_info.get("pattern", beauty_raw)

        first_f = beauty_info.get("first_frame", 1)
        last_f = beauty_info.get("last_frame", 100)
        src_first = first_f   # frame numbers of the files on disk
        if req.first_frame is not None and int(req.first_frame) != first_f and beauty_info.get("frame_count", 0) > 1:
            if int(req.first_frame) < 0:
                raise HTTPException(status_code=400, detail="Pierwsza klatka nie może być ujemna")
            from engine.project import work_subdir_name
            beauty_pat = renumber_sequence(beauty_pat, first_f, last_f, int(req.first_frame),
                                           work_p / work_subdir_name() / "source" /
                                           f"beauty_from{int(req.first_frame)}")["pattern"]
            first_f, last_f = int(req.first_frame), int(req.first_frame) + last_f - first_f
        plate_w = beauty_info.get("width")
        plate_h = beauty_info.get("height")
        if not plate_w or not plate_h:
            raise HTTPException(status_code=400, detail="Nie udało się odczytać rozdzielczości plate'u beauty – podaj ją ręcznie")
        colorspace = req.colorspace or beauty_info.get("colorspace", "ACES2065-1")
        source_type = beauty_info.get("source_type", "exr_seq")
        bit_depth = beauty_info.get("bit_depth", 16)

        def _aux_video_seq(pat: str) -> str:   # aux plate given as a video -> decoded sequence, beauty frame numbers
            if not is_video_file(pat):
                return pat
            from engine.project import work_subdir_name
            return video_to_sequence(pat, work_p / work_subdir_name(), int(first_f))["pattern"]

        def _aux_seq(name: str, pat: str) -> str:
            """Aux plate -> sequence pattern; numbered like the beauty files -> renumbered with the same shift."""
            if is_video_file(pat):
                return _aux_video_seq(pat)
            info = MediaInspector.resolve_sequence_pattern(pat)
            pat = info.get("pattern", pat)
            if first_f != src_first and info.get("frame_count", 0) > 1 and info.get("first_frame") == src_first:
                from engine.project import work_subdir_name
                pat = renumber_sequence(pat, src_first, int(info["last_frame"]), first_f,
                                        work_p / work_subdir_name() / "source" / f"{name}_from{first_f}")["pattern"]
            return pat

        cleanplate_pat = req.plates.get("cleanplate", "").strip()
        if cleanplate_pat:
            cleanplate_pat = _aux_seq("cleanplate", cleanplate_pat)

        backlit_pat = req.plates.get("backlit", "").strip()
        if backlit_pat:
            backlit_pat = _aux_seq("backlit", backlit_pat)
        for k, pat in (("cleanplate", cleanplate_pat), ("backlit", backlit_pat)):
            _reject_aux_mismatch(k, pat, {"plate_w": plate_w, "plate_h": plate_h})

        creator.create_manifest(
            shot_name=shot_name,
            work_dir=str(work_p),
            beauty_pattern=beauty_pat,
            first_frame=first_f,
            last_frame=last_f,
            plate_w=plate_w,
            plate_h=plate_h,
            fps=req.fps or 24.0,
            colorspace=colorspace,
            source_type=source_type,
            bit_depth=bit_depth,
            backlit_pattern=backlit_pat,
            cleanplate_pattern=cleanplate_pat,
            source_first_frame=src_first
        )

        manifest_file = work_p / f"shot_manifest_{shot_name}.json"
        data = creator.init_project_from_manifest(manifest_file)
        depth_pat = req.plates.get("depth", "").strip()
        if depth_pat:
            depth_pat = _aux_seq("depth", depth_pat)
            data["shot_project"].set_plate("depth", depth_pat)
            data["manifest"] = data["shot_project"].effective_manifest()

    data["project"] = _activate_project(data)
    return data


def _remember_work_dir(work_dir) -> None:
    """Last / recent shot folders -> config.local.json (this machine). Never fails the open."""
    try:
        engine_config.remember_work_dir(str(work_dir))
    except Exception as e:  # pragma: no cover - disk / permission problems only
        logger.warning(f"Could not save the last project in config.local.json: {e}")


def _reopen_last_project() -> Optional[str]:
    """Startup: reopen `last_work_dir` from config.local.json (if it still has a shot manifest). Reads only;
    an error is logged, never raised."""
    try:
        last = engine_config.load_config().get("last_work_dir") or ""
        if not last or STATE.get("project"):
            return None
        wd = Path(last)
        if not wd.is_dir() or not any(wd.glob("shot_manifest_*.json")):
            logger.warning(f"Last project {last}: folder or shot_manifest_*.json missing - skipped")
            return None
        _open_work_dir(OpenOrCreateProjectRequest(work_dir=last, plates={}))
        logger.info(f"Otwarto ostatni projekt: {last}")
        return last
    except Exception as e:
        detail = getattr(e, "detail", None) or e
        logger.warning(f"Could not reopen the last project: {detail}")
        return None


@app.post("/api/project/open_or_create")
@when_idle("Otwarcie projektu")
async def open_or_create_project(req: OpenOrCreateProjectRequest):
    data = _open_work_dir(req)
    _remember_work_dir(req.work_dir)
    manifest = data["manifest"]
    project = data["project"]
    first_f = project["first_frame"]
    last_f = project["last_frame"]

    await ws_manager.broadcast({
        "type": "project_opened",
        "open_id": STATE["open_id"],
        "shot": manifest.get("shot"),
        "first_frame": first_f,
        "last_frame": last_f
    })

    return {
        "success": True,
        "project": project,
        "manifest": manifest,
        "work_dir": data["work_dir"],
        "open_id": STATE["open_id"]
    }


@app.get("/api/project/recent")
def get_recent_projects():
    """Recently opened shot folders (config.local.json, newest first) for the project dialog."""
    cfg = engine_config.load_config()
    recent = [d for d in (cfg.get("recent_work_dirs") or []) if isinstance(d, str) and d]
    return {"last_work_dir": cfg.get("last_work_dir") or "",
            "recent": [{"work_dir": d, "exists": Path(d).is_dir()} for d in recent[:engine_config.RECENT_MAX]]}


# ---- „Projekt → Zapisz / Zapisz jako…” (api/project_save.py, UI v4 2026-12-04)
from api.project_save import make as _make_project_save   # noqa: E402
_r, _ = _make_project_save(when_idle=when_idle, get_project=lambda: STATE.get("shot_project"), jobs=JOBS)
app.include_router(_r)


@app.get("/api/project/current")
def get_current_project():
    if not STATE["project"]:
        return {"loaded": False}
    return {
        "loaded": True,
        "project": STATE["project"],
        "manifest": STATE["manifest"],
        "work_dir": STATE["work_dir"],
        "open_id": STATE.get("open_id")
    }


@app.post("/api/project/generate_proxies")
@long_job("Proxy ({plate})")
async def generate_proxies(plate: str = "beauty", max_side: int = 1920):
    if not STATE["manifest"]:
        raise HTTPException(status_code=400, detail="No project loaded")

    manifest = STATE["manifest"]
    plates = manifest.get("plates", {})
    plate_pattern = plates.get(plate)
    if not plate_pattern:
        raise HTTPException(status_code=400, detail=f"Plate '{plate}' has no path pattern in manifest")

    first_f = manifest.get("first", 1)
    last_f = manifest.get("last", 100)
    colorspace = manifest.get("colorspace", "ACES2065-1")
    proxy_dir = Path(STATE["work_dir"]) / "proxy" / plate

    loop = asyncio.get_running_loop()
    if is_video_file(plate_pattern):
        # projects saved before 0.32 kept the video path itself as the plate -> decode it now and keep the sequence
        plate_pattern = (await loop.run_in_executor(
            None, lambda: video_to_sequence(plate_pattern, STATE["work_dir"], int(first_f))))["pattern"]
        STATE["shot_project"].set_plate(plate, plate_pattern)
        _refresh_manifest_view()

    def on_progress(done: int, total: int):
        JOBS.progress(done, total)
        asyncio.run_coroutine_threadsafe(
            ws_manager.broadcast({
                "type": "proxy_progress",
                "done": done,
                "total": total,
                "plate": plate
            }),
            loop
        )

    proxies = await loop.run_in_executor(
        None,
        lambda: ProxyGenerator.generate_plate_proxies(
            plate_pattern=plate_pattern,
            first_frame=first_f,
            last_frame=last_f,
            output_dir=proxy_dir,
            colorspace=colorspace,
            max_side=max_side,
            progress_cb=on_progress,
            exposure=_exposure_of(plate)
        )
    )

    return {"success": True, "rendered_count": len(proxies), "proxy_dir": str(proxy_dir)}


def _exposure_of(plate: str) -> Tuple[float, float]:
    """(EV, gamma) of a plate of the open project (engine/exposure.py)."""
    from engine.exposure import get
    return get(STATE.get("manifest"), plate)


def _is_aux_plate(name: str) -> bool:
    return name.startswith(("cleanplate", "clean_plate", "backlit"))


def _aux_mismatch(name: str, pattern: str, manifest: Dict[str, Any]) -> Optional[str]:
    """Reason a backlit / clear plate cannot be used (resolution != beauty), None = fine / not an aux plate."""
    if not _is_aux_plate(name) or not manifest.get("plate_w") or not manifest.get("plate_h"):
        return None
    from engine.pipeline import aux_plate_mismatch
    return aux_plate_mismatch(pattern, int(manifest["plate_w"]), int(manifest["plate_h"]))


def _reject_aux_mismatch(name: str, pattern: str, manifest: Dict[str, Any]) -> None:
    """400 when a backlit / clear plate is not the beauty's resolution (plate from another shot)."""
    why = _aux_mismatch(name, pattern, manifest) if pattern else None
    if why:
        raise HTTPException(status_code=400, detail=(
            f"{name}: rozdzielczość {why} – to plate z innego ujęcia "
            "(backlit / clear plate muszą być z tej samej kamery i rozdzielczości)"))


def _plate_content(name: str, pattern: str, beauty: str, work_dir: Optional[str]) -> Dict[str, Any]:
    """Stage 0: the content check of a backlit / clear plate (engine/plate_match.py) – {content, content_note}."""
    from engine import plate_match as pm
    if not pm.is_checked(name) or not beauty or not work_dir or _aux_mismatch(name, pattern, STATE.get("manifest") or {}):
        return {}
    try:
        r = pm.ensure(Path(work_dir), beauty, pattern)
    except Exception as e:   # never breaks the plates list
        return {"content": {"state": "unknown", "why": str(e)}, "content_note": None}
    if r is None:
        return {"content": {"state": "pending"}, "content_note": "… sprawdzam zgodność z beauty"}
    return {"content": r, "content_note": pm.describe(r)}


@app.get("/api/project/plates")
def get_project_plates():
    if not STATE.get("manifest"):
        raise HTTPException(status_code=400, detail="Brak otwartego projektu")

    manifest = STATE["manifest"]
    plates = manifest.get("plates", {})
    shot = manifest.get("shot", "unknown")
    work_dir = STATE.get("work_dir")

    labels = {
        "beauty": "Beauty Plate",
        "cleanplate": "Clean Plate",
        "clean_plate": "Clean Plate",
        "backlit": "Backlit Plate",
        "depth": "Depth Plate",
        "bg": "Tło docelowe (BG, podgląd compu)"
    }

    results = []
    for name, pattern in plates.items():
        pattern_str = pattern or ""
        exists = False
        frame_count = 0
        if pattern_str:
            info = MediaInspector.resolve_sequence_pattern(pattern_str)
            exists = info.get("exists", False)
            frame_count = info.get("frame_count", 0)

        proxy_dir = Path(work_dir) / "proxy" / name if work_dir else None
        proxy_count = len(list(proxy_dir.glob("p_*.jpg"))) if proxy_dir and proxy_dir.is_dir() else 0

        results.append({
            "name": name,
            "label": labels.get(name, name),
            "pattern": pattern_str,
            "exists": exists,
            "frame_count": frame_count,
            "proxy_count": proxy_count,
            "is_primary": (name == "beauty"),
            # backlit / clear plate of another resolution = a wrong plate, not used by any stage (engine/pipeline.py)
            "mismatch": _aux_mismatch(name, pattern_str, manifest) if exists else None,
            # ... and its CONTENT against the beauty (engine/plate_match.py, 2026-11-06): ok / shifted / other shot,
            # computed once in the background (None = being checked); BG / depth are other images by design
            **(_plate_content(name, pattern_str, plates.get("beauty") or "", work_dir) if exists else {}),
        })

    return {"success": True, "shot": shot, "plates": results}


class PlateContentRequest(BaseModel):
    action: str                          # remeasure


@app.post("/api/project/plate/{name}/content")
def plate_content_action(name: str, req: PlateContentRequest):
    """Stage 0, the content check of a backlit / clear plate (NEXT_STEPS 5): „↻ zmierz ponownie” drops the stored result
    (measured again in the background). The result is a warning only – the plate is always used. Written to <work>/matte_desk/plate_match.json – never the shot manifest."""
    from engine import plate_match as pm
    m = STATE.get("manifest")
    if not m or not STATE.get("work_dir"):
        raise HTTPException(status_code=400, detail="Brak otwartego projektu")
    plates = m.get("plates", {})
    pattern = plates.get(name) or ""
    if not pattern or not pm.is_checked(name):
        raise HTTPException(status_code=404, detail=f"{name}: brak backlitu / clear plate'u o tej nazwie")
    work = Path(STATE["work_dir"])
    if req.action == "remeasure":
        pm.forget(work, pattern)
    else:
        raise HTTPException(status_code=400, detail="action: remeasure")
    return {"success": True, **_plate_content(name, pattern, plates.get("beauty") or "", str(work))}


@app.post("/api/project/plate/inspect")
def inspect_plate_path(req: InspectPathRequest):
    info = MediaInspector.resolve_sequence_pattern(req.path)
    return {"success": True, "info": info}


@app.post("/api/project/plate/update")
@long_job("Plate: dekodowanie / proxy")
async def update_project_plate(req: UpdatePlateRequest):
    if not STATE.get("manifest"):
        raise HTTPException(status_code=400, detail="Brak otwartego projektu")

    plate_name = req.plate_name.strip()
    if not plate_name:
        raise HTTPException(status_code=400, detail="Nazwa warstwy nie może być pusta")

    pattern = req.pattern.strip()
    m0 = STATE["manifest"]
    proj_now: ShotProject = STATE["shot_project"]
    # another beauty clip (user decision 2026-12-08): every object is deleted, the timeline takes the new clip's range
    swap = plate_name == "beauty" and beauty_swap.is_swap(proj_now, pattern, STATE["work_dir"])
    if swap and not req.confirm and beauty_swap.needs_confirm(proj_now):
        raise HTTPException(status_code=409, detail={"needs_confirm": True, "beauty_swap": beauty_swap.plan(proj_now)})
    vinfo: Dict[str, Any] = {}
    if plate_name != "bg" and is_video_file(pattern) and STATE.get("work_dir"):
        # plates are always sequences (proxies, QA, Comfy): a video is decoded once into <work>/source/<name>/
        first_v = int(m0.get("first", 1))
        vinfo = await asyncio.get_running_loop().run_in_executor(
            None, lambda: video_to_sequence(pattern, STATE["work_dir"], first_v))
        pattern = vinfo["pattern"]
    info = MediaInspector.resolve_sequence_pattern(pattern)
    if swap:
        res = beauty_swap.apply(proj_now, info.get("pattern", pattern), {**vinfo, **{k: v for k, v in info.items() if v is not None}})
        project = _activate_project({"shot_project": proj_now})   # new range / size / open id, objects gone
        manifest = STATE["manifest"]
        await ws_manager.broadcast({"type": "project_opened", "open_id": STATE["open_id"], "shot": manifest.get("shot"),
                                    "first_frame": project["first_frame"], "last_frame": project["last_frame"]})
        return {"success": True, "plate_name": plate_name, "pattern": manifest["plates"].get("beauty"),
                "manifest": manifest, "rendered_proxies": 0, "info": info, "beauty_swap": res,
                "opened": {"success": True, "project": project, "manifest": manifest,
                           "work_dir": str(proj_now.work_dir), "open_id": STATE["open_id"]}}
    if _is_aux_plate(plate_name) and info.get("width") and info.get("height") and m0.get("plate_w") and \
            (int(info["width"]), int(info["height"])) != (int(m0["plate_w"]), int(m0["plate_h"])):
        # 2026-10-17: SH010 4096x2731 plates set in a 1440x2560 project broke QA of every stage
        raise HTTPException(status_code=400, detail=(
            f"{plate_name}: rozdzielczość {info['width']}x{info['height']} ≠ beauty {m0['plate_w']}x{m0['plate_h']} – "
            "to plate z innego ujęcia (backlit / clear plate muszą być z tej samej kamery i rozdzielczości)"))
    # Plates added in the tool go to project.json – the shot manifest is never written.
    STATE["shot_project"].set_plate(plate_name, info.get("pattern", pattern))
    manifest = _refresh_manifest_view()

    # Broadcast updated plates to all connected clients
    await ws_manager.broadcast({
        "type": "plates_updated",
        "shot": manifest.get("shot"),
        "plates": manifest.get("plates", {})
    })

    rendered_proxies = 0
    resolved_pat = manifest.get("plates", {}).get(plate_name, "")
    # the target background ("bg") is fitted per frame on demand (single image / sequence / video), no plate proxies
    if req.generate_proxies and resolved_pat and STATE.get("work_dir") and plate_name != "bg":
        first_f = manifest.get("first", 1)
        last_f = manifest.get("last", 100)
        colorspace = manifest.get("colorspace", "ACES2065-1")
        proxy_dir = Path(STATE["work_dir"]) / "proxy" / plate_name
        loop = asyncio.get_running_loop()
        proxies = await loop.run_in_executor(
            None,
            lambda: ProxyGenerator.generate_plate_proxies(
                plate_pattern=resolved_pat,
                first_frame=first_f,
                last_frame=last_f,
                output_dir=proxy_dir,
                colorspace=colorspace,
                exposure=_exposure_of(plate_name)
            )
        )
        rendered_proxies = len(proxies)

    return {
        "success": True,
        "plate_name": plate_name,
        "pattern": resolved_pat,
        "manifest": manifest,
        "rendered_proxies": rendered_proxies,
        "info": info
    }


@app.delete("/api/project/plate/{plate_name}")
@when_idle("Usunięcie plate'u")
async def delete_project_plate(plate_name: str):
    if not STATE.get("manifest"):
        raise HTTPException(status_code=400, detail="Brak otwartego projektu")

    if plate_name.lower() == "beauty":
        raise HTTPException(status_code=400, detail="Nie można usunąć głównej warstwy beauty")

    # Plate hidden / removed in project.json only; the manifest file stays untouched.
    STATE["shot_project"].remove_plate(plate_name)
    manifest = _refresh_manifest_view()

    await ws_manager.broadcast({
        "type": "plates_updated",
        "shot": manifest.get("shot"),
        "plates": manifest.get("plates", {})
    })

    return {"success": True, "manifest": manifest}


def _beauty_proxy_size() -> Tuple[int, int]:
    """(w, h) of the beauty proxy = the size every preview layer is drawn at (read from a proxy file, cached)."""
    key = STATE.get("work_dir")
    cached = STATE.get("beauty_proxy_size")
    if cached and cached[0] == key:
        return cached[1]
    m = STATE.get("manifest") or {}
    first = int(m.get("first", 1))
    try:
        img = cv2.imread(str(_proxy_path("beauty", first)), cv2.IMREAD_COLOR)
    except HTTPException:
        img = None
    if img is not None:
        size = (int(img.shape[1]), int(img.shape[0]))
    else:
        w, h = _plate_size()
        s = min(1920.0 / w, 1920.0 / h, 1.0)
        size = (max(1, round(w * s)), max(1, round(h * s)))
    STATE["beauty_proxy_size"] = (key, size)
    return size


def _bg_proxy_path(frame_num: int) -> Path:
    """Target background (plate role "bg", preview only): single image / sequence / video fitted to the beauty proxy."""
    from engine import bgplate
    manifest = STATE.get("manifest") or {}
    pattern = (manifest.get("plates") or {}).get(bgplate.BG_PLATE, "")
    if not pattern:
        raise HTTPException(status_code=404, detail="Brak tła docelowego (BG) – dodaj je w ⚙️ Plate'y")
    try:
        return bgplate.proxy_path(Path(STATE["work_dir"]), pattern, frame_num, int(manifest.get("first", 1)),
                                  _beauty_proxy_size(), manifest.get("colorspace", "ACES2065-1"))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


def _plate_name_or_400(plate: str) -> str:
    """A plate role from a query / path parameter builds file paths (`proxy/<plate>/`): letters, digits, `_`, `-` only
    (audit 2026-11-02 #8)."""
    from engine.objects import _NAME
    if not _NAME.match(plate or ""):
        raise HTTPException(status_code=400, detail=f"Nieprawidłowa nazwa plate'u: {plate!r}")
    return plate


def _proxy_path(plate: str, frame_num: int) -> Path:
    """Proxy JPEG of a plate frame, rendered on demand (like the old /api/frame)."""
    if plate == "bg":
        return _bg_proxy_path(frame_num)
    _plate_name_or_400(plate)
    proxy_file = _fresh_proxy(plate, frame_num)
    if proxy_file is None:
        raise HTTPException(status_code=404, detail=f"Proxy frame {frame_num} not found for plate '{plate}'")
    return proxy_file


def _fresh_proxy(plate: str, frame_num: int) -> Optional[Path]:
    """The cached proxy JPEG of a plate frame, rendered again when its source frame is newer (2026-11-10: a new Cleanup
    run points the plate „cleaned” at another version / rewrites it, and the view kept showing the first run's proxies).
    A proxy whose source is gone is kept. None = no proxy and no source."""
    return _fresh_proxy_of(Path(STATE["work_dir"]), STATE.get("manifest") or {}, plate, frame_num)


_PROXY_LOCKS = [threading.Lock() for _ in range(64)]   # by frame: the view and the background pass never write one file twice


def _fresh_proxy_of(work_dir: Path, manifest: Dict[str, Any], plate: str, frame_num: int) -> Optional[Path]:
    """_fresh_proxy for a given project (the background pass keeps its project when another one is opened)."""
    with _PROXY_LOCKS[frame_num % len(_PROXY_LOCKS)]:
        return _fresh_proxy_locked(work_dir, manifest, plate, frame_num)


def _fresh_proxy_locked(work_dir: Path, manifest: Dict[str, Any], plate: str, frame_num: int) -> Optional[Path]:
    proxy_file = work_dir / "proxy" / plate / f"p_{frame_num:04d}.jpg"
    pattern = manifest.get("plates", {}).get(plate, "")
    src = ProxyGenerator.resolve_frame_path(pattern, frame_num) if pattern else None
    src_ok = bool(src) and src.exists()
    from engine.exposure import NEUTRAL, get as get_exposure
    exposure = get_exposure(manifest, plate)
    # 2026-11-11: "newer than the source" was not enough – switching back to an OLDER version (v002 after v004) kept
    # the newer version's proxies. A sidecar names the source file (path + mtime) the proxy was made from.
    side = proxy_file.with_suffix(".src")
    ident = ProxyGenerator.proxy_ident(src, exposure) if src_ok else ""
    if proxy_file.exists():
        if not src_ok:
            return proxy_file
        try:
            made = side.read_text(encoding="utf-8")
        except OSError:
            made = None
        if made == ident or (made is None and exposure == NEUTRAL and proxy_file.stat().st_mtime >= src.stat().st_mtime):
            return proxy_file
    if src_ok:
        ProxyGenerator.render_proxy_file(source_frame_path=src, dest_proxy_path=proxy_file,
                                         colorspace=manifest.get("colorspace", "ACES2065-1"), exposure=exposure)   # + sidecar
    return proxy_file if proxy_file.exists() else None


def _aligned_proxy_path(plate: str, frame_num: int) -> Path:
    """Proxy of an auxiliary plate warped by its alignment report (Align_<plate>.json) – the 'po dopasowaniu'
    preview (SPEC 4a pkt 2) without writing the <plate>_align sequence. Cached next to the proxies, invalidated when
    the report is newer. Transforms are measured in plate px and rescaled to the proxy."""
    work_dir = Path(STATE["work_dir"])
    json_path = work_dir / "align" / f"Align_{plate}.json"
    if not json_path.exists():
        raise HTTPException(status_code=404, detail=f"Brak pomiaru dopasowania dla '{plate}' – najpierw „Zmierz dopasowanie”")
    out_dir = work_dir / "proxy" / f"{plate}_aligned_preview"
    out = out_dir / f"p_{frame_num:04d}.jpg"
    src_path = _proxy_path(plate, frame_num)      # made again after an exposure change: the preview follows it
    if out.exists() and out.stat().st_mtime >= max(json_path.stat().st_mtime, src_path.stat().st_mtime):
        return out
    from engine.align import AlignmentReport, PlateWarper
    report = AlignmentReport.from_dict(json.loads(json_path.read_text(encoding="utf-8")))
    fres = next((f for f in report.frames if f.frame == frame_num), None)
    src = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
    if src is None:
        raise HTTPException(status_code=404, detail="Brak proxy")
    if fres is None:
        raise HTTPException(status_code=404, detail=f"Klatka {frame_num} poza zakresem pomiaru (F{report.frame_range[0]}–F{report.frame_range[1]})")
    w, _h = _plate_size()
    sc = src.shape[1] / float(w)
    import copy
    fr = copy.deepcopy(fres)
    fr.dx, fr.dy = fres.dx * sc, fres.dy * sc
    if fres.transform_matrix is not None:
        M = np.array(fres.transform_matrix, dtype=np.float64)
        if M.shape == (2, 3):
            M = np.vstack([M, [0.0, 0.0, 1.0]])
        S = np.diag([sc, sc, 1.0])
        Mp = S @ M @ np.linalg.inv(S)
        fr.transform_matrix = (Mp[:2] if fres.method in ("similarity", "affine") else Mp).tolist()
    if fres.method == "local_stmap":
        # engine.align.compose_remap: the global model, then the alignment grid, both scaled to the proxy inside
        # (plate px -> proxy px); a missing grid (old report) = the global model alone
        gp = work_dir / "align" / f"grid_{plate}" / (fres.grid_rel_path or f"grid_{frame_num:04d}.exr")
        warped = PlateWarper.warp_frame(src, fres, field_path=gp if gp.exists() else None, plate_w=w)
    else:
        warped = PlateWarper.warp_frame(src, fr)
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), warped, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return out


def _view_curve_or_400(view: str) -> str:
    from engine.log_curves import LOG_CURVES
    if view not in LOG_CURVES:
        raise HTTPException(status_code=400, detail=f"Podgląd profilu: krzywa musi być jedną z: {', '.join(LOG_CURVES)}")
    return view


def _view_proxy_path(plate: str, frame_num: int, view: str) -> Path:
    """Proxy JPEG of a plate frame seen through a colour profile curve (engine/profile_view.py, view only – the
    models keep the PlateToDisplay image): proxy/<plate>_view_<curve>/, rendered again when the source changes."""
    from engine.profile_view import view_rgb
    _plate_name_or_400(plate)
    _view_curve_or_400(view)
    manifest = STATE.get("manifest") or {}
    pattern = (manifest.get("plates") or {}).get(plate, "")
    src = ProxyGenerator.resolve_frame_path(pattern, frame_num) if pattern else None
    if not src or not src.exists():
        raise HTTPException(status_code=404, detail=f"Brak klatki {frame_num} plate'u '{plate}'")
    out = Path(STATE["work_dir"]) / "proxy" / f"{plate}_view_{view}" / f"p_{frame_num:04d}.jpg"
    side = out.with_suffix(".src")
    ident = f"{Path(src).resolve()}|{src.stat().st_mtime_ns}|{manifest.get('colorspace', 'ACES2065-1')}"
    try:
        if out.exists() and side.read_text(encoding="utf-8") == ident:
            return out
    except OSError:
        pass
    rgb = view_rgb(src, manifest.get("colorspace", "ACES2065-1"), view)
    h, w = rgb.shape[:2]
    s = min(1920.0 / w, 1920.0 / h, 1.0)
    if s < 1.0:
        rgb = cv2.resize(rgb, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.ascontiguousarray(rgb[..., ::-1]), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    try:
        side.write_text(ident, encoding="utf-8")
    except OSError:
        pass
    return out


def _live_exposure(plate: str, frame_num: int, ev: float, gamma: float):
    """JPEG of a frame with an EV / gamma not applied yet. The scene-linear frame is kept at proxy size (3 frames), so a
    slider step is one table lookup, not another EXR decode; after „Zastosuj” the real proxy replaces it."""
    from engine import exposure as ex
    from engine.exr_io import display_half_u8_rgb, read_half_rgb
    from fastapi.responses import Response
    _plate_name_or_400(plate)
    manifest = STATE.get("manifest") or {}
    pattern = (manifest.get("plates") or {}).get(plate, "")
    src = ProxyGenerator.resolve_frame_path(pattern, frame_num) if pattern else None
    if not src or not src.exists():
        raise HTTPException(status_code=404, detail=f"Brak klatki {frame_num} plate'u '{plate}'")
    if ex.group_of(plate) is None or not ex.source_ok(str(src), manifest.get("colorspace", "ACES2065-1")):
        raise HTTPException(status_code=400, detail="Ekspozycja działa tylko na plate'ach EXR (scene-linear)")
    try:
        ev, gamma = ex.clean(ev, gamma)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    cache = STATE.setdefault("linear_cache", LockedLRU(DISPLAY_CACHE_FRAMES))
    key = (str(src), src.stat().st_mtime_ns)
    small = cache.get(key)
    if small is None:
        img = read_half_rgb(src)
        if img is None:
            img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)[..., :3]
        h, w = img.shape[:2]
        s = min(1.0, 1920.0 / max(w, h))
        small = cv2.resize(img.astype(np.float32), (max(1, round(w * s)), max(1, round(h * s))),
                           interpolation=cv2.INTER_AREA).astype(np.float16)
        cache.put(key, small)
    rgb = display_half_u8_rgb(small, ex.white(ev), gamma)
    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(rgb[..., ::-1]), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return Response(content=buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/frame/{frame_num}")
def get_proxy_frame(frame_num: int, plate: str = "beauty", aligned: int = 0, view: str = "",
                    ev: Optional[float] = None, gamma: Optional[float] = None):
    """Proxy JPEG of a frame. aligned=1 (auxiliary plates only): warped by the alignment report = preview of the
    result of 'Skoryguj plate' without writing anything to the plate folders. view=<curve id> (2026-11-20): the
    frame through a colour profile curve – view only, the models keep the PlateToDisplay image."""
    if not STATE["work_dir"]:
        raise HTTPException(status_code=400, detail="No project loaded")
    # no-cache = the browser asks again (cheap 304 by ETag) instead of reusing a proxy a new Cleanup run has replaced
    nc = {"Cache-Control": "no-cache"}
    if ev is not None or gamma is not None:   # the EV / gamma sliders being moved: nothing is stored
        return _live_exposure(plate, frame_num, ev or 0.0, 1.0 if gamma is None else gamma)
    if aligned:
        return FileResponse(_aligned_proxy_path(plate, frame_num), media_type="image/jpeg", headers=nc)
    if view and plate != "bg":
        return FileResponse(_view_proxy_path(plate, frame_num, view), media_type="image/jpeg", headers=nc)
    return FileResponse(_proxy_path(plate, frame_num), media_type="image/jpeg", headers=nc)


TILE_MAX = 2048          # Z8: max side of a tile (plate px)
DISPLAY_CACHE_FRAMES = 3  # full-frame display images kept in memory (4096x2731x3 B ~ 33 MB each)


def _full_display_u8(plate: str, frame_num: int, view: str = "") -> np.ndarray:
    """Full-resolution display image (BGR uint8) of a plate frame – the SAME conversion as the proxy
    (`ProxyGenerator.load_frame_rgb`), so the tile has the proxy's colours. LRU of DISPLAY_CACHE_FRAMES in STATE.
    `view` = a colour profile curve (the frame through it, as the view proxy)."""
    cache = STATE.setdefault("display_cache", LockedLRU(DISPLAY_CACHE_FRAMES))
    manifest = STATE.get("manifest") or {}
    pattern = manifest.get("plates", {}).get(plate, "")
    src = ProxyGenerator.resolve_frame_path(pattern, frame_num) if pattern else None
    if not src or not src.exists():
        raise HTTPException(status_code=404, detail=f"Brak klatki {frame_num} plate'u '{plate}'")
    exposure = _exposure_of(plate)
    key = (plate, int(frame_num), str(src), src.stat().st_mtime_ns, view, exposure)   # a new / rewritten source = a new entry
    img = cache.get(key)
    if img is None and view:
        from engine.profile_view import view_rgb
        img = np.ascontiguousarray(view_rgb(src, manifest.get("colorspace", "ACES2065-1"), _view_curve_or_400(view))[..., ::-1])
        cache.put(key, img)
    if img is None:
        rgb = ProxyGenerator.load_frame_rgb(src, colorspace=manifest.get("colorspace", "ACES2065-1"), exposure=exposure)
        img = np.ascontiguousarray(rgb[..., ::-1])
        cache.put(key, img)
    return img


def _tile_rect(x: int, y: int, w: int, h: int, full_w: int, full_h: int) -> Tuple[int, int, int, int]:
    if w <= 0 or h <= 0 or w > TILE_MAX or h > TILE_MAX:
        raise HTTPException(status_code=400, detail=f"Kafel: 1 ≤ w, h ≤ {TILE_MAX} px")
    if x < 0 or y < 0 or x + w > full_w or y + h > full_h:
        raise HTTPException(status_code=400, detail=f"Kafel poza klatką ({full_w}×{full_h} px)")
    return int(x), int(y), int(w), int(h)


def _png_response(img: np.ndarray):
    from fastapi.responses import Response
    ok, buf = cv2.imencode(".png", img)
    return Response(content=buf.tobytes(), media_type="image/png")


@app.get("/api/frame/{frame_num}/tile")
def get_frame_tile(frame_num: int, x: int, y: int, w: int, h: int, plate: str = "beauty", fmt: str = "jpg",
                   view: str = ""):
    """Z8: full-resolution crop [x, y, w, h] (plate px) of a plate frame for zoom > 100 % of the proxy – the same
    display conversion as the proxy. JPEG q95 by default, fmt=png = lossless (tests: pixels == load_frame_rgb crop).
    view=<curve id>: through a colour profile curve, as GET /api/frame?view=."""
    if not STATE["work_dir"]:
        raise HTTPException(status_code=400, detail="No project loaded")
    img = _full_display_u8(plate, frame_num, view if plate != "bg" else "")
    x, y, w, h = _tile_rect(x, y, w, h, img.shape[1], img.shape[0])
    crop = np.ascontiguousarray(img[y:y + h, x:x + w])
    if fmt == "png":
        return _png_response(crop)
    from fastapi.responses import Response
    ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return Response(content=buf.tobytes(), media_type="image/jpeg")


@app.get("/api/project/stages")
def project_stages():
    """Stage 0 (Plate'y) of the shot: what exists for the stage bar / panel – plates & proxies, alignment reports of
    the auxiliary plates (backlit / cleanplate: the only ones alignment applies to), cleaning (deflicker / denoise,
    any plate), camera 2D, depth. Nothing here blocks the object stages – it is information."""
    if not STATE.get("manifest") or not STATE.get("work_dir"):
        raise HTTPException(status_code=400, detail="Brak otwartego projektu")
    from engine.align import PLATE_REPLACED, stale_report_reason
    manifest = STATE["manifest"]
    work_dir = Path(STATE["work_dir"])
    plates = {k: v for k, v in (manifest.get("plates") or {}).items() if v}
    bg_pattern = plates.pop("bg", "")   # target background: preview of the comp only, not a plate of the shot
    bg: Dict[str, Any] = {"pattern": bg_pattern}
    if bg_pattern:
        from engine import bgplate
        src = bgplate.source_info(bg_pattern)
        bg.update({"kind": src["kind"], "count": src["count"], "exists": bool(src["count"])})
    out_plates = []
    for name, pattern in plates.items():
        info = MediaInspector.resolve_sequence_pattern(pattern) if pattern else {}
        pdir = work_dir / "proxy" / name
        out_plates.append({"name": name, "pattern": pattern, "exists": bool(info.get("exists")),
                           "frame_count": int(info.get("frame_count") or 0),
                           "proxy_count": len(list(pdir.glob("p_*.jpg"))) if pdir.is_dir() else 0,
                           "aux": name in ("backlit", "cleanplate", "clean_plate", "cleanplate_auto") or name.endswith("_align"),
                           "aligned_of": name[:-6] if name.endswith("_align") else None,
                           # stage 0 pills (static/stage0.js): wrong resolution (2026-10-17 – the pill never got it from
                           # here) and the content check (2026-11-06)
                           "mismatch": _aux_mismatch(name, pattern, manifest) if info.get("exists") else None,
                           **(_plate_content(name, pattern, plates.get("beauty") or "", str(work_dir))
                              if info.get("exists") else {})})
    align = {}
    for name in ("backlit", "cleanplate"):
        if name not in plates:
            continue
        jp = work_dir / "align" / f"Align_{name}.json"
        entry: Dict[str, Any] = {"measured": jp.exists(), "applied": f"{name}_align" in plates}
        if entry["applied"]:     # saved from an earlier measurement than the current one (unknown = may be saved again)
            from engine.align_state import align_signature
            entry["applied_old"] = (STATE["shot_project"].data.get("align_applied") or {}).get(name) != align_signature(work_dir, name)
        if jp.exists():
            try:
                d = json.loads(jp.read_text(encoding="utf-8"))
                entry.update({"method": d.get("method"), "residual_median": d.get("residual_median"),
                              "residual_max": d.get("residual_max"), "needs_correction": d.get("needs_correction"),
                              "frame_range": d.get("frame_range"), "recommendation": d.get("recommendation"),
                              "nk": (work_dir / "align" / f"Align_{name}.nk").exists(),
                              "frames_over": [f["frame"] for f in d.get("frames", []) if (f.get("residual_px") or 0) > 0.3],
                              "frames_no_texture": [f["frame"] for f in d.get("frames", []) if f.get("status") == "no_texture"],
                              "created_at": d.get("created_at"),
                              "device": d.get("device") or "", "device_note": d.get("device_note") or "",
                              "exclusions": d.get("exclusions") or {}, "camera_lock": d.get("camera_lock") or {},
                              "checks": d.get("checks") or {}, "global_only": bool(d.get("global_only")),
                              "stale": stale_report_reason(d, work_dir)})
                entry["replaced"] = entry["stale"] == PLATE_REPLACED
            except (OSError, ValueError):
                entry["measured"] = False
        align[name] = entry
    # align_v2 step 1: the objects whose masks 1+2 the measurement can exclude (checkbox „wyklucz obiekty” in stage 0)
    from engine.align_exclude import objects_with_cores
    align_objects = [{"name": n} for n in objects_with_cores(work_dir)]
    clean = {}
    for name in plates:
        rp = work_dir / "deflicker" / f"Deflicker_{name}.json"
        e: Dict[str, Any] = {"done": rp.exists()}
        if rp.exists():
            try:
                d = json.loads(rp.read_text(encoding="utf-8"))
                e.update({"reduction_pct": d.get("reduction_pct"), "noise_reduction_pct": d.get("noise_reduction_pct"),
                          "stages": d.get("stages_applied"), "nk": bool(d.get("nk_group_path")),
                          "export_mode": d.get("export_mode")})
            except (OSError, ValueError):
                e["done"] = False
        clean[name] = e
    cam = work_dir / "camera" / "camera2d.json"
    camera: Dict[str, Any] = {"done": cam.exists()}
    if cam.exists():
        try:
            d = json.loads(cam.read_text(encoding="utf-8"))
            camera.update({"motion_type": d.get("motion_type"), "residual_median_px": d.get("residual_median_px")})
        except (OSError, ValueError):
            pass
    dep = work_dir / "depth" / "depth_report.json"
    depth: Dict[str, Any] = {"done": dep.exists()}
    nobj = len(list((work_dir / "objects").glob("*/object.json"))) if (work_dir / "objects").is_dir() else 0
    try:
        n_frames = len(_shot_frames())
    except Exception:
        n_frames = 0
    gate = _plate_gate()     # Z26: plate QA per plate + the stage-1 gate
    return {"plates": out_plates, "bg": bg, "align": align, "align_objects": align_objects, "clean": clean, "camera": camera, "depth": depth,
            "objects": nobj, "n_frames": n_frames, "mask_plate_denoise": _mask_plate_denoise_info(),
            "beauty_proxy_ok": any(p["name"] == "beauty" and p["proxy_count"] > 0 for p in out_plates),
            "plate_qa": gate["plates"], "plate_qa_block": gate["block"]}


@app.websocket("/ws/events")
async def websocket_events(websocket: WebSocket):
    await ws_manager.connect(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)


# ---- Plate alignment endpoints (stage E1b, SPEC 4a) -> api/plate_align.py (audit 2026-11-02 step 8); included here so the route order is unchanged
from api.plate_align import make as _make_plate_align
_r, _x = _make_plate_align(STATE=STATE, _plate_size=lambda *a, **k: _plate_size(*a, **k), _refresh_manifest_view=lambda *a, **k: _refresh_manifest_view(*a, **k), long_job=lambda *a, **k: long_job(*a, **k), ws_manager=ws_manager)
app.include_router(_r)
del _r, _x


# ---- Plate cleaning endpoints: deflicker and denoise (stage E1c, SPEC 4c) -> api/plate_clean.py (audit 2026-11-02 step 8); included here so the route order is unchanged
from api.plate_clean import make as _make_plate_clean
_r, _x = _make_plate_clean(STATE=STATE, _plate_size=lambda *a, **k: _plate_size(*a, **k), _refresh_manifest_view=lambda *a, **k: _refresh_manifest_view(*a, **k), long_job=lambda *a, **k: long_job(*a, **k), ws_manager=ws_manager)
app.include_router(_r)
del _r, _x


# ---- 2D camera motion endpoints (stage E1d, SPEC 4d) -> api/camera.py (audit 2026-11-02 step 8); included here so the route order is unchanged
from api.camera import make as _make_camera
_r, _x = _make_camera(STATE=STATE, _plate_size=lambda *a, **k: _plate_size(*a, **k), long_job=lambda *a, **k: long_job(*a, **k), ws_manager=ws_manager)
app.include_router(_r)
del _r, _x


# ---- Depth map endpoints (stage E1e, SPEC 4e) -> api/depth.py (audit 2026-11-02 step 8); included here so the route order is unchanged
from api.depth import make as _make_depth
_r, _x = _make_depth(STATE=STATE, long_job=lambda *a, **k: long_job(*a, **k), ws_manager=ws_manager)
app.include_router(_r)
del _r, _x


# ---- Plate repair chain (UI v4, docs/PLAN_UI_PROSTY.md section 2) -> api/plate_chain.py: QA -> _fix -> clean -> align
from api.plate_chain import make as _make_plate_chain
_r, _x = _make_plate_chain(STATE=STATE, long_job=lambda *a, **k: long_job(*a, **k),
                           project_stages=lambda: project_stages(), app_routes=lambda: app.routes)
app.include_router(_r)

# ---- the rest of a new project's proxies in the background, after SAM 3.1 on the first frame (user 2026-12-15)
from api.proxy_background import make as _make_proxy_background   # noqa: E402
_r, _x = _make_proxy_background(STATE=STATE, fresh_proxy=lambda *a: _fresh_proxy_of(*a))
app.include_router(_r)
del _r, _x


# -----------------------------------------------------------------------------
# Objects, instance choice and crop engine (Stages E2/E3, SPEC 5.2, 6, 10)
# -----------------------------------------------------------------------------

class ObjectCreateRequest(BaseModel):
    name: str
    prompts: List[str] = []
    depth_order: Optional[int] = None
    flags: List[str] = []


class ObjectDetectRequest(BaseModel):
    frame: int
    prompt: Optional[str] = None
    positive: List[List[float]] = []   # plate px
    negative: List[List[float]] = []


class ObjectChooseRequest(BaseModel):
    frame: int
    candidate: int = 0


class CropOverrideRequest(BaseModel):
    crop: List[int]   # [x, y, side, side] plate px


def _objects():
    from engine.objects import ObjectStore
    if not STATE.get("work_dir"):
        raise HTTPException(status_code=400, detail="Brak otwartego projektu")
    missing = _work_dir_missing()
    if missing:   # ObjectStore would mkdir the whole vanished path
        raise HTTPException(status_code=409, detail=missing)
    return ObjectStore(STATE["work_dir"])


def _proxy_scale() -> float:
    w, h = _plate_size()
    return min(1.0, 1920.0 / max(w, h))


def _load_proxy_display(frame: int, plate: str = "beauty") -> np.ndarray:
    """Display proxy (BGR float 0..1) – rendered on demand like /api/frame."""
    _plate_name_or_400(plate)
    pf = _fresh_proxy(plate, frame)
    if pf is None:
        raise HTTPException(status_code=404, detail=f"Brak klatki {frame} plate'u {plate}")
    img = cv2.imread(str(pf), cv2.IMREAD_COLOR)
    w, h = _plate_size()
    s = _proxy_scale()
    want = (max(1, round(w * s)), max(1, round(h * s)))
    if (img.shape[1], img.shape[0]) != want:
        img = cv2.resize(img, want, interpolation=cv2.INTER_AREA)
    return img.astype(np.float32) / 255.0


def _sam3_runner():
    from engine.sam3 import Sam3Runner
    client = _comfy_client()
    return Sam3Runner(client, Path(STATE["work_dir"]) / "comfy_io", io_mode=_comfy_io_mode())


def _comfy_io_mode() -> str:
    """How images go to Comfy (decision 2026-10-13): 8-bit sources -> PNG + VHS_LoadImagesPath, EXR -> as before."""
    from engine.comfy_io import io_mode_for
    return io_mode_for(STATE.get("manifest"))


def _plate_display(lin: np.ndarray) -> np.ndarray:
    """Scene-linear -> display for SAM 3.1 / MatAnyone2 inputs (PlateToDisplay formula; 4b replaces it in E5b)."""
    from engine.pipeline import default_display
    return default_display(lin)


_plate_display.elementwise = True   # Z30: per-pixel formula (crop-first reading, half LUT)
_plate_display.lut_white = 1.0


def _picture_plate(name: str, phase: str) -> str:
    """The plate key the models of the object look at (engine/picture.py: „Rdzeń z” / „Krawędź z”); 409 without a backlit."""
    from engine.pipeline import aux_plate_mismatch
    from engine.picture import source_of
    if source_of(_objects().get(name), phase) != "backlit":
        return "beauty"
    plates = (STATE.get("manifest") or {}).get("plates") or {}
    key = "backlit_align" if plates.get("backlit_align") else "backlit"
    if not plates.get(key) or aux_plate_mismatch(plates[key], *_plate_size()):
        raise HTTPException(status_code=409, detail=f"„{name}” ma ustawiony Backlit, ale nie ma go w projekcie albo nie "
                                                    "pasuje do beauty – wczytaj backlit albo przełącz na Beauty")
    return key


def _beauty_display():
    """The models' picture of the beauty with the project's EV + gamma (engine/exposure.py); neutral = _plate_display."""
    from engine.exposure import display_for
    return display_for(_exposure_of("beauty"), _plate_display)


class PreviewFrameRequest(BaseModel):
    frame: int
    prompt: Optional[str] = None
    positive: List[List[float]] = []
    negative: List[List[float]] = []


def _sam3_preview_mask(name: str, frame: int, prompt: Optional[str], positive: List[List[float]],
                       negative: List[List[float]], use_crops: bool = True) -> Dict[str, Any]:
    """SAM3_Detect on the crop of one frame (SPEC 6 pkt 2, < 3 s): mask saved as preview/p_####.png (plate px).
    Prompt (the request's, else the object's) and points together (user decision 2026-10-15): prompt = base, positive
    points add, negative points subtract what they point at (engine.sam3.combine_prompt_points)."""
    import time as _time
    from engine.crop import CropSegment, frame_segments, load_crops, paste_crop, square_crop
    from engine.pipeline import PlateCropLoader
    t0 = _time.time()
    store = _objects()
    obj = store.get(name)
    w, h = _plate_size()
    crops_p = store.dir(name) / "crops.json"
    seg = None
    # use_crops=False („▶ Przelicz klatkę” in stage Wykryj, user decision 2026-10-15): the object's crops come from
    # „▶▶ Przelicz nieaktualne” – while the selection is being decided they must not restrict SAM3
    if use_crops and crops_p.exists():
        segs = frame_segments(load_crops(crops_p), frame)
        seg = segs[0] if segs else None
        pts_all = list(positive or []) + list(negative or [])
        if seg is not None and pts_all:
            cx0, cy0, side0 = seg.crop[0], seg.crop[1], seg.crop[2]
            if any(not (cx0 <= x < cx0 + side0 and cy0 <= y < cy0 + side0) for x, y in pts_all):
                # a point outside the object's crop (bug 2026-10-15: a click on the wall gave the hair – SAM3 got the
                # point outside its image): one square around the crop AND every point
                xs = [x for x, _ in pts_all] + [cx0, cx0 + side0]
                ys = [y for _, y in pts_all] + [cy0, cy0 + side0]
                side = max(max(xs) - min(xs), max(ys) - min(ys), 64)
                crop, pad = square_crop((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, side, w, h)
                seg = CropSegment("preview", frame, frame, 0, 0, crop, pad, round(1008 / crop[2], 4))

    def points_seg(pts: List[List[float]]) -> CropSegment:
        """A square around the points with context – points alone say little about the object's extent."""
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        side = max(max(xs) - min(xs), max(ys) - min(ys), 64)
        side = max(side * 2.5, min(w, h) * 0.35)
        crop, pad = square_crop((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, side, w, h)
        return CropSegment("preview", frame, frame, 0, 0, crop, pad, round(1008 / crop[2], 4))

    pts_all = list(positive or []) + list(negative or [])
    pseg = None   # the crop of the point calls when it differs from the prompt's
    if seg is None:  # no crops (yet): the whole frame for a prompt, else a square around the points / the start key
        keys = store.keys(name)
        eff_prompt = prompt if prompt is not None else (obj.get("detect", {}).get("prompts") or [None])[0]
        if (eff_prompt or "").strip():
            seg = CropSegment("preview", frame, frame, 0, 0, *square_crop(w / 2, h / 2, max(w, h), w, h),
                              round(1008 / max(w, h), 4))
            # user report 2026-12-14 (SH180 F70): the point calls got the whole 4096 px frame shrunk to SAM's ~1008 px,
            # thin legs under + points vanished; without the prompt (a crop around the points) the same points worked
            pseg = points_seg(pts_all) if pts_all else None
            if pseg is not None and pseg.side >= seg.side:   # spread points: their square is no closer than the frame
                pseg = None
        elif pts_all:
            seg = points_seg(pts_all)
        else:
            if keys:
                kf = min(keys, key=lambda k: abs(k - frame))
                ys, xs = np.where(store.key_mask(name, kf))
                bb = (xs.min(), ys.min(), xs.max(), ys.max())
            else:
                bb = (0, 0, w, h)
            crop, pad = square_crop((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2, max(bb[2] - bb[0], bb[3] - bb[1], 64), w, h)
            seg = CropSegment("preview", frame, frame, 0, 0, crop, pad, round(1008 / crop[2], 4))
    from engine.exposure import display_for
    plate = _picture_plate(name, "core")
    loader = PlateCropLoader(STATE["manifest"]["plates"].get(plate), display_for(_exposure_of(plate), _plate_display))
    img = loader.crop(frame, seg)
    pseg = pseg or seg
    pimg = img if pseg is seg else loader.crop(frame, pseg)
    from engine.sam3 import combine_prompt_points, cover_positive_points
    if prompt is None:   # None = the object's prompt; "" = explicitly no prompt (field cleared in the palette)
        prompt = (obj.get("detect", {}).get("prompts") or [None])[0]
    prompt = (prompt or "").strip() or None
    runner = _sam3_runner()
    info: Dict[str, Any] = {"mode": "points" if (positive or negative) else "prompt"}
    first = lambda ms: ms[0] if ms else None
    tofull = lambda m, sg: paste_crop(m, sg, w, h) if m is not None else None   # every mask in plate px
    px0, py0, pside = pseg.crop[0], pseg.crop[1], pseg.crop[2]
    inside = lambda pts: [p for p in pts if px0 <= p[0] < px0 + pside and py0 <= p[1] < py0 + pside]
    pshift = lambda pts: [(x - px0, y - py0) for x, y in inside(pts)] or None

    def detect_pts(pos, neg):   # one point call on the points' crop -> plate px
        return tofull(first(runner.detect(pimg, positive=pshift(pos), negative=pshift(neg or []), individual=False)), pseg)

    try:
        minus = None
        if prompt and (positive or negative):
            info["mode"] = "prompt+points"
            base = tofull(first(runner.detect(img, prompt=prompt, individual=False)), seg)
            plus = detect_pts(positive, negative) if positive else None
            minus = detect_pts(negative, positive) if negative else None
            if base is None and plus is None and minus is None:
                base = np.zeros((h, w), np.float32)
            cur, counts = combine_prompt_points(base, plus, minus)
            info.update(counts)
        elif prompt:
            cur = tofull(first(runner.detect(img, prompt=prompt, individual=False)), seg)
        else:
            cur = detect_pts(positive or [], negative or [])
        cur = cur if cur is not None else np.zeros((h, w), np.float32)
        if positive:   # every + point ends up in the mask (user report 2026-12-14)
            from engine.correct import seed_points
            lside = max(512.0, 0.3 * min(w, h))   # ~800 px on 4096×2731: SAM 3.1 sees the point at about native size

            def detect_one(pt, cur_mask, neg):
                crop, pad = square_crop(pt[0], pt[1], lside, w, h)
                lseg = CropSegment("preview", frame, frame, 0, 0, crop, pad, round(1008 / crop[2], 4))
                lx, ly, ls = crop[0], crop[1], crop[2]
                sub = np.zeros((ls, ls), bool)   # the current mask in the local square (pad = outside the plate)
                ya, yb, xa, xb = max(0, ly), min(h, ly + ls), max(0, lx), min(w, lx + ls)
                sub[ya - ly:yb - ly, xa - lx:xb - lx] = cur_mask[ya:yb, xa:xb]
                pos = [(sx, sy) for sx, sy in seed_points(sub)] + [(pt[0] - lx, pt[1] - ly)]
                ng = [(nx - lx, ny - ly) for nx, ny in neg if 0 <= nx - lx < ls and 0 <= ny - ly < ls] or None
                return tofull(first(runner.detect(loader.crop(frame, lseg), positive=pos, negative=ng,
                                                  individual=False)), lseg)
            cur, cinfo = cover_positive_points(cur, positive, negative or [], detect_one, minus)
            info.update(cover_px=cinfo["cover_px"], missed=cinfo["missed"])
            if "plus_px" in info:
                info["plus_px"] += cinfo["cover_px"]
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    full = cur > 0.5
    out = store.dir(name) / "preview" / f"p_{frame:04d}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), full.astype(np.uint8) * 255)
    return {"frame": frame, "mask": full, "mask_path": str(out), "crop": seg.crop,
            "seconds": round(_time.time() - t0, 3), "empty": not full.any(), "prompt": prompt, **info}


@app.post("/api/object/{name}/preview_frame")
@long_job("Podgląd klatki: {name}", quiet=True)
def preview_frame(name: str, req: PreviewFrameRequest):
    """SAM3_Detect on the crop of one frame (SPEC 6 pkt 2, < 3 s): quick loop before computing the shot."""
    r = _sam3_preview_mask(name, req.frame, req.prompt, req.positive, req.negative)
    r.pop("mask")
    return {"success": True, **r}


class PointsRequest(BaseModel):
    positive: List[List[float]] = []   # plate px
    negative: List[List[float]] = []
    prompt: Optional[str] = None


@app.post("/api/object/{name}/points/{frame}")
@object_edit
@long_job("Punkty SAM 3.1: {name}", quiet=True)
def set_points(name: str, frame: int, req: PointsRequest):
    """Stage 1 (Wykryj): the points of a frame ARE its key. Any change -> SAM3_Detect from the points -> key
    `kind: points` saved at that frame (author user; undo/redo in history.json). No points left -> key deleted
    (only a points key; a brush/polygon key stays and must be deleted explicitly)."""
    from engine.keys import KeyHistory
    w, h = _plate_size()
    bad = [pt for pt in list(req.positive) + list(req.negative)
           if len(pt) < 2 or not (0 <= float(pt[0]) < w and 0 <= float(pt[1]) < h)]
    if bad:   # Z11: a point outside the plate (SH010 F20: [2189, -422]) gives SAM3 a wrong mask -> empty core
        raise HTTPException(status_code=400, detail=f"Punkt poza kadrem {bad[0]} (kadr {w}×{h} px) – kliknij na obrazie")
    store = _objects()
    keys = store.keys(name)
    existing = keys.get(frame)
    if req.prompt is not None:   # the palette sends its field: it is also the object's prompt (no race with the blur save)
        pr = req.prompt.strip()
        if pr != ((store.get(name).get("detect", {}).get("prompts") or [""])[0] or ""):
            store.update(name, detect={**store.get(name).get("detect", {}), "prompts": [pr] if pr else []})
    prompt_now = (req.prompt.strip() if req.prompt is not None
                  else ((store.get(name).get("detect", {}).get("prompts") or [""])[0] or "")) or None
    if not req.positive and not req.negative and not prompt_now:
        if existing and existing.get("kind") == "points":
            KeyHistory(store, name).delete_key(frame)
            store.update(name, tool={"final_valid": False, "stale_from": frame})
            pp = store.dir(name) / "preview" / f"p_{frame:04d}.png"
            if pp.exists():
                pp.unlink()
            return {"success": True, "deleted": True, "frame": frame}
        return {"success": True, "deleted": False, "frame": frame, "kept": existing.get("kind") if existing else None}
    if not req.positive and not prompt_now:   # only negative points: SAM3_Detect has nothing to find (issue 13 log: 500)
        raise HTTPException(status_code=400, detail="Same punkty negatywne nie wystarczą – dodaj punkt pozytywny "
                                                    "(klik na obiekcie) albo wpisz prompt SAM 3.1")
    r = _sam3_preview_mask(name, frame, prompt_now or "", req.positive, req.negative, use_crops=False)
    if r["empty"]:
        # no mask for these points: a stale points-key would no longer match its points -> remove it
        if existing and existing.get("kind") == "points":
            KeyHistory(store, name).delete_key(frame)
            store.update(name, tool={"final_valid": False, "stale_from": frame})
        return {"success": True, "frame": frame, "empty": True, "deleted": bool(existing and existing.get("kind") == "points"),
                "seconds": r["seconds"], "crop": r["crop"], "detail": ("SAM 3.1 nie znalazł obiektu z promptu „" + prompt_now + "” – zmień prompt albo dodaj punkt +"
                                              if r["mode"] == "prompt" else
                                              "SAM 3.1 nie znalazł obiektu przy tych punktach – dodaj punkt + wyraźnie na obiekcie")}
    if existing and existing.get("kind") not in (None, "points", "mask") and existing.get("author") == "user":
        # a ⊕/⊖ correction or brush / polygon key exists in this frame (user report 2026-12-14: the points were dropped and
        # vanished from the screen): the new points give the new selection, the frame's corrections are laid on it again
        return _points_under_corrections(name, frame, existing, r, req.positive, req.negative)
    KeyHistory(store, name).save_key(frame, r["mask"], author="user", kind="points",
                                     positive=req.positive, negative=req.negative,
                                     prompt=r["prompt"] if r["mode"] in ("prompt+points", "prompt") else None)
    if store.get(name).get("tool", {}).get("start_frame") not in store.keys(name):
        store.update(name, tool={"start_frame": frame})   # no start key yet, or its key was deleted -> this key
    store.update(name, tool={"final_valid": False, "stale_from": frame, "status": "klucze z punktów"})
    return {"success": True, "frame": frame, "key": {"frame": frame, "author": "user", "kind": "points"},
            "seconds": r["seconds"], "crop": r["crop"], "mode": r["mode"], "prompt": r["prompt"],
            "prompt_px": r.get("prompt_px"), "plus_px": r.get("plus_px"), "minus_px": r.get("minus_px"),
            "cover_px": r.get("cover_px", 0), "missed": r.get("missed") or []}


def _points_under_corrections(name: str, frame: int, existing: Dict[str, Any], r: Dict[str, Any],
                              positive: List[List[float]], negative: List[List[float]]) -> Dict[str, Any]:
    """New SAM 3.1 points in a frame whose key is a ⊕/⊖ correction (`kind: correction`) or the key brush
    (`brush` / `polygon`): the points' mask is the new base, the stored corrections are replayed on it in order
    (each ⊕/⊖ click = one SAM 3.1 local correction again, strokes / polygons drawn again). The key keeps its kind and
    gets the new points; one save = one Ctrl+Z."""
    from engine.correct_region import delta_path, save_delta
    from engine.keys import KeyHistory, apply_strokes
    store = _objects()
    kind = existing.get("kind")
    mask = r["mask"] > 0.5
    seconds = float(r.get("seconds") or 0)
    extra: Dict[str, Any] = {}
    replayed = skipped = 0
    if kind == "correction":
        corr, deltas = [], []
        for c in existing.get("corrections") or []:
            pt = c.get("point") or []
            if c.get("mode") not in ("add", "remove") or len(pt) != 2 or not mask.any():
                skipped += 1
                continue
            new, comp, sec = _local_correction_step(name, frame, mask, c["mode"], float(pt[0]), float(pt[1]))
            seconds += sec
            n = int(comp.sum())
            if n == 0:
                skipped += 1
                continue
            mask = new
            corr.append({**c, "px": n})
            deltas.append(comp)
            replayed += 1
        extra["corrections"] = corr
        dp = delta_path(store.dir(name), frame)
        if dp.exists():
            dp.unlink()
        for comp in deltas:
            save_delta(store.dir(name), frame, comp)
    else:
        strokes, polygons = existing.get("strokes") or [], existing.get("polygons") or []
        mask = apply_strokes(mask, strokes, polygons)
        extra.update(strokes=strokes, polygons=polygons)
        replayed = len(strokes) + len(polygons)
    if not mask.any():
        raise HTTPException(status_code=400, detail="Po nałożeniu korekt maska klatki jest pusta – zmień punkty")
    KeyHistory(store, name).save_key(frame, mask, author="user", kind=kind, positive=positive, negative=negative,
                                     prompt=r["prompt"] if r["mode"] in ("prompt+points", "prompt") else None, **extra)
    store.update(name, tool={"final_valid": False, "stale_from": frame, "status": "klucze z punktów"})
    what = "korekt ⊕/⊖" if kind == "correction" else "kresek pędzla"
    return {"success": True, "frame": frame, "key": {"frame": frame, "author": "user", "kind": kind},
            "seconds": round(seconds, 2), "crop": r["crop"], "mode": r["mode"], "prompt": r["prompt"],
            "prompt_px": r.get("prompt_px"), "plus_px": r.get("plus_px"), "minus_px": r.get("minus_px"),
            "replayed": replayed, "skipped": skipped, "missed": r.get("missed") or [],
            "detail": f"Klucz F{frame}: nowe punkty + {replayed} {what} nałożonych ponownie"
                      + (f" ({skipped} bez zmian – pominięte)" if skipped else "")}


def _local_correction_step(name: str, frame: int, base: np.ndarray, mode: str, x: float, y: float):
    """One ⊕/⊖ local correction of `base` at (x, y): SAM 3.1 from seed points of the mask + the click, only the connected
    region under the click changes. -> (new mask, changed region, seconds)."""
    from engine.correct import local_correction, seed_points
    ys, xs = np.nonzero(base)
    diag = float(np.hypot(xs.max() - xs.min(), ys.max() - ys.min()))
    if mode == "add":
        pos, neg = seed_points(base) + [[x, y]], []
    else:
        pos, neg = seed_points(base, exclude=(x, y), exclude_r=max(40.0, 0.12 * diag)), [[x, y]]
    r = _sam3_preview_mask(name, frame, None, pos, neg)
    new, comp = local_correction(base, r["mask"], (x, y), mode)
    return new, comp, float(r.get("seconds") or 0)


def _ltx_workflow() -> Optional[Dict[str, Any]]:
    cfg = load_config()
    p = cfg.get("ltx_alpha_workflow")
    if p and Path(p).exists():
        return json.loads(Path(p).read_text(encoding="utf-8"))
    return None


def _backlit_pattern() -> Optional[str]:
    plates = STATE["manifest"].get("plates", {})
    return plates.get("backlit_align") or plates.get("backlit") or None


def _mplate_global_enabled() -> bool:
    """defaults.json mplate.enabled: global kill-switch of the plate-to-mask denoise (false = off everywhere).
    The same defaults the pipeline is built from (`load_defaults`), so the API and the runs never disagree."""
    from engine.mplate import global_enabled
    return global_enabled(load_defaults())


def _mask_plate_denoise_info(proj: Any = None, manifest: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Project switch of the plate-to-mask denoise (SPEC 4b, decision 2026-10-13): project.json mask_plate_denoise
    auto (key absent) / on / off -> effective value. Shared by the core and the final pass."""
    from engine.mplate import DENOISE_KEY, resolve_mask_plate_denoise
    proj = proj if proj is not None else STATE.get("shot_project")
    setting = proj.data.get(DENOISE_KEY) if proj else None
    return resolve_mask_plate_denoise(setting, manifest if manifest is not None else STATE.get("manifest"),
                                      _mplate_global_enabled())


def _mask_plate_denoise() -> bool:
    return _mask_plate_denoise_info()["effective"]


def _pipeline_for(proj: ShotProject, work_frames: Optional[List[int]]):
    """The pipeline of `proj` – ONE build for the UI and the night queue (audit 2026-11-02 #1, engine
    ObjectPipeline.from_project); only the Comfy client, the display transform and the LTX-2.5 workflow come from here."""
    from engine.pipeline import ObjectPipeline
    return ObjectPipeline.from_project(proj, _comfy_client(),
                                       defaults=load_defaults(), display=_plate_display, ltx_workflow=_ltx_workflow(),
                                       work_frames=work_frames)


def _pipeline():
    proj: Optional[ShotProject] = STATE.get("shot_project")
    if proj is None:
        raise HTTPException(status_code=400, detail="Brak otwartego projektu")
    return _pipeline_for(proj, _work_frames())   # the mask 1+2 of the band previews = the work-area batch (2026-10-24)


EDGE_MODES = ("auto", "backlit", "matanyone", "core", "ltx")


@app.get("/api/object/{name}/edge_modes")
def edge_modes(name: str):
    """'Krawędź' list (SPEC 5.5): Backlit only when a backlit plate exists. LTX-2.5 is no longer an edge mode (user decision
    2026-10-16: its own stage „LTX-2.5 Alpha-Gen” before the export, POST /api/object/{name}/ltx)."""
    obj = _objects().get(name)
    has_bl = bool(_backlit_pattern())
    items = [{"mode": "auto", "label": f"Auto (→ {obj.get('edge_mode_auto') or '?'})", "enabled": True}]
    if has_bl:
        items.append({"mode": "backlit", "label": "Backlit", "enabled": True})
    items += [{"mode": "matanyone", "label": "MatAnyone2", "enabled": True},
              {"mode": "core", "label": "Ostra (rdzeń)", "enabled": True}]
    from engine.edge import band_feathers, band_px_limits
    return {"current": obj.get("edge_mode", "auto"), "auto": obj.get("edge_mode_auto"),
            "reason": obj["tool"].get("edge_auto_reason", ""), "use_backlit": obj.get("use_backlit", True), "modes": items,
            "band_px": list(band_px_limits(obj)),            # the band the stage uses (unset = BAND_DEFAULTS, 2026-10-24)
            "band_feather_px": list(band_feathers(obj))}


class EdgeModeRequest(BaseModel):
    mode: str
    use_backlit: Optional[bool] = None


@app.put("/api/object/{name}/edge_mode")
@object_edit
def set_edge_mode(name: str, req: EdgeModeRequest):
    if req.mode not in EDGE_MODES:
        raise HTTPException(status_code=400, detail=f"nieznany tryb {req.mode}")
    if req.mode == "ltx":
        raise HTTPException(status_code=400, detail="LTX-2.5 to teraz osobny etap „LTX-2.5 Alpha-Gen” przed eksportem, nie tryb krawędzi")
    if req.mode == "backlit" and not _backlit_pattern():
        raise HTTPException(status_code=400, detail="Brak plate'u backlit w projekcie")
    fields = {"edge_mode": req.mode}
    if req.use_backlit is not None:
        fields["use_backlit"] = req.use_backlit
    obj = _objects().update(name, **fields, tool={"final_valid": False})
    return {"success": True, "object": obj}


def _shot_frames() -> List[int]:
    m = STATE["manifest"]
    return list(range(int(m.get("first", 1)), int(m.get("last", 1)) + 1))


def _shot_range() -> Tuple[int, int]:
    fr = _shot_frames()
    return (fr[0], fr[-1])


def _work_area() -> Optional[List[int]]:
    """Work area of the shot (project.json -> work_area, engine/workarea.py); None = the whole shot."""
    from engine.workarea import clamp_range
    proj = STATE.get("shot_project")
    try:
        return clamp_range((proj.data.get("work_area") if proj else None), _shot_range())
    except ValueError:
        return None


def _work_frames() -> List[int]:
    """Frames of the work area (the whole shot when none is set)."""
    wa = _work_area()
    return list(range(wa[0], wa[1] + 1)) if wa else _shot_frames()


def _require_stage(name: str, stage: str) -> None:
    """Stages in order (engine/stages.py): refuse an action whose previous stage is not done (on the work area)."""
    from engine.stage_models import model_gate
    from engine.stages import require
    _require_plates_ok()
    if stage in ("crops", "core"):   # SAM 3.1 crop / core runs would overwrite an imported external mask
        _refuse_imported_core(name)
    g = model_gate(load_config()).get(stage)
    if g:   # user rule 2026-10-16: a stage without its model is unavailable
        raise HTTPException(status_code=409, detail=g["why"])
    try:
        require(_objects(), name, Path(STATE["work_dir"]), stage, mplate=_mask_plate_denoise(),
                frame_range=_shot_range(), work_range=_work_area())
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.get("/api/project/work_area")
def get_work_area():
    """Work area (AE / Nuke style, user request 2026-10-15): `range` = [first, last] or None (whole shot), `shot`,
    `effective` = the frames „▶▶ Przelicz nieaktualne”, „Przelicz finalnie” and the export "work area" compute."""
    if not STATE.get("work_dir"):
        raise HTTPException(status_code=400, detail="Brak otwartego projektu")
    wa = _work_area()
    sh = list(_shot_range())
    return {"range": wa, "shot": sh, "effective": wa or sh, "is_whole": wa is None}


class WorkAreaRequest(BaseModel):
    range: Optional[List[int]] = None     # [first, last]; None / the whole shot = no work area


@app.put("/api/project/work_area")
def set_work_area(req: WorkAreaRequest):
    """Stored in project.json -> work_area (the shot manifest is never written). A running job keeps the frames it
    started with."""
    from engine.workarea import clamp_range
    proj = STATE.get("shot_project")
    if not proj:
        raise HTTPException(status_code=400, detail="Brak otwartego projektu")
    if req.range is not None and len(req.range) != 2:
        raise HTTPException(status_code=400, detail="Zakres = [pierwsza, ostatnia] klatka")
    try:
        wa = clamp_range(req.range, _shot_range())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if wa:
        proj.data["work_area"] = wa
    else:
        proj.data.pop("work_area", None)
    proj.save()
    return get_work_area()


@app.get("/api/object/{name}/life")
def get_object_life(name: str):
    """Object life range (zakres życia, user request 2026-10-15): `life` = visible intervals [[a, b], ...] or None (the
    whole shot), `shot`, `hints` = suggestions from the last core (object leaves / enters at the frame border),
    `hidden_keys` = keys outside the life (ignored by the computation)."""
    if not STATE.get("work_dir"):
        raise HTTPException(status_code=400, detail="Brak otwartego projektu")
    from engine.workarea import is_visible
    o = _objects()
    try:
        obj = o.get(name)
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    hints = []
    cj = o.dir(name) / "core" / "core.json"
    if cj.exists():
        try:
            hints = json.loads(cj.read_text(encoding="utf-8")).get("life_hints") or []
        except (OSError, ValueError):
            hints = []
    from engine.groups import life_of
    life = life_of(o, name)      # a group: the union of its active members' ranges (user decision 2026-11-30)
    # only the hints that would still change the life range (some of their empty frames are visible)
    hints = [h for h in hints if any(is_visible(f, life) for f in range(int(h["empty"][0]), int(h["empty"][1]) + 1))]
    return {"life": life, "shot": list(_shot_range()), "is_whole": life is None, "hints": hints,
            "group": obj.get("kind") == "group",
            "hidden_keys": sorted(int(k) for k in o.keys(name) if not is_visible(int(k), life))}


class LifeRequest(BaseModel):
    life: Optional[List[List[int]]] = None     # visible intervals; None / the whole shot = no life range


@app.put("/api/object/{name}/life")
@object_edit
def set_object_life(name: str, req: LifeRequest):
    """Stored in objects/<name>/object.json -> life (the shot manifest is never written). Outside the intervals the
    matte is empty and nothing is computed; the core goes stale for the frames whose visibility changed."""
    from engine.workarea import normalize_life
    o = _objects()
    try:
        if o.get(name).get("kind") == "group":   # user decision 2026-11-30: derived from the members, never stored
            raise HTTPException(status_code=409, detail="Zakres życia grupy = suma zakresów jej członków – ustaw go na "
                                                        "członkach grupy")
        life = normalize_life(req.life, _shot_range())
        with o.lock(name):
            obj = o.get(name)
            if life:
                obj["life"] = life
            else:
                obj.pop("life", None)
            o._write(o.dir(name) / "object.json", obj)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return get_object_life(name)


def _core_frames(name: str) -> List[int]:
    """Frames of a core run: the work area extended to the nearest key on each side (whole intervals between keys, the
    same cache as on the whole shot); the whole shot without a work area.
    Object life range (engine/workarea.py): every visible piece of the work area needs a key and is extended only
    inside its life interval; the frames of the work area outside the life are passed too (empty core, not computed)."""
    from engine.workarea import expand_to_keys, fmt_intervals, is_visible, life_pieces, object_life
    wa = _work_area()
    life = object_life(_objects().get(name))
    if life is not None:
        rng = wa or list(_shot_range())
        keys = [int(k) for k in _objects().keys(name) if is_visible(int(k), life)]
        pieces = life_pieces(rng, life)
        where = "zakresie pracy" if wa else "ujęciu"
        if not pieces:
            raise HTTPException(status_code=409, detail={
                "code": "not_visible", "range": rng,
                "detail": f"Obiekt „{name}” jest poza swoim zakresem życia w całym {where} F{rng[0]}–{rng[1]} – nic do "
                          f"liczenia (zmień zakres życia albo zakres pracy)"})
        nokey = [p for p in pieces if not any(p[0] <= k <= p[1] for k in keys)]
        if nokey:
            raise HTTPException(status_code=409, detail={
                "code": "no_key_in_range", "range": rng, "pieces": nokey,
                "detail": f"Każdy widoczny kawałek obiektu w {where} musi mieć klatkę kluczową – brak klucza w: "
                          f"{fmt_intervals(nokey)} (dodaj klucz albo zmień zakres życia)"})
        out = set(range(int(rng[0]), int(rng[1]) + 1))
        for pc in pieces:
            iv = next(L for L in life if L[0] <= pc[0] <= L[1])     # the life interval of this piece
            a, b = expand_to_keys(pc, [k for k in keys if iv[0] <= k <= iv[1]], iv)
            out |= set(range(a, b + 1))
        return sorted(out)
    if not wa:
        return _shot_frames()
    keys = [int(k) for k in _objects().keys(name)]
    if not any(wa[0] <= k <= wa[1] for k in keys):
        # user decision 2026-10-15: SAM3 needs at least one key inside the work area (no silent propagation from outside).
        # The work area is one per shot (set e.g. for another object): the dialog offers it extended to the nearest key.
        near = min(keys, key=lambda k: min(abs(k - wa[0]), abs(k - wa[1]))) if keys else None
        raise HTTPException(status_code=409, detail={
            "code": "no_key_in_range", "range": wa, "keys": sorted(keys), "object": name,
            "suggest": [min(wa[0], near), max(wa[1], near)] if near is not None else None,
            "detail": (f"Obiekt „{name}” nie ma klatki kluczowej w zakresie pracy F{wa[0]}–{wa[1]} (jego klucze: "
                       f"{', '.join(f'F{k}' for k in sorted(keys))}) – rozszerz zakres albo dodaj klucz w zakresie"
                       if keys else f"Obiekt „{name}” nie ma jeszcze żadnej klatki kluczowej – postaw punkty SAM 3.1")})
    a, b = expand_to_keys(wa, keys, _shot_range())
    return list(range(a, b + 1))


def _require_core_on(name: str, frames: List[int], what: str = "Rdzeń") -> None:
    """409 (code range_missing + missing intervals) when the object's core does not cover `frames`."""
    from engine.workarea import core_coverage, missing_detail, need_missing, object_life
    cov = core_coverage(_objects().dir(name))
    if cov is None:
        return               # no core at all: the stage check says „najpierw …”
    miss = need_missing((frames[0], frames[-1]), cov, object_life(_objects().get(name)))
    if miss:
        lbl = "całym ujęciu" if frames == _shot_frames() else f"zakresie pracy F{frames[0]}–{frames[-1]}"
        raise HTTPException(status_code=409, detail=missing_detail(what, lbl, {name: miss}))


@app.get("/api/object/{name}/stages")
def get_object_stages(name: str):
    """Stage strip of the objects panel: done / stale / todo / locked + the next action."""
    from engine.stages import object_stages
    if not STATE.get("work_dir"):
        raise HTTPException(status_code=400, detail="Brak otwartego projektu")
    fr = _shot_frames()
    info = object_stages(_objects(), name, Path(STATE["work_dir"]), (fr[0], fr[-1]) if fr else None,
                         mplate=_mask_plate_denoise(), work_range=_work_area())
    # user rule 2026-10-16: a stage whose model is not downloaded / installed is unavailable (locked, with the reason)
    from engine.stage_models import apply_gate, edge_engines, effective_edge_engine, model_gate
    from engine.stages import STEPS
    cfg = load_config()
    apply_gate(info, model_gate(cfg), {sid: members for _n, sid, _l, members in STEPS})
    # stage 5 engine (user decision 2026-10-21): menu in the stage bar only when both engines are installed
    inst = edge_engines(cfg)
    info["edge_engines"] = inst
    info["edge_engine"] = effective_edge_engine(_objects().get(name).get("edge_engine"), inst)
    from engine.sapiens2 import DEFAULT_MODEL as _SAPIENS2
    from engine.stage_models import hf_cached
    info["band_seed"] = hf_cached(_SAPIENS2)      # „Zaproponuj pas (Sapiens2-seg-0.4B)” available (2026-10-22)
    block = _plate_gate()["block"]
    if block:   # Z26: plate QA undecided -> nothing of the object can run (results on disk stay visible)
        for x in info["stages"] + info["steps"]:
            if x["state"] != "done":
                x["state"], x["why"] = "locked", block
        info["steps"][0].update(state="locked", why=block)
        info["plate_block"] = block
    return info


def _ws_progress(kind: str, name: str):
    loop = asyncio.get_running_loop()

    def cb(step: str, done: int, total: int):
        JOBS.progress(step, done, total)
        asyncio.run_coroutine_threadsafe(ws_manager.broadcast(
            {"type": kind, "object": name, "step": step, "done": done, "total": total}), loop)
    return cb


def _crops_needed(name: str) -> Optional[str]:
    """Why the crops must be (re)computed before the core, None = the current ones hold every user key."""
    from engine.crop import crops_cover_keys, load_crops
    store = _objects()
    cp = store.dir(name) / "crops.json"
    if not cp.exists():
        return "brak kadrów"
    segs = load_crops(cp)
    span = _life_span(name)
    # bug 2026-11-30 (SH160_170 pajak_noga): crops computed before the life range was set stayed on the whole shot (34
    # segments chasing other objects) and every stage ran in all of them -> crops reaching outside the life are redone
    # (the same check locks the stages after the core: engine.stages.crops_outside_life)
    from engine.stages import crops_outside_life
    bad = crops_outside_life(store, name)
    if bad:
        return bad
    boxes = {}
    for f, k in store.keys(name).items():
        if k.get("author") != "user" or (span and not span[0] <= f <= span[1]):   # a key outside the life is ignored
            continue
        ys, xs = np.where(store.key_mask(name, f))
        if len(xs):
            boxes[f] = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    return crops_cover_keys(segs, boxes)


CROP_REFIT_RATIO = 1.5    # a segment this many times wider than its core needs is re-planned from the core


def _refit_crops_from_core(name: str) -> Optional[str]:
    """After the core (user decision 2026-11-30, SH160_170 pajak_noga: 6880-px crops for a ~3000-px object): when a crop
    segment is >= CROP_REFIT_RATIO × the square its frames' core masks need, the crops are planned again from the core
    boxes (the same plan_segments rule, no SAM run) inside the object's life span. Manual crops and imported cores are
    left alone. Returns why the crops were redone, None when they fit."""
    from engine.core_import import core_source
    from engine.crop import load_crops, plan_segments, save_crops, smooth_bboxes, square_crop
    store = _objects()
    od = store.dir(name)
    obj = store.get(name)
    cp = od / "crops.json"
    from engine.invert import inverted
    if core_source(od) or inverted(obj) or not cp.exists():     # inverted: the crops belong to the selection
        return None
    segs = load_crops(cp)
    if not segs or any(s.manual for s in segs):
        return None
    span = _life_span(name)
    frames = [f for f in _shot_frames() if not span or span[0] <= f <= span[1]]
    w, h = _plate_size()
    boxes: Dict[int, Tuple[float, float, float, float]] = {}
    for f in frames:
        m = cv2.imread(str(od / "core" / f"c_{f:04d}.png"), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        ys, xs = np.nonzero(m > 127)
        if len(xs):
            sx, sy = w / m.shape[1], h / m.shape[0]
            boxes[f] = (xs.min() * sx, ys.min() * sy, (xs.max() + 1) * sx, (ys.max() + 1) * sy)
    if not boxes:
        return None
    cfg = load_defaults().get("crop", {})
    for_ltx = obj.get("edge_mode") == "ltx"
    snap = int(cfg.get("ltx_snap_multiple", 32) if for_ltx else cfg.get("snap_multiple", 16))
    loose = []
    for s in segs:
        bs = [boxes[f] for f in range(s.first, s.last + 1) if f in boxes]
        if not bs:
            continue
        u = (min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs))
        need, _ = square_crop((u[0] + u[2]) / 2, (u[1] + u[3]) / 2, max(u[2] - u[0], u[3] - u[1]), w, h,
                              float(cfg.get("pad_ratio", 1.10)), float(cfg.get("min_margin_px", 64)), snap)
        if s.crop[2] >= CROP_REFIT_RATIO * need[2]:
            loose.append((s.seg_id, int(s.crop[2]), int(need[2])))
    if not loose:
        return None
    new = plan_segments(smooth_bboxes([boxes.get(f) for f in frames]), frames[0], w, h, cfg,
                        thin_parts="thin_parts" in obj.get("flags", []), for_ltx=for_ltx)
    if not new:
        return None
    save_crops(cp, new, {"flags": {}, "refit_from_core": {"loose": [list(x) for x in loose], "segments_before": len(segs)}})
    store.update(name, tool={"status": "kadry dopasowane do rdzenia"})
    return (f"kadry za duże względem rdzenia: {len(loose)} odc., np. {loose[0][1]} px zamiast ~{loose[0][2]} px "
            f"({len(segs)} → {len(new)} odc.)")


def _life_span(name: str) -> Optional[Tuple[int, int]]:
    """First and last frame of the object's life range (None = no life range: the whole shot). Crops are computed on
    this span (one contiguous run for the coarse track; gaps between life pieces are harmless)."""
    from engine.workarea import object_life
    life = object_life(_objects().get(name))
    if not life:
        return None
    return int(min(a for a, _ in life)), int(max(b for _, b in life))


@app.post("/api/object/{name}/compute_all")
@long_job("Przelicz nieaktualne: {name}")
async def compute_all(name: str):
    """„▶▶ Przelicz nieaktualne” (user decision 2026-10-15): crops only when missing or when a user key no longer fits its
    crop, then the core on the whole shot (unchanged intervals from the cache) – the mask in every frame. Repeated
    after adding / removing keys it recomputes only the changed intervals."""
    _require_stage(name, "crops")
    frames = _core_frames(name)       # work area extended to the nearest keys (crops always cover the whole shot)
    loop = asyncio.get_running_loop()
    reason = await loop.run_in_executor(None, lambda: _crops_needed(name))
    crops = None
    if reason:
        JOBS.progress(f"Kadrowanie ({reason})")
        crops = await loop.run_in_executor(None, lambda: _compute_crops(name))
    await loop.run_in_executor(None, _held_ready)
    pipe = _pipeline()
    cb = _ws_progress("object_progress", name)
    try:
        res = await loop.run_in_executor(None, lambda: pipe.run_core(name, frames, cb))
        # user decision 2026-11-30: crops much larger than the object's real mask (the coarse track chased something
        # else) are planned again from the core's boxes and the core runs once more in them (never twice in a row)
        refit = await loop.run_in_executor(None, lambda: _refit_crops_from_core(name))
        if refit:
            JOBS.progress(f"Kadrowanie z rdzenia ({refit})")
            res = await loop.run_in_executor(None, lambda: pipe.run_core(name, frames, cb))
    except (RuntimeError, FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=409, detail=str(e))
    m12 = await _auto_mask12(pipe, name)
    return {"success": True, "mask12_error": m12, "frames": [frames[0], frames[-1]], "work_area": _work_area(),
            "whole_shot": frames == _shot_frames(), "crops_recomputed": bool(reason), "crops_reason": reason,
            "crops_refit": refit,
            "crop_segments": len(crops["segments"]) if crops else None, "crop_flags": (crops or {}).get("flags") or {},
            "life_hints": getattr(res, "life_hints", []), "front_missing": getattr(res, "front_missing", []),
            "uncertain": res.uncertain, "suggested_keys": res.suggested_keys,
            "recomputed": res.recomputed_intervals, "cached": res.cached_intervals}


def _held_ready(proj=None) -> None:
    """Held frames are found before SAM 3.1 starts (engine/held.py): the background comparison waits while a job runs."""
    from engine.held import ensure
    from engine.qa import default_workers

    def step(done, total):
        JOBS.progress("Porównanie klatek (zatrzymane klatki)", done, total)
        return True
    proj = proj or STATE.get("shot_project")
    if proj is not None:
        ensure(proj, max(1, default_workers() // 3), step)


async def _auto_mask12(pipe, name: str) -> Optional[str]:
    """Stage 1 done: the mask 1+2 (stabilised core) on every frame the core covers -> core_fix/ (objects without brush
    corrections; 2026-10-22: stage 3 band lines read it instead of recomputing ~0.5 s per frame). Never fails the core:
    an error comes back as the reason (the endpoint returns it as `mask12_error`, the UI shows it). „Przerwij” is NOT
    swallowed (2026-11-20, SH160_020 „tlo”: the job said done, nothing was written and the export stabilised all
    148 frames again) – the job ends cancelled."""
    from engine.workarea import core_coverage
    try:
        if not hasattr(pipe, "write_mask12"):
            return None
        cov = core_coverage(_objects().dir(name)) or []
        frames = [f for f in _shot_frames() if any(a <= f <= b for a, b in cov)]
        if not frames:
            return None
        JOBS.progress("Rdzeń + poprawki (wygładzony rdzeń) na dysk", 0, len(frames))
        # the callback is built HERE, on the event loop: _ws_progress asks for the running loop, and inside the executor
        # lambda (a worker thread) that raised „no running event loop” – swallowed below, so stage 1 never wrote the
        # mask 1+2 nor the stabilised core cache, and stage 3 / the export stabilised every frame again (2026-11-20)
        cb = _ws_progress("object_progress", name)
        await asyncio.get_running_loop().run_in_executor(None, lambda: pipe.write_mask12(name, frames, cb))
        return None
    except JobCancelled:
        raise
    except Exception as e:   # the core is there; stage 3 / the export compute the mask themselves as before
        logging.getLogger(__name__).warning("rdzeń + poprawki po rdzeniu %s: %s", name, e)
        return str(e) or e.__class__.__name__


@app.post("/api/object/{name}/run")
@long_job("Licz ujęcie: {name}")
async def run_object_core(name: str):
    """Core SAM 3.1 on the whole shot from the keys (7.2); intervals with unchanged inputs come from cache."""
    _require_stage(name, "core")
    await asyncio.get_running_loop().run_in_executor(None, _held_ready)
    pipe = _pipeline()
    cb = _ws_progress("object_progress", name)
    frames = _core_frames(name)
    try:
        res = await asyncio.get_running_loop().run_in_executor(None, lambda: pipe.run_core(name, frames, cb))
    except (RuntimeError, FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=409, detail=str(e))
    m12 = await _auto_mask12(pipe, name)
    return {"success": True, "mask12_error": m12, "frames": [frames[0], frames[-1]], "life_hints": getattr(res, "life_hints", []),
            "front_missing": getattr(res, "front_missing", []),
            "uncertain": res.uncertain, "suggested_keys": res.suggested_keys,
            "recomputed": res.recomputed_intervals, "cached": res.cached_intervals}


def _refuse_imported_core(name: str) -> None:
    """SAM 3.1 would overwrite the user's external mask (engine/core_import.py) – 409 with the way out."""
    from engine.core_import import core_source
    if core_source(_objects().dir(name)):
        raise HTTPException(status_code=409, detail="Rdzeń tego obiektu to wczytana maska zewnętrzna – SAM 3.1 by ją "
                            "nadpisał. „Wczytaj maskę” ponownie albo „Wróć do SAM 3.1” (etap 1), potem przelicz.")


class CoreImportRequest(BaseModel):
    path: str
    threshold: float = 0.5


@app.post("/api/object/{name}/core_import")
@long_job("Wczytaj maskę: {name}")
async def core_import_object(name: str, req: CoreImportRequest):
    """Stage 1 alternative (user request 2026-11-20): the user's external mask sequence (EXR / PNG / TIFF alpha) as the
    core instead of SAM 3.1 – core/, core_soft/, crops.json and one key per crop segment (engine/core_import.py).
    The core stabilisation is not computed here: stages 3 / 4 / 5 / 7 and the export compute it on first use."""
    from engine.core_import import import_core
    from engine.keys import KeyHistory
    store = _objects()
    obj = store.get(name)
    w, h = _plate_size()
    cb = _ws_progress("object_progress", name)
    from engine.core_import import core_source
    from engine.invert import flip_imported_core
    keep = bool(obj.get("core_invert")) and core_source(store.dir(name)) is not None     # „Wczytaj ponownie” keeps the switch
    try:
        info = await asyncio.get_running_loop().run_in_executor(None, lambda: import_core(
            store, name, req.path, _shot_frames(), w, h, threshold=req.threshold,
            crop_cfg=load_defaults().get("crop", {}), thin_parts="thin_parts" in obj.get("flags", []),
            for_ltx=obj.get("edge_mode") == "ltx", key_history=KeyHistory(store, name), progress_cb=cb,
            cancel_check=JOBS.check))
        store.update(name, core_invert=keep)      # a mask loaded over a SAM 3.1 core starts as it is in the file
        if keep:
            flip_imported_core(store.dir(name), True)
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(status_code=409, detail=str(e))
    return {"success": True, **info}


@app.delete("/api/object/{name}/core_import")
@object_edit
def core_import_remove(name: str):
    """„Wróć do SAM 3.1”: the imported core removed from disk for good (keys stay) – then „▶▶ Przelicz nieaktualne”."""
    from engine.core_import import remove_import
    from engine.deletion import human
    try:
        freed = remove_import(_objects(), name)
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
    return {"success": True, "freed_bytes": freed, "freed": human(freed)}


class FinalizeRequest(BaseModel):
    edge_mode: Optional[str] = None
    stage: Optional[str] = None      # "matanyone" = stage 3: MatAnyone2 on the mask 1+2, matte zones skipped (base version)


@app.post("/api/object/{name}/core_fix")
@long_job("Zastosuj poprawki: {name}")
async def core_fix_object(name: str):
    """Stage 2 „▶▶ Zastosuj poprawki” (2026-10-15): the mask 1+2 (SAM 3.1 core + brush corrections propagated by
    CoTracker3) on every frame the core covers -> core_fix/ (view=core_fix, export source "core")."""
    from engine.workarea import core_coverage
    _require_stage(name, "cotracker")
    cov = core_coverage(_objects().dir(name)) or []
    frames = [f for f in _shot_frames() if any(a <= f <= b for a, b in cov)]
    if not frames:
        raise HTTPException(status_code=409, detail="Brak rdzenia – „▶▶ Przelicz nieaktualne” (etap 1)")
    pipe = _pipeline()
    cb = _ws_progress("object_progress", name)
    try:
        info = await asyncio.get_running_loop().run_in_executor(None, lambda: pipe.build_core_fix(name, frames, cb))
    except (RuntimeError, FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=409, detail=str(e))
    return {"success": True, "frames": [frames[0], frames[-1]], **info}


@app.post("/api/object/{name}/finalize")
@long_job("Przelicz finalnie: {name}")
async def finalize_object(name: str, req: FinalizeRequest = FinalizeRequest()):
    """'Przelicz finalnie' (7.3a) -> runs/v### on the work area (whole shot without one); the core must cover it.
    `stage="matanyone"`: stage 3 of the 2026-10-15 layout (edge MatAnyone2, only the brush corrections, no matte zones)."""
    if req.stage not in (None, "matanyone"):
        raise HTTPException(status_code=400, detail="stage: matanyone (albo brak = „Przelicz finalnie” z etapu 5)")
    asked = name
    frames = _work_frames()
    _require_core_on(name, frames)
    _require_stage(name, req.stage or "final")
    pipe = _pipeline()
    cb = _ws_progress("object_progress", name)
    from engine.zones import MissingFront
    try:
        _, rep, run_dir = await asyncio.get_running_loop().run_in_executor(
            None, lambda: pipe.finalize(name, frames, req.edge_mode, cb, stage=req.stage))
    except MissingFront as e:
        raise _missing_front_409(e)
    except (RuntimeError, FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=409, detail=str(e))
    from engine.export import mark_dependents
    deps = mark_dependents(_objects(), name)
    rj = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    return {"success": True, "run": run_dir.name, "report": rep.to_dict(), "dependents_to_recompute": deps,
            "frames": [frames[0], frames[-1]], "whole_shot": frames == _shot_frames(), "object": name, "asked": asked,
            "group": rj.get("group"), "group_outside_crop_px": rj.get("group_outside_crop_px")}


class LtxSettingsRequest(BaseModel):
    guide: Optional[str] = None          # plain | isolate | steer
    max_side: Optional[int] = None
    max_frames: Optional[int] = None
    overlap: Optional[int] = None
    seed: Optional[int] = None
    region_px: Optional[float] = None
    region_soft_px: Optional[float] = None
    combine: Optional[str] = None        # band (the one band of every stage) | raw (no band) – 2026-10-24
    core_erode_px: Optional[int] = None
    feather_px: Optional[float] = None   # band mode: inset feather into the core
    mask_source: Optional[str] = None    # core | matanyone | vitmatte (2026-10-16)


def _ltx_status() -> Dict[str, Any]:
    """Models of stage LTX-2.5 (present / missing with size and repo) + the Comfy nodes it needs."""
    from engine.ltx_alpha import COND_NODES, cond_file, missing_nodes, models_status
    cfg = load_config()
    models = models_status(cfg.get("models_dir"))
    try:
        info = _comfy_client().get_object_info()
        nodes = missing_nodes(info) if info is not None else None   # None = ComfyUI not answering
        cond_nodes = bool(info) and all(n in info for n in COND_NODES)
    except Exception:
        nodes, cond_nodes = None, False    # Comfy not running: unknown
    miss = [m for m in models if m["needed"] and not m["present"]]
    cf = cond_file(cfg.get("models_dir"))
    return {"models": models, "missing_models": [m["file"] for m in miss],
            "missing_gb": round(sum(m["gb"] for m in miss), 1), "missing_nodes": nodes,
            # the empty prompt encoded once (2026-11-06): used when Comfy has our PlateMatte nodes for it
            "cond_path": str(cf) if cf and cond_nodes else None, "cond_saved": bool(cf and cf.exists()),
            "ready": not miss and nodes == []}


@app.get("/api/object/{name}/ltx")
def ltx_info(name: str):
    """Stage „LTX-2.5 Alpha-Gen”: the object's settings (defaults.json "ltx" <- object `ltx`), the stage result, models."""
    from engine.ltx_alpha import COMBINES, GUIDES, object_settings
    from engine.stages import stage_run
    store = _objects()
    obj = store.get(name)
    run, ok, why = stage_run(store, name, "ltx")
    return {"settings": object_settings(obj), "guides": list(GUIDES), "combines": list(COMBINES),
            "run": run, "valid": ok, "why": why, **_ltx_status()}


@app.put("/api/object/{name}/ltx")
@object_edit
def ltx_set(name: str, req: LtxSettingsRequest):
    from engine.ltx_alpha import ltx_settings, object_settings
    from engine.objband import save_sliders, slider_fields
    store = _objects()
    body = req.model_dump()
    # the band sliders: the one save path of every palette (engine/objband.save_sliders – the shared object band, or
    # the stage's own fields when detached); the rest of the body = the stage's own settings
    save_sliders(store, name, "ltx", body)
    for k in slider_fields("ltx").values():
        body[k] = None
    cur = dict(store.get(name).get("ltx") or {})
    cur.update({k: v for k, v in body.items() if v is not None})
    clean = ltx_settings({"ltx": cur})
    store.update(name, ltx={k: clean[k] for k in cur})
    return {"success": True, "settings": object_settings(store.get(name))}


def _ltx_preview_settings(name: str, overrides: Dict[str, Any]) -> Dict[str, Any]:
    """The object's LTX-2.5 settings with the palette values not saved yet (query parameters)."""
    from engine.ltx_alpha import ltx_settings
    cur = dict(_objects().get(name).get("ltx") or {})
    cur.update({k: v for k, v in overrides.items() if v is not None})
    from engine.ltx_alpha import object_settings
    base = object_settings(_objects().get(name))
    return ltx_settings({"ltx": {**base, **cur}})


def _preview_band_owner(name: str, stage: str, s: Dict[str, Any]) -> Dict[str, Any]:
    """The palette preview settings `s` (built from the stage dict alone, so their band lost its owner – the shared band
    became an own band with another tracking cache) with the band of the object as the run reads it
    (_stage_settings: owner, points, shared) and the palette's slider values on top (2026-11-24: the preview points =
    the run's points)."""
    from engine.objband import BandSettings
    real = _stage_settings(stage, _objects().get(name))["band"]
    b = BandSettings(**{**dict(real), **{k: s["band"][k] for k in ("out_px", "in_px", "inset_feather_px",
                                                                   "outer_feather_px") if k in s["band"]}})
    return {**s, "band": b}


@app.get("/api/object/{name}/ltx_preview/{frame}")
def ltx_preview(name: str, frame: int, what: str = "band", region_px: Optional[float] = None,
                region_soft_px: Optional[float] = None, core_erode_px: Optional[int] = None,
                combine: Optional[str] = None, mask_source: Optional[str] = None, feather_px: Optional[float] = None):
    """LTX-2.5 palette (2026-10-16), live: what=band – 128 = where the LTX-2.5 matte is kept, 255 = forced 1 (proxy PNG);
    what=alpha – the current LTX-2.5 version's raw matte re-limited with these values (404 without an LTX-2.5 version)."""
    s = _ltx_preview_settings(name, {"region_px": region_px, "region_soft_px": region_soft_px,
                                     "core_erode_px": core_erode_px, "combine": combine, "mask_source": mask_source,
                                     "feather_px": feather_px})
    s = _preview_band_owner(name, "ltx", s)
    try:
        band, alpha = _pipeline().ltx_frame_preview(name, frame, s, span=_band_frames(name, frame))
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    if what == "alpha" and alpha is None:
        raise HTTPException(status_code=404, detail="Brak wyniku LTX-2.5 – podgląd wyniku po „▶ Policz LTX-2.5”")
    m = band if what != "alpha" else (np.clip(alpha, 0, 1) * 255).astype(np.uint8)
    sc = _proxy_scale()
    w, h = _plate_size()
    small = cv2.resize(m, (max(1, round(w * sc)), max(1, round(h * sc))),
                       interpolation=cv2.INTER_NEAREST if what != "alpha" else cv2.INTER_AREA)
    return _png_response(small)


@app.post("/api/object/{name}/ltx/refinish")
@long_job("LTX-2.5 – suwaki na wynik: {name}", quiet=True)
async def ltx_refinish(name: str, auto: bool = False):
    """„Zastosuj suwaki na wynik” (2026-10-16): the current LTX-2.5 version's raw mattes limited again with the saved
    region / mask settings -> a new version (no model run)."""
    pipe = _pipeline()
    cb = _ws_progress("object_progress", name)
    try:
        run = await asyncio.get_running_loop().run_in_executor(None, lambda: pipe.ltx_refinish(name, _work_frames(), progress_cb=cb, auto=auto))
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=409, detail=str(e))
    return {"success": True, "run": run, "object": name}


@app.post("/api/object/{name}/ltx")
@long_job("LTX-2.5 Alpha-Gen: {name}")
async def ltx_compute(name: str):
    """Stage „LTX-2.5 Alpha-Gen” (user decision 2026-10-16): LTX-2.5 IC-LoRA Alpha-Gen on the work area, guided by the
    mask 1+2 (other objects painted out of the guide), limited to the object -> runs/v### (tool.stage_runs.ltx).
    A member of a group computes on its own (PLAN_GROUP_COMPOSE, 2026-10-29)."""
    asked = name
    st = _ltx_status()
    if st["missing_models"]:
        raise HTTPException(status_code=409, detail="Brak modeli LTX-2.5 (" + ", ".join(st["missing_models"]) +
                            f"; {st['missing_gb']} GB) – Doktor → „Zainstaluj LTX-2.5”")
    if st["missing_nodes"] is None:
        raise HTTPException(status_code=503, detail=f"ComfyUI nie odpowiada na {_comfy_client().base_url} – uruchom go "
                            "albo sprawdź port w Doktorze")
    if st["missing_nodes"]:
        raise HTTPException(status_code=409, detail="Comfy bez węzłów LTX-2.5: " + ", ".join(st["missing_nodes"]) +
                            " – zaktualizuj ComfyUI (≥ 0.39) / zainstaluj ComfyUI-PlateMatte")
    frames = _work_frames()
    _require_core_on(name, frames)
    _require_stage(name, "ltx")
    pipe = _pipeline()
    cb = _ws_progress("object_progress", name)
    try:
        run = await asyncio.get_running_loop().run_in_executor(
            None, lambda: pipe.ltx_run(name, frames, progress_cb=cb, cond_path=st.get("cond_path")))
    except (RuntimeError, FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=409, detail=str(e))
    rj = json.loads((_objects().dir(name) / "runs" / run / "run.json").read_text(encoding="utf-8"))
    return {"success": True, "run": run, "object": name, "asked": asked, "frames": [frames[0], frames[-1]],
            "seconds": rj.get("seconds"), "batches": rj.get("ltx_batches"), "group": rj.get("group")}


class VmmSettingsRequest(BaseModel):
    base: Optional[str] = None           # core (mask 1+2) | matanyone (stage-3 result)
    reach_px: Optional[float] = None     # the band (engine/bandsys.py, one in every stage): outside the base edge
    inset_px: Optional[float] = None     # ... inside it
    feather_px: Optional[float] = None   # the inset feather (from the inner band edge)
    outer_feather_px: Optional[float] = None   # the outer feather (from the outer band edge)
    band_points: Optional[List[Dict[str, Any]]] = None   # Ctrl+Z of the band points (static/bandpoints.js): the points
    band_ref_out: Optional[float] = None                 # as they were, with the sliders' reference (None = none)
    band_ref_in: Optional[float] = None
    max_side: Optional[Union[Literal["auto"], int]] = None   # auto = by the GPU memory (videomama.resolve_auto)
    batch: Optional[Union[Literal["auto"], int]] = None
    overlap: Optional[Union[Literal["auto"], int]] = None
    seed: Optional[int] = None
    offload: Optional[str] = None        # auto | on | off


def _vmm_status() -> Dict[str, Any]:
    """Stage VideoMaMa: weight files (present / missing), the Comfy nodes it needs (None = Comfy not answering)."""
    from engine.videomama import missing_nodes, models_status
    cfg = load_config()
    models = models_status(cfg.get("models_dir"))
    try:
        info = _comfy_client().get_object_info()
        nodes = missing_nodes(info) if info is not None else None   # None = ComfyUI not answering, not "no nodes"
    except Exception:
        nodes = None
    miss = [m for m in models if not m["present"]]
    return {"models": models, "missing_models": [f"{m['dir']}/{m['file']}" for m in miss],
            "missing_gb": round(sum(m["gb"] for m in miss), 1), "missing_nodes": nodes,
            "ready": not miss and nodes == []}


@app.get("/api/object/{name}/videomama")
def vmm_info(name: str):
    """Stage „VideoMaMa” (2026-10-16): the object's settings (defaults.json "videomama" <- object `videomama`), the
    stage result, weights / nodes."""
    from engine.stages import stage_run
    from engine.videomama import AUTO_KEYS, BASES, object_settings, offload_on, resolve_auto
    from engine.vram_fit import card_gb
    store = _objects()
    run, ok, why = stage_run(store, name, "videomama")
    s, card = object_settings(store.get(name)), card_gb()
    auto = resolve_auto({**s, "max_side": "auto", "overlap": "auto"}, card,
                        offload=offload_on(s, {"devices": [{"vram_total": (card or 0) * 2 ** 30}]}))
    auto["batch"] = resolve_auto({**s, "batch": "auto"})["batch"]
    # `auto` = what "auto" means on this card (the run may go lower when other programs hold its memory)
    return {"settings": s, "auto": {k: auto[k] for k in AUTO_KEYS}, "card_gb": card, "bases": list(BASES), "run": run, "valid": ok, "why": why,
            **_vmm_status()}


@app.put("/api/object/{name}/videomama")
@object_edit
def vmm_set(name: str, req: VmmSettingsRequest):
    """Stage VideoMaMa settings of the object (base, the band sliders, resolution, batch / overlap)."""
    from engine.objband import save_sliders, slider_fields
    from engine.videomama import object_settings, vmm_settings
    store = _objects()
    body = req.model_dump()
    save_sliders(store, name, "videomama", body)   # the band sliders: the one save path of every palette (engine/objband)
    for k in slider_fields("videomama").values():
        body[k] = None
    cur = dict(store.get(name).get("videomama") or {})
    cur.pop("protect_px", None)   # the former protect composition (gone 2026-10-24)
    cur.update({k: v for k, v in body.items() if v is not None and k not in ("band_ref_out", "band_ref_in")})
    if body.get("band_points") is not None:   # restoring the band points: their reference goes with them (also None)
        cur["band_ref_out"], cur["band_ref_in"] = body.get("band_ref_out"), body.get("band_ref_in")
    clean = vmm_settings({"videomama": cur})
    store.update(name, videomama={k: clean[k] for k in cur})
    return {"success": True, "settings": object_settings(store.get(name))}


@app.get("/api/object/{name}/videomama_preview/{frame}")
def vmm_preview(name: str, frame: int, what: str = "band", base: Optional[str] = None, reach_px: Optional[float] = None,
                inset_px: Optional[float] = None, feather_px: Optional[float] = None, outer_feather_px: Optional[float] = None):
    """VideoMaMa palette, live: what=band – 128 = the band, 255 = the base deeper inside (proxy PNG); what=alpha –
    the current VideoMaMa version's raw matte put over the base with these values (404 without a VideoMaMa version)."""
    from engine.videomama import object_settings, vmm_settings
    cur = dict(object_settings(_objects().get(name)))
    cur.update({k: v for k, v in {"base": base, "reach_px": reach_px, "inset_px": inset_px,
                                  "feather_px": feather_px, "outer_feather_px": outer_feather_px}.items() if v is not None})
    s = _preview_band_owner(name, "videomama", vmm_settings({"videomama": cur}))
    try:
        band, alpha = _pipeline().vmm_frame_preview(name, frame, s, span=_band_frames(name, frame))
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    if what == "alpha" and alpha is None:
        raise HTTPException(status_code=404, detail="Brak wyniku VideoMaMa – podgląd wyniku po „▶ Policz VideoMaMa”")
    m = band if what != "alpha" else (np.clip(alpha, 0, 1) * 255).astype(np.uint8)
    sc = _proxy_scale()
    w, h = _plate_size()
    small = cv2.resize(m, (max(1, round(w * sc)), max(1, round(h * sc))),
                       interpolation=cv2.INTER_NEAREST if what != "alpha" else cv2.INTER_AREA)
    return _png_response(small)


@app.post("/api/object/{name}/videomama/refinish")
@long_job("VideoMaMa – suwaki na wynik: {name}", quiet=True)
async def vmm_refinish(name: str, auto: bool = False):
    """„✚ Suwaki na wynik”: the current VideoMaMa version's raw mattes put over the base again with the saved base and
    band sliders -> a new version (no model run)."""
    pipe = _pipeline()
    cb = _ws_progress("object_progress", name)
    try:
        run = await asyncio.get_running_loop().run_in_executor(None, lambda: pipe.vmm_refinish(name, _work_frames(), progress_cb=cb, auto=auto))
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=409, detail=str(e))
    return {"success": True, "run": run, "object": name}


@app.post("/api/object/{name}/videomama")
@long_job("VideoMaMa: {name}")
async def vmm_compute(name: str):
    """Stage „VideoMaMa” (user decision 2026-10-16): VideoMaMa on the work area guided by the mask 1+2, put over the
    base (mask 1+2 or the stage-3 result) -> runs/v### (tool.stage_runs.videomama)."""
    asked = name
    st = _vmm_status()
    if st["missing_models"]:
        raise HTTPException(status_code=409, detail=f"Brak wag VideoMaMa ({len(st['missing_models'])} plików, "
                            f"{st['missing_gb']} GB) – Doktor → „Zainstaluj VideoMaMa”")
    if st["missing_nodes"] is None:
        c = _comfy_client()
        raise HTTPException(status_code=503, detail=f"ComfyUI nie odpowiada na {c.base_url} – uruchom go albo sprawdź "
                            "port w Doktorze")
    if st["missing_nodes"]:
        raise HTTPException(status_code=409, detail="Comfy bez węzłów VideoMaMa: " + ", ".join(st["missing_nodes"]) +
                            " – Doktor → „Zainstaluj VideoMaMa”, potem restart ComfyUI")
    frames = _work_frames()
    _require_core_on(name, frames)
    _require_stage(name, "videomama")
    pipe = _pipeline()
    cb = _ws_progress("object_progress", name)
    models_dir = load_config().get("models_dir")
    try:
        run = await asyncio.get_running_loop().run_in_executor(
            None, lambda: pipe.vmm_run(name, frames, Path(models_dir) if models_dir else None, progress_cb=cb))
    except (RuntimeError, FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=409, detail=str(e))
    rj = json.loads((_objects().dir(name) / "runs" / run / "run.json").read_text(encoding="utf-8"))
    return {"success": True, "run": run, "object": name, "asked": asked, "frames": [frames[0], frames[-1]],
            "seconds": rj.get("seconds"), "batches": rj.get("vmm_batches"), "group": rj.get("group")}
class AnalyzeRequest(BaseModel):
    run: str                           # the base version (or a stage name: matanyone | videomama | vitmatte | ltx | core_base)
    thr_px: float = 0.5                # proposal: |median offset| > thr_px ...
    min_frames: int = 5                # ... for >= min_frames frames in a row


def _analysis_target(name: str, run: str) -> Tuple[str, str]:
    """(object, version) of an analysis request: a stage name -> that stage's version."""
    from engine.stages import stage_run
    o = _objects()
    if run in ("matanyone", "videomama", "vitmatte", "ltx", "core_base"):
        r, _, _ = stage_run(o, name, run)
        if not r:
            raise HTTPException(status_code=404, detail=f"Brak wyniku etapu „{run}” – policz go najpierw")
        run = r
    if not (o.dir(name) / "runs" / run / "run.json").exists():
        raise HTTPException(status_code=404, detail=f"Brak wersji {run}")
    return name, run


@app.post("/api/object/{name}/core_base")
@long_job("Rdzeń + poprawki jako wersja: {name}")
async def make_core_base(name: str):
    """Stage Eksperymenty: the mask 1+2 written as a version (reused while current), so it can be picked as a base
    like any stage result. Needs only the computed core (stages 1 + 2), not a MatAnyone2 / ViTMatte run."""
    frames = _work_frames()
    _require_core_on(name, frames)
    pipe = _pipeline()
    cb = _ws_progress("object_progress", name)
    from engine.zones import MissingFront
    try:
        run = await asyncio.get_running_loop().run_in_executor(
            None, lambda: pipe.core_base_run(name, frames, cb))
    except MissingFront as e:
        raise _missing_front_409(e)
    except (RuntimeError, FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=409, detail=str(e))
    return {"success": True, "run": run, "object": name}


@app.post("/api/object/{name}/analyze")
@long_job("Analiza wersji (QA + krawędź): {name}")
async def analyze_version(name: str, req: AnalyzeRequest):
    """Stage Eksperymenty (2026-10-16): QA + edge-correction proposals of the chosen base version (measured once)."""
    name, run = _analysis_target(name, req.run)
    pipe = _pipeline()
    cb = _ws_progress("object_progress", name)
    try:
        return {"success": True, "object": name, **(await asyncio.get_running_loop().run_in_executor(
            None, lambda: pipe.analyze_run(name, run, req.thr_px, req.min_frames, cb)))}
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.get("/api/object/{name}/edge_recount")
def edge_recount(name: str, v: str, thr_px: float = 0.5, min_frames: int = 5):
    """Live count of the proposals with other thresholds (saved measurements only; nothing written)."""
    name, run = _analysis_target(name, v)
    rdir = _objects().dir(name) / "runs" / run
    if not any((rdir / "edge").glob("e_*.npz")):
        raise HTTPException(status_code=404, detail="Wersja bez pomiaru krawędzi – „▶ Analizuj”")
    rc = _pipeline().edge_recount(rdir, thr_px, min_frames)
    return {"run": run, "n_fix": rc["n_fix"], "median_abs": rc["median_abs"],
            "pieces": [{k: p[k] for k in ("id", "first", "last", "n_frames", "median_px", "kind")} for p in rc["pieces"]]}


class ExperimentRequest(BaseModel):
    base: str                          # base version (or a stage name: matanyone | videomama | vitmatte | ltx | core_base)
    mode: str = "matanyone"            # edge engine: matanyone | backlit | core
    fix: List[str] = []                # edge pieces of the base to correct first (from „▶ Analizuj”)


@app.post("/api/object/{name}/experiment")
@long_job("Eksperyment z bazy: {name}")
async def experiment_from_base(name: str, req: ExperimentRequest):
    """Stage Eksperymenty (2026-10-16): „Przelicz z tej bazy” – the base version's mask -> threshold zones -> optional
    edge correction of the base -> edge engine -> a new version (QA + edge report, origin in run.json)."""
    name, run = _analysis_target(name, req.base)
    if req.mode == "backlit" and not _backlit_pattern():
        raise HTTPException(status_code=409, detail="Brak plate'u backlit – silnik „backlit” niedostępny")
    pipe = _pipeline()
    cb = _ws_progress("object_progress", name)
    from engine.zones import MissingFront
    try:
        new = await asyncio.get_running_loop().run_in_executor(
            None, lambda: pipe.experiment_from_base(name, run, req.mode, req.fix, cb))
    except MissingFront as e:
        raise _missing_front_409(e)
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=409, detail=str(e))
    from engine.export import mark_dependents
    deps = mark_dependents(_objects(), name)
    qa = json.loads((_objects().dir(name) / "runs" / new / "qa.json").read_text(encoding="utf-8"))
    return {"success": True, "run": new, "object": name, "base": run, "mode": req.mode, "fixed": len(req.fix),
            "gate_ok": qa.get("gate_ok"), "flicker_median": qa.get("flicker_median"),
            "pieces_to_fix": (qa.get("edge") or {}).get("pieces_to_fix"), "dependents_to_recompute": deps}


class EdgeFixRequest(BaseModel):
    run: Optional[str] = None          # base version (default: the active one)
    skip: List[str] = []               # piece ids the user unticked (never shifted)


@app.post("/api/object/{name}/edge_fix")
@long_job("Poprawka krawędzi: {name}")
async def apply_edge_fix(name: str, req: EdgeFixRequest = EdgeFixRequest()):
    """'Zastosuj poprawkę krawędzi' (Z27 pkt 1): the former automatic second round, as a new runs/v###."""
    _require_stage(name, "final")
    pipe = _pipeline()
    cb = _ws_progress("object_progress", name)
    from engine.zones import MissingFront
    try:
        _, rep, run_dir = await asyncio.get_running_loop().run_in_executor(
            None, lambda: pipe.apply_edge_fix(name, _shot_frames(), req.run, req.skip, cb))
    except MissingFront as e:
        raise _missing_front_409(e)
    except (RuntimeError, FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=409, detail=str(e))
    from engine.export import mark_dependents
    deps = mark_dependents(_objects(), name)
    return {"success": True, "run": run_dir.name, "report": rep.to_dict(), "dependents_to_recompute": deps}


@app.get("/api/object/{name}/edge_preview/{frame}")
def edge_preview_frame(name: str, frame: int, band_scale: Optional[float] = None, shift_px: Optional[float] = None,
                       band_out_px: Optional[float] = None, band_in_px: Optional[float] = None):
    """Stage 3 palette: preview of the MatAnyone2 edge before computing – proxy PNG, 255 = mask kept (mask 1+2 + shrink /
    grow), 128 = adaptive band where MatAnyone2 decides, 0 = background; slider values not yet saved can be passed.
    Headers X-MD-Source (mask12 | mask12+group), X-MD-Band-Px and X-MD-Outside-Crop-Px."""
    _objects().get(name)
    try:
        m, info = _pipeline().edge_preview(name, frame, band_scale, shift_px, band_out_px, band_in_px)
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    s = _proxy_scale()
    w, h = _plate_size()
    small = cv2.resize(m, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_NEAREST)
    r = _png_response(small)
    r.headers["X-MD-Source"] = info["source"]
    r.headers["X-MD-Band-Px"] = str(info["band_px"])
    r.headers["X-MD-Outside-Crop-Px"] = str(info["outside_crop_px"])
    return r


# ---- stage preview (user request 2026-10-17): a few frames of stage 3 / 4 / 5 before the long run on the whole shot;
# written to <object>/stage_preview/<stage>/, never a version / stage result (engine/stage_preview.py)
def _spv_engine(name: str, stage: str, engine: Optional[str] = None) -> Optional[str]:
    """Engine of a stage-5 preview: the one asked for, else the object's effective stage engine; None for other stages."""
    if stage != "vitmatte":
        return None
    from engine.stage_models import EDGE_ENGINES, edge_engines, effective_edge_engine
    if engine:
        if engine not in EDGE_ENGINES:
            raise HTTPException(status_code=400, detail="engine: " + " | ".join(EDGE_ENGINES))
        return engine
    return effective_edge_engine(_objects().get(name).get("edge_engine"), edge_engines(load_config()))


@app.post("/api/object/{name}/stage_preview/{frame}")
@long_job("Podgląd klatek: {name}", quiet=True)
async def stage_preview_compute(name: str, frame: int, stage: str):
    """Stage 5: the preview is computed with the object's current engine and kept per engine (slot
    "vitmatte" / "vitmatte@birefnet", 2026-10-22) – the other engine's preview stays for the comparison."""
    from engine import stage_preview as sp
    if stage not in sp.STAGES:
        raise HTTPException(status_code=400, detail="stage: " + " | ".join(sp.STAGES))
    engine = _spv_engine(name, stage)
    if stage == "videomama":
        st = _vmm_status()
        if st["missing_models"] or st["missing_nodes"]:
            raise HTTPException(status_code=409, detail="VideoMaMa niezainstalowany – Doktor → „Zainstaluj VideoMaMa”")
    pipe = _pipeline()
    win = sp.window(pipe._visible(name, _shot_frames()), frame, sp.WINDOW[stage])
    if not win:
        raise HTTPException(status_code=409, detail="obiekt nie jest widoczny w tej klatce")
    _require_core_on(name, win)
    _require_stage(name, stage)
    models_dir = load_config().get("models_dir")
    from engine.zones import MissingFront
    try:
        meta = await asyncio.get_running_loop().run_in_executor(
            None, lambda: sp.run(pipe, name, stage, frame, win, Path(models_dir) if models_dir else None, engine=engine))
    except MissingFront as e:
        raise _missing_front_409(e)
    except (RuntimeError, FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=409, detail=str(e))
    return {"success": True, "object": name, **meta}


@app.get("/api/object/{name}/stage_preview/{stage}")
def stage_preview_info(name: str, stage: str, engine: Optional[str] = None):
    """{exists, stage, center, frames, stale, seconds} of the last preview of this stage (stage 5: of `engine`,
    default the object's current engine)."""
    from engine import stage_preview as sp
    if stage not in sp.STAGES:
        raise HTTPException(status_code=400, detail="stage: " + " | ".join(sp.STAGES))
    owner = name
    eng = _spv_engine(owner, stage, engine)
    m = sp.read_meta(_objects(), owner, stage, eng)
    return {"exists": bool(m), **({"engine": eng, "slot": sp.slot(stage, eng)} if eng else {}), **(m or {})}


@app.get("/api/object/{name}/stage_preview/{stage}/{frame}")
def stage_preview_frame(name: str, stage: str, frame: int, engine: Optional[str] = None):
    """Proxy PNG of the preview alpha of `frame` (404 outside the preview window). Header X-MD-Stale: 1 = made with
    other settings than the current ones. Stage 5: `engine` picks the engine's preview."""
    from engine import stage_preview as sp
    if stage not in sp.STAGES:
        raise HTTPException(status_code=400, detail="stage: " + " | ".join(sp.STAGES))
    owner = name
    eng = _spv_engine(owner, stage, engine)
    p = sp.frame_path(_objects(), owner, stage, frame, eng)
    a = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) if p.exists() else None
    if a is None:
        raise HTTPException(status_code=404, detail="brak podglądu tej klatki")
    s = _proxy_scale()
    w, h = _plate_size()
    r = _png_response(cv2.resize(a, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA))
    m = sp.read_meta(_objects(), owner, stage, eng) or {}
    r.headers["X-MD-Stale"] = "1" if m.get("stale") else "0"
    return r


@app.get("/api/object/{name}/edge_pieces/{frame}")
def edge_pieces_frame(name: str, frame: int, v: Optional[str] = None):
    """Stage-4 overlay: contour samples of the pieces to correct in this frame, in plate px
    (kind halo = red / shrink, cut = blue / grow)."""
    from engine.crop import CropSegment
    from engine.pipeline import load_edge_measure, piece_id
    store = _objects()
    run = v or store.get(name)["tool"].get("active_run")
    if not run:
        return {"frame": frame, "pieces": []}
    rdir = store.dir(name) / "runs" / run
    ej, ep = rdir / "edge" / "edge.json", rdir / "edge" / f"e_{frame:04d}.npz"
    if not ej.exists() or not ep.exists():
        return {"frame": frame, "pieces": []}
    fix = set(json.loads(ej.read_text(encoding="utf-8")).get("fix", []))
    rj = json.loads((rdir / "run.json").read_text(encoding="utf-8"))
    segs = {d["seg_id"]: CropSegment.from_dict(d) for d in rj.get("segments_def", [])}
    seg_id, m = load_edge_measure(ep)
    sg = segs.get(seg_id)
    if sg is None:
        return {"frame": frame, "pieces": []}
    by: Dict[str, Dict[str, Any]] = {}
    for pt, pc in zip(m.points, m.pieces):
        pid = piece_id(pc)
        if pid not in fix or pc not in m.piece_median:
            continue
        med = m.piece_median[pc]
        e = by.setdefault(pid, {"id": pid, "median_px": round(med, 3), "kind": "halo" if med > 0 else "cut", "pts": []})
        e["pts"].append([round(sg.crop[0] + float(pt[0]), 1), round(sg.crop[1] + float(pt[1]), 1)])
    return {"frame": frame, "run": run, "pieces": list(by.values())}


def _export_context(store) -> List[Dict[str, Any]]:
    """Objects with a valid final result = the objects an export can write."""
    from engine.stages import blocked_for_export
    every = store.list()
    bad = set(blocked_for_export(store, [o["name"] for o in every], Path(STATE["work_dir"]), _mask_plate_denoise()))
    return [o for o in every if o["name"] not in bad]


def _object_alpha_full(name: str, frame: int, run: Optional[str], export: bool) -> Optional[np.ndarray]:
    """Full-frame alpha of the object's version in `frame`, assembled exactly like the export (crop segments pasted,
    overlaps crossfaded). `export=True`: the matte as `export_objects` writes it (whole, nothing subtracted;
    empty outside the object's life range) – for the active version only. None without a result."""
    from engine.export import FrameAlphas, run_alpha_loader
    store = _objects()
    obj = store.get(name)
    w, h = _plate_size()
    run = run or obj["tool"].get("active_run")
    if not run or not (store.dir(name) / "runs" / run / "run.json").exists():
        return None
    if export and run == obj["tool"].get("active_run"):
        ctx = [o for o in _export_context(store) if o["name"] == name]
        if ctx:
            return _export_quantize(FrameAlphas(Path(STATE["work_dir"]), ctx, w, h).frame(frame)[name])
    return _export_quantize(run_alpha_loader(store.dir(name), run, w, h)(frame))


def _export_quantize(a: np.ndarray) -> np.ndarray:
    """The preview shows what the export FILE holds: an EXR export stores half floats (half round trip here); a PNG
    export stores 8 bits (the 8-bit quantization of the preview / tile below is the same `* 255 + 0.5`)."""
    from engine.export import resolve_export_format
    fmt = resolve_export_format(_export_format_setting(), int(STATE["manifest"].get("bit_depth", 16)))
    return a.astype(np.float16).astype(np.float32) if fmt == "exr" else np.clip(a, 0, 1).astype(np.float32)


def _alpha_u8(a: np.ndarray) -> np.ndarray:
    """8-bit alpha exactly as `export_objects` writes PNG mattes (round half up)."""
    return (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)


@app.get("/api/object/{name}/frame/{frame}")
def object_frame(name: str, frame: int, view: str = "overlay", v: Optional[str] = None, export: int = 0, cand: int = 0,
                 v2: Optional[str] = None, src: str = "alpha"):
    """Proxy-size PNG of the object in a frame: view=core | alpha | overlay (contour on the plate proxy).
    view=alpha is the faithful preview (plan step 7): the version's alpha assembled like the export (INTER_AREA to the
    proxy); export=1 = the matte as exported when the object can be exported.
    Z9: view=flicker = the version's flicker map (runs/v###/flicker_map.png, INFERNO, QA bbox) as a BGRA PNG (alpha =
    brightness, so it overlays only where the edge flickers). Z10: view=cand&cand=i = mask of SAM 3.1 candidate i."""
    store = _objects()
    obj = store.get(name)
    w, h = _plate_size()
    s = _proxy_scale()
    pw, ph = max(1, round(w * s)), max(1, round(h * s))
    run = v or obj["tool"].get("active_run")
    alpha = None
    if view == "flicker":
        rd = store.dir(name) / "runs" / (run or "")
        fm = cv2.imread(str(rd / "flicker_map.png"), cv2.IMREAD_COLOR) if run else None
        if fm is None:
            raise HTTPException(status_code=404, detail="Brak mapy migotania – „Przelicz finalnie” (QA zapisuje runs/v###/flicker_map.png)")
        try:
            x0, y0, x1, y1 = json.loads((rd / "qa.json").read_text(encoding="utf-8")).get("bbox") or (0, 0, w, h)
        except (OSError, ValueError):
            x0, y0, x1, y1 = 0, 0, w, h
        full = np.zeros((h, w, 3), np.uint8)
        if fm.shape[:2] != (y1 - y0, x1 - x0):   # the map covers the QA bbox (+40 px); anything else -> fit it there
            fm = cv2.resize(fm, (max(1, x1 - x0), max(1, y1 - y0)), interpolation=cv2.INTER_LINEAR)
        full[y0:y1, x0:x1] = fm
        small = cv2.resize(full, (pw, ph), interpolation=cv2.INTER_AREA)
        bgra = cv2.cvtColor(small, cv2.COLOR_BGR2BGRA)
        bgra[..., 3] = small.max(axis=2)
        return _png_response(bgra)
    if view == "zone_core":
        # the core a group's stage-5 zone is built on (user report 2026-10-21: the browser band preview of a group went
        # round the hand inside the hair – it used the object's own core): the members' masks 1+2 joined with the seam,
        # the same core the zone preview and stages 3 / 4 use (pipeline.preview_core). Not a group -> the core.
        pipe = _pipeline()
        if pipe.group_members(name):
            try:
                m = pipe.preview_core(name, [frame])[frame].astype(np.uint8) * 255
            except FileNotFoundError:
                raise HTTPException(status_code=404, detail=f"Brak rdzenia grupy w klatce {frame}")
            if m.shape != (ph, pw):
                m = (cv2.resize(m, (pw, ph), interpolation=cv2.INTER_AREA) > 127).astype(np.uint8) * 255
            return _png_response(m)
        view = "core"
    if view == "cand":   # Z10: SAM3 candidate mask (stored at proxy size by /detect)
        m = cv2.imread(str(store.dir(name) / "candidates" / f"c_{int(cand):02d}.png"), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise HTTPException(status_code=404, detail="Brak kandydata – najpierw „Wykryj kandydatów”")
        if m.shape != (ph, pw):
            m = cv2.resize(m, (pw, ph), interpolation=cv2.INTER_LINEAR)
        return _png_response(m)
    if view == "alpha_diff":   # comparison of two versions (stage 4, 2026-10-15): |alpha(v) - alpha(v2)| as a mask
        if not v or not v2:
            raise HTTPException(status_code=400, detail="alpha_diff: podaj v i v2 (dwie wersje)")
        a, b = _object_alpha_full(name, frame, v, False), _object_alpha_full(name, frame, v2, False)
        if a is None or b is None:
            raise HTTPException(status_code=404, detail="Brak wyniku jednej z wersji w tej klatce")
        alpha = np.clip(np.abs(a - b) * 3.0, 0, 1).astype(np.float32)   # x3: small soft differences stay visible
    elif view in ("alpha", "overlay") and run:
        if v and view == "alpha":   # a chosen version outside its frames: 404, not an empty matte (bug 2026-10-17)
            from engine.workarea import fmt_intervals, run_coverage, run_frames
            rf = run_frames(store.dir(name), v)
            if rf is not None and frame not in set(rf):
                raise HTTPException(status_code=404, detail=f"Wersja {v} obejmuje {fmt_intervals(run_coverage(store.dir(name), v))} "
                                                            f"– klatka {frame} jest poza jej wynikiem")
        alpha = _object_alpha_full(name, frame, run, bool(export))
    if view == "preview":
        pp = store.dir(name) / "preview" / f"p_{frame:04d}.png"
        m = cv2.imread(str(pp), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise HTTPException(status_code=404, detail="Brak podglądu tej klatki")
        from engine.invert import to_object
        alpha = to_object(obj, m.astype(np.float32) / 255.0)
    if view in ("delta_add", "delta_remove", "zone_add", "zone_remove", "zone_alpha", "zone_trimap", "zone_raw", "zone_area"):
        # delta_*: region changed by the last local correction (stage 3 overlay); zone_*: what the previewed zone
        # adds / removes on the core (stage 4 "Podgląd (ta klatka)"); zone_alpha / zone_trimap: `matte` zone preview
        tag = {"delta_add": "da", "delta_remove": "dr", "zone_add": "za", "zone_remove": "zr", "zone_alpha": "zalpha",
               "zone_trimap": "ztrimap", "zone_raw": "zraw", "zone_area": "zarea"}[view]
        pp = store.dir(name) / "preview" / f"{tag}_{frame:04d}.png"
        m = cv2.imread(str(pp), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise HTTPException(status_code=404, detail="Brak korekty w tej klatce" if tag[0] == "d" else "Brak podglądu strefy w tej klatce")
        alpha = m.astype(np.float32) / 255.0
    if view == "zone_engines":   # engine weight map of the `matte` zone preview (RGB PNG, proxy size)
        pp = store.dir(name) / "preview" / f"zeng_{frame:04d}.png"
        m = cv2.imread(str(pp), cv2.IMREAD_COLOR)
        if m is None:
            raise HTTPException(status_code=404, detail="Brak podglądu strefy w tej klatce")
        ok, buf = cv2.imencode(".png", cv2.resize(m, (pw, ph), interpolation=cv2.INTER_AREA))
        from fastapi.responses import Response
        return Response(content=buf.tobytes(), media_type="image/png")
    if view == "chosen":   # the mask chosen for the object in the Objects palette („Do grupy z:” / its own mask, a group =
        # its composition) – the outline of the other objects and the Edge layer in the Select phase (UI v5, 2026-12-05)
        from engine import cleanup_masks
        from engine.export import run_alpha_loader
        r = cleanup_masks.resolve(store, obj)
        if not r.get("run"):
            raise HTTPException(status_code=404, detail=r.get("why") or "brak maski")
        try:
            alpha = run_alpha_loader(store.dir(name), r["run"], w, h)(frame)
        except (OSError, ValueError, KeyError) as e:
            raise HTTPException(status_code=404, detail=f"brak maski w klatce {frame}: {e}")
        if alpha is None:
            raise HTTPException(status_code=404, detail=f"brak maski w klatce {frame}")
    if view == "key":   # the key mask of this frame (points / candidate / brush) – stage 1 overlay
        m = cv2.imread(str(store.dir(name) / "keys" / f"k_{frame:04d}_mask.png"), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise HTTPException(status_code=404, detail="Brak klucza w tej klatce")
        from engine.invert import to_object
        alpha = to_object(obj, m.astype(np.float32) / 255.0)
    if alpha is None and obj.get("kind") == "group" and view in ("core", "core_fix", "overlay"):
        # a group entity has no core of its own: stages 1 + 2 = its composition (PLAN_GROUP_COMPOSE)
        from engine.groups import group_alpha_loader
        try:
            alpha = group_alpha_loader(store, name, w, h)(frame)
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e))
    if view == "core_fix" and alpha is None:   # stage 2: the mask 1+2 (core + brush corrections, „Zastosuj poprawki”)
        m = cv2.imread(str(store.dir(name) / "core_fix" / f"c_{frame:04d}.png"), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise HTTPException(status_code=404, detail="Brak rdzenia + poprawek w tej klatce – „▶▶ Zastosuj poprawki” (etap 2)")
        alpha = m.astype(np.float32) / 255.0
    if alpha is None:
        cp = store.dir(name) / "core" / f"c_{frame:04d}.png"
        m = cv2.imread(str(cp), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise HTTPException(status_code=404, detail="Brak wyniku dla tej klatki")
        alpha = m.astype(np.float32) / 255.0
    small = cv2.resize(alpha, (pw, ph), interpolation=cv2.INTER_AREA)
    if view in ("alpha", "chosen"):
        img = _alpha_u8(small)   # faithful preview: the export's 8-bit rounding (tests: hash of the preview = hash of the export)
    elif view in ("core", "core_fix", "alpha_diff", "preview", "key", "delta_add", "delta_remove", "zone_add", "zone_remove", "zone_alpha",
                  "zone_trimap", "zone_raw", "zone_area"):
        img = (np.clip(small, 0, 1) * 255).astype(np.uint8)
    else:
        base = (_load_proxy_display(frame) * 255).astype(np.uint8)
        cnts, _ = cv2.findContours((small > 0.5).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        img = base.copy()
        cv2.drawContours(img, cnts, -1, (80, 255, 80), 1)
    ok, buf = cv2.imencode(".png", img)
    from fastapi.responses import Response
    return Response(content=buf.tobytes(), media_type="image/png")


@app.get("/api/object/{name}/frame/{frame}/tile")
def object_frame_tile(name: str, frame: int, x: int, y: int, w: int, h: int, view: str = "alpha", v: Optional[str] = None,
                      export: int = 0):
    """Z8 / plan step 7: full-resolution crop [x, y, w, h] (plate px) of a mask of the object in `frame` as an 8-bit
    PNG: view=core (core/c_####.png) | key (keys/k_####_mask.png) | alpha (the version's alpha like the export;
    export=1 as exported) | zone_alpha (preview of the `matte` zone). Drawn by the UI instead of the proxy overlay
    when the plate tile is active, so strands are judged at plate resolution."""
    store = _objects()
    store.get(name)
    pw, ph = _plate_size()
    x, y, w, h = _tile_rect(x, y, w, h, pw, ph)
    d = store.dir(name)
    if view == "alpha":
        a = _object_alpha_full(name, frame, v, bool(export))
        if a is None:
            raise HTTPException(status_code=404, detail="Brak wyniku finalnego w tej klatce")
        return _png_response(_alpha_u8(a[y:y + h, x:x + w]))
    paths = {"core": d / "core" / f"c_{frame:04d}.png", "key": d / "keys" / f"k_{frame:04d}_mask.png",
             "zone_alpha": d / "preview" / f"zalpha_{frame:04d}.png", "core_fix": d / "core_fix" / f"c_{frame:04d}.png"}
    if view not in paths:
        raise HTTPException(status_code=400, detail="view: core | core_fix | key | alpha | zone_alpha")
    m = cv2.imread(str(paths[view]), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise HTTPException(status_code=404, detail={"core": "Brak rdzenia w tej klatce", "key": "Brak klucza w tej klatce",
                                                     "zone_alpha": "Brak podglądu strefy w tej klatce",
                                                     "core_fix": "Brak rdzenia + poprawek w tej klatce"}[view])
    if view == "key":
        from engine.invert import to_object
        m = to_object(store.get(name), m)
    if m.shape != (ph, pw):   # a mask in another resolution (never expected): bring it to plate px first
        m = cv2.resize(m, (pw, ph), interpolation=cv2.INTER_LINEAR)
    return _png_response(np.ascontiguousarray(m[y:y + h, x:x + w]))


class KeySaveRequest(BaseModel):
    source: str = "core"        # core | preview | empty – base mask before strokes
    strokes: List[Dict[str, Any]] = []
    polygons: List[Dict[str, Any]] = []
    positive: List[List[float]] = []
    negative: List[List[float]] = []


@app.post("/api/object/{name}/keys/{frame}")
@object_edit
def save_key(name: str, frame: int, req: KeySaveRequest):
    """User key (SPEC 7.1): base (current core / SAM 3.1 preview) +/- brush strokes and polygons -> hard mask."""
    from engine.invert import drawn_in_selection, to_object
    from engine.keys import KeyHistory, apply_strokes
    store = _objects()
    obj = store.get(name)
    req.strokes, req.polygons = drawn_in_selection(obj, req.strokes), drawn_in_selection(obj, req.polygons)
    w, h = _plate_size()
    base = np.zeros((h, w), bool)
    if req.source in ("core", "preview"):
        d = "core" if req.source == "core" else "preview"
        fn = f"c_{frame:04d}.png" if d == "core" else f"p_{frame:04d}.png"
        if d == "core" and frame in store.keys(name):   # the frame result is its key: corrections accumulate on it
            m = store.key_mask(name, frame).astype(np.uint8) * 255
        else:
            m = cv2.imread(str(store.dir(name) / d / fn), cv2.IMREAD_GRAYSCALE)
            if m is not None and d == "core":       # the core is the object, a key the selection
                m = to_object(obj, m)
        if m is None and frame in store.keys(name):
            m = store.key_mask(name, frame).astype(np.uint8) * 255
        if m is None:
            raise HTTPException(status_code=404, detail=f"Brak maski '{req.source}' w klatce {frame}")
        base = m > 127
    mask = apply_strokes(base, req.strokes, req.polygons)
    if not mask.any():
        raise HTTPException(status_code=400, detail="Pusta maska klucza")
    kind = "brush" if req.strokes else ("polygon" if req.polygons else ("points" if req.positive else "mask"))
    key = KeyHistory(store, name).save_key(frame, mask, author="user", kind=kind, positive=req.positive,
                                           negative=req.negative, strokes=req.strokes)
    store.update(name, tool={"final_valid": False, "stale_from": frame})
    return {"success": True, "key": key}


@app.delete("/api/object/{name}/keys/{frame}")
@object_edit
def delete_key(name: str, frame: int, confirm: bool = False):
    from engine.keys import KeyHistory
    store = _objects()
    keys = store.keys(name)
    if frame not in keys:
        raise HTTPException(status_code=404, detail="Brak klucza")
    if keys[frame].get("author") == "user" and not confirm:
        raise HTTPException(status_code=400, detail="Usunięcie klucza użytkownika wymaga potwierdzenia (confirm=true)")
    KeyHistory(store, name).delete_key(frame)
    store.update(name, tool={"final_valid": False, "stale_from": frame})
    return {"success": True}


@app.post("/api/object/{name}/keys/{frame}/strip_brush")
@object_edit
def strip_brush_key(name: str, frame: int):
    """„Wyczyść pędzel” of the SAM 3.1 stage (user request 2026-12-06): the frame's hand-drawn key strokes go, the SAM 3.1
    selection stays (engine/keys.KeyHistory.strip_brush); a key made only by the brush is removed. Ctrl+Z undoes it."""
    from engine.keys import KeyHistory
    store = _objects()
    r = KeyHistory(store, name).strip_brush(frame)
    if r["state"] in ("selection", "none"):
        store.update(name, tool={"final_valid": False, "stale_from": frame})
    return {"success": True, **r}


class CorrectRequest(BaseModel):
    mode: str                 # add (hole / missed part) | remove (leak)
    point: List[float]        # plate px


@app.post("/api/object/{name}/correct/{frame}")
@object_edit
@long_job("Korekta SAM 3.1: {name}", quiet=True)
def correct_frame(name: str, frame: int, req: CorrectRequest):
    """Stage 3 local correction (user request 2026-10-12): change ONLY the clicked hole / leak of the current frame
    mask (its key, else the SAM 3.1 core). SAM3_Detect from seed points of the current mask + the click; the connected
    region under the click is added / removed, every other pixel stays identical. Saved at once as a key
    `correction` (undo in history.json); the changed region -> preview/da_####.png | dr_####.png for the overlay."""
    from engine.invert import mode_in_selection, to_object
    from engine.keys import KeyHistory
    if req.mode not in ("add", "remove") or len(req.point) != 2:
        raise HTTPException(status_code=400, detail="mode: add | remove, point: [x, y]")
    store = _objects()
    w, h = _plate_size()
    x, y = float(req.point[0]), float(req.point[1])
    if not (0 <= x < w and 0 <= y < h):
        raise HTTPException(status_code=400, detail="Klik poza kadrem")
    keys = store.keys(name)
    if frame in keys:
        base = store.key_mask(name, frame) > 0.5
    else:
        m = cv2.imread(str(store.dir(name) / "core" / f"c_{frame:04d}.png"), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise HTTPException(status_code=400, detail="Brak rdzenia w tej klatce – najpierw „▶▶ Przelicz nieaktualne”")
        base = to_object(store.get(name), m > 127)
    if not base.any():
        raise HTTPException(status_code=400, detail="Maska tej klatki jest pusta – postaw punkty obiektu w etapie 1")
    mode = mode_in_selection(store.get(name), req.mode)     # ⊕ / ⊖ mean the shown mask, the key holds the selection
    new, comp, sec = _local_correction_step(name, frame, base, mode, x, y)
    r = {"seconds": sec}
    n = int(comp.sum())
    if n == 0:
        what = "nic nowego do dodania" if req.mode == "add" else "nic do usunięcia"
        return {"success": True, "frame": frame, "changed_px": 0, "seconds": r["seconds"],
                "detail": f"SAM 3.1: {what} przy tym punkcie – kliknij bliżej brzegu albo użyj pędzla "
                          f"({'G' if req.mode == 'add' else 'R'})"}
    old = keys.get(frame) or {}
    corr = list(old.get("corrections") or []) + [{"mode": mode, "point": [x, y], "px": n}]
    key = KeyHistory(store, name).save_key(frame, new, author="user", kind="correction", corrections=corr,
                                           positive=old.get("positive") or [], negative=old.get("negative") or [])
    pdir = store.dir(name) / "preview"
    pdir.mkdir(parents=True, exist_ok=True)
    add = comp if req.mode == "add" else np.zeros_like(comp)
    rem = comp if req.mode == "remove" else np.zeros_like(comp)
    cv2.imwrite(str(pdir / f"da_{frame:04d}.png"), add.astype(np.uint8) * 255)
    cv2.imwrite(str(pdir / f"dr_{frame:04d}.png"), rem.astype(np.uint8) * 255)
    from engine.correct_region import save_delta
    save_delta(store.dir(name), frame, comp)     # Z21: the region of every correction of this key (union)
    store.update(name, tool={"final_valid": False, "stale_from": frame})
    return {"success": True, "frame": frame, "changed_px": n, "mode": req.mode, "seconds": r["seconds"], "key": key}


@app.get("/api/object/{name}/keys")
def list_keys(name: str):
    return {"keys": [{"frame": f, "author": k.get("author"), "kind": k.get("kind"), "t": k.get("t"),
                      "positive": k.get("positive") or [], "negative": k.get("negative") or [],
                      "has_strokes": bool(k.get("strokes")), "prompt": k.get("prompt")}
                     for f, k in sorted(_objects().keys(name).items())]}


@app.post("/api/object/{name}/undo")
@object_edit
def undo_key(name: str):
    from engine.keys import KeyHistory
    r = KeyHistory(_objects(), name).undo()
    return {"success": r is not None, "result": r}


@app.post("/api/object/{name}/redo")
@object_edit
def redo_key(name: str):
    from engine.keys import KeyHistory
    r = KeyHistory(_objects(), name).redo()
    return {"success": r is not None, "result": r}


@app.post("/api/object/{name}/rerun_from/{frame}")
@long_job("Przelicz zmienione przedziały: {name}")
async def rerun_from(name: str, frame: int):
    """Incremental core (7.3): only intervals whose inputs changed are recomputed (cache hash), the rest is reused."""
    import time as _time
    t0 = _time.time()
    r = await run_object_core(name)
    r["seconds"] = round(_time.time() - t0, 2)
    r["from_frame"] = frame
    return r


class ZoneRequest(BaseModel):
    mode: str
    criterion: str
    frame: int
    polygon: List[List[float]] = []
    strokes: List[Dict[str, Any]] = []
    param: float = 0.15
    soft: bool = False
    softness: float = 0.05
    color_lab: Optional[List[float]] = None
    static: bool = False
    enabled: bool = True
    # criterion `matte` (docs/PLAN_HAIR_TOOL.md, zone@1.1)
    preset: str = "hair"
    matting: Optional[str] = None       # None = the preset's default (defaults.json localmatte.presets.<preset>.matting)
    prompt: str = ""
    prompt_history: List[str] = []
    bg_strokes: List[Dict[str, Any]] = []
    bg_static: bool = True
    keys: Dict[str, Dict[str, Any]] = {}
    holdout: bool = True
    distractors: List[Dict[str, Any]] = []
    engine_hints: Dict[str, float] = {}
    params: Dict[str, Any] = {}


def _missing_front_409(e) -> HTTPException:
    """MissingFront (plan section 6) -> 409 {"detail", "missing_front", "queue"} for the UI dialog / md.py code 2."""
    return HTTPException(status_code=409, detail={"detail": str(e), "missing_front": e.missing, "queue": e.queue})


def _write_matte_preview(d: Path, frame: int, core: np.ndarray, res) -> Dict[str, Any]:
    """Stage-4 overlays of a `matte` zone preview: za_/zr_ (added / removed vs the core, as for the other criteria) +
    zalpha_ (soft alpha), ztrimap_ (0 / 128 / 255), zeng_ (engine weights: chroma = blue, knn = red, other = green)."""
    pv = d / "preview"
    pv.mkdir(parents=True, exist_ok=True)
    a = res.alpha
    added = res.area & ~core & (a > 0.02)
    removed = np.zeros_like(core)
    cv2.imwrite(str(pv / f"za_{frame:04d}.png"), added.astype(np.uint8) * 255)
    cv2.imwrite(str(pv / f"zr_{frame:04d}.png"), removed.astype(np.uint8) * 255)
    cv2.imwrite(str(pv / f"zalpha_{frame:04d}.png"), (np.clip(a, 0, 1) * 255).astype(np.uint8))
    cv2.imwrite(str(pv / f"ztrimap_{frame:04d}.png"), res.trimap)
    eng = np.zeros(core.shape + (3,), np.uint8)
    colours = {"chroma": 0, "knn": 2, "clean": 1}
    for k, w in res.weights.items():
        ch = colours.get(k, 1)
        eng[..., ch] = np.maximum(eng[..., ch], (np.clip(w, 0, 1) * 255).astype(np.uint8))
    if not res.weights and res.engines:   # forced engine: the whole area in its colour
        k = next(iter(res.engines))
        eng[..., colours.get(k, 1)] = res.area.astype(np.uint8) * 255
    cv2.imwrite(str(pv / f"zeng_{frame:04d}.png"), eng)
    st = {k: v for k, v in res.stats.items() if k not in ("box",)}
    return {"added_px": int(added.sum()), "removed_px": 0, "soft_px": int((res.area & (a > 0.02) & (a < 0.98)).sum()),
            "stats": st, "flags": list(res.flags)}


def _zone_status(name: str, zones) -> Dict[str, Dict[str, Any]]:
    """Card state of every zone for the stage-4 panel (plan step 5): policzona (in the active version and the final
    result is valid) / do przeliczenia / liczona… (a job runs on the object) / wyłączona; keys, display name
    (prompt or id), stats of the zone in the active version (run.json -> zones)."""
    from engine.zones import zone_keys
    store = _objects()
    tool = store.get(name).get("tool", {})
    run = tool.get("active_run")
    run_zones: Dict[str, Any] = {}
    if run:
        try:
            run_zones = json.loads((store.dir(name) / "runs" / run / "run.json").read_text(encoding="utf-8")).get("zones") or {}
        except (OSError, ValueError):
            run_zones = {}
    job = JOBS.busy_object(name)
    out: Dict[str, Dict[str, Any]] = {}
    for z in zones:
        keys = sorted(zone_keys(z))
        if job:
            state = "liczona"
        elif not z.enabled:
            state = "wyłączona"
        elif tool.get("final_valid") and z.zone_id in run_zones:
            state = "policzona"
        else:
            state = "do przeliczenia"
        prompt = (z.prompt or "").strip()
        out[z.zone_id] = {"state": state, "n_keys": len(keys), "keys": keys, "name": prompt[:40] if prompt else z.zone_id,
                          "run": run if z.zone_id in run_zones else None, "run_stats": run_zones.get(z.zone_id)}
    return out


@app.get("/api/object/{name}/zones")
def list_zones(name: str):
    from engine.zones import load_zones
    zones = load_zones(_objects().dir(name))
    return {"zones": [_zone_dict(name, z) for z in zones], "status": _zone_status(name, zones)}


def _zone_dict(name: str, z) -> Dict[str, Any]:
    """A zone for the UI: a whole-outline zone on the shared object band (2026-10-22) shows that band in its params
    (`band_mode` = shared | own) – zones.js draws / counts / undoes its points as before."""
    from engine.objband import mode, zone_params
    d = z.to_dict()
    store = _objects()
    obj = store.get(name)
    d["band_mode"] = mode(obj, f"zone:{z.zone_id}")
    if d["band_mode"] == "shared":
        d["params"] = zone_params(d, obj, obj)
    return d


@app.get("/api/zones/preset_defaults/{preset}")
def zone_preset_defaults(preset: str):
    """Default engine and params of a zone preset (defaults.json) – the zone card's "↺ z presetu"."""
    from engine.localmatte import PRESETS, preset_defaults
    if preset not in PRESETS:
        raise HTTPException(status_code=404, detail=f"Preset: {'|'.join(PRESETS)}")
    matting, params = preset_defaults(preset)
    return {"preset": preset, "matting": matting, "params": params}


class ZoneInterpretRequest(BaseModel):
    prompt: str = ""
    frame: Optional[int] = None       # with a frame: Hough "-" strokes in the background of the zone / core
    zone_id: Optional[str] = None     # region = this zone's key / propagated drawing in `frame` (else the core bbox + 60 px)


@app.post("/api/object/{name}/zones/interpret")
def zone_interpret(name: str, req: ZoneInterpretRequest):
    """Plan step 9: what the zone description means without a VLM – preset, SAM 3.1 phrase (`fg_en`), distractors,
    routing multipliers, warnings; with `frame`: proposed "-" strokes along straight lines in the background (Hough),
    to confirm in the UI (nothing is written here)."""
    from engine.localmatte_prompt import detect_bg_lines, interpret_prompt
    from engine.zones import key_zone, zone_keys, zone_mask_at
    store = _objects()
    store.get(name)
    plan = interpret_prompt(req.prompt)
    out: Dict[str, Any] = {"success": True, "plan": plan.to_dict(), "bg_strokes": []}
    if req.frame is None:
        return out
    d = store.dir(name)
    core = cv2.imread(str(d / "core" / f"c_{req.frame:04d}.png"), cv2.IMREAD_GRAYSCALE)
    if core is None:
        raise HTTPException(status_code=404, detail=f"Brak rdzenia w klatce {req.frame} – „▶▶ Przelicz nieaktualne” (etap 1 / 2)")
    cb = core > 127
    region = None
    if req.zone_id:
        z = _load_zone_or_404(name, req.zone_id)
        kz = key_zone(z, req.frame) if req.frame in zone_keys(z) else z
        region = zone_mask_at(kz, cb.shape)
    if region is None or not region.any():
        ys, xs = np.where(cb)
        region = np.zeros_like(cb)
        if len(xs):
            region[max(0, ys.min() - 60):ys.max() + 61, max(0, xs.min() - 60):xs.max() + 61] = True
    img = _pipeline().loader.frame(req.frame)
    out["bg_strokes"] = detect_bg_lines(img, region, cb) if (plan.bg_line or not req.prompt.strip()) else []
    out["frame"] = int(req.frame)
    return out


class ZoneProposeRequest(BaseModel):
    frame: int
    prompt: Optional[str] = None      # zone description; None = the object's detect prompt
    min_area: int = 400


@app.post("/api/object/{name}/zones/propose")
@long_job("Zaproponuj strefę: {name}", quiet=True)
def zone_propose(name: str, req: ZoneProposeRequest):
    """Plan step 9 „Zaproponuj strefę”: SAM3_Detect with the prompt's subject on the crop around the core, minus the
    core, plus soft edge pixels outside the core -> zone proposals (polygons in plate px) to accept in the UI (each
    accepted one = `POST /zones/new` with that polygon). Read-only."""
    from engine.crop import choose_instance
    from engine.localmatte_prompt import interpret_prompt, propose_zones, soft_edge_candidates
    store = _objects()
    obj = store.get(name)
    d = store.dir(name)
    core = cv2.imread(str(d / "core" / f"c_{req.frame:04d}.png"), cv2.IMREAD_GRAYSCALE)
    if core is None:
        raise HTTPException(status_code=404, detail=f"Brak rdzenia w klatce {req.frame} – „▶▶ Przelicz nieaktualne” (etap 1 / 2)")
    cb = core > 127
    plan = interpret_prompt(req.prompt or "")
    fg = plan.fg_en or (obj.get("detect", {}).get("prompts") or [None])[0] or None
    img = _pipeline().loader.frame(req.frame)
    h, w = cb.shape
    ys, xs = np.where(cb)
    sam_mask = None
    sam_error = None
    if len(xs):
        mx, my = max(64, int((xs.max() - xs.min()) * 0.3)), max(64, int((ys.max() - ys.min()) * 0.3))
        x0, x1 = max(0, int(xs.min()) - mx), min(w, int(xs.max()) + 1 + mx)
        y0, y1 = max(0, int(ys.min()) - my), min(h, int(ys.max()) + 1 + my)
        crop = np.clip(img[y0:y1, x0:x1], 0, 1).astype(np.float32)
        sc = min(1.0, 1008.0 / max(crop.shape[0], crop.shape[1]))
        small = cv2.resize(crop, (max(1, round(crop.shape[1] * sc)), max(1, round(crop.shape[0] * sc))), interpolation=cv2.INTER_AREA) if sc < 1.0 else crop
        try:
            cands = choose_instance(_sam3_runner(), small, prompt=fg)
        except RuntimeError as e:
            cands, sam_error = [], str(e)
        core_small = cv2.resize(cb[y0:y1, x0:x1].astype(np.uint8), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        keep = [m for m in cands if ((m > 0.5) & core_small).sum() > 0.2 * max(1, core_small.sum())]   # the object, not another one
        if keep:
            u = np.max(np.stack([m for m in keep]), axis=0)
            sam_mask = np.zeros((h, w), np.float32)
            sam_mask[y0:y1, x0:x1] = cv2.resize(u.astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    soft = soft_edge_candidates(img, cb)
    props = propose_zones(cb, sam_mask, soft, min_area=int(req.min_area))
    return {"success": True, "frame": int(req.frame), "fg": fg, "preset": plan.preset or "hair", "plan": plan.to_dict(),
            "sam3": sam_mask is not None, "sam3_error": sam_error, "proposals": props}


@app.post("/api/object/{name}/zones/{zone_id}")
@object_edit
def save_zone_ep(name: str, zone_id: str, req: ZoneRequest, preview_frame: Optional[int] = None):
    """Create (zone_id='new') or update a zone (SPEC 7.7). `?preview_frame=` -> live preview of that frame (< 1 s):
    what the zone adds / removes on the current core."""
    from engine.zones import CRITERIA, Zone, apply_zones, next_zone_id, save_zone
    if req.mode not in ("add", "remove") or req.criterion not in CRITERIA:
        raise HTTPException(status_code=400, detail="tryb add|remove, kryterium dark|bright|color|all|matte")
    fields = req.model_dump()
    if req.criterion == "matte":
        from engine.localmatte import ENGINES, PRESETS, preset_defaults
        if req.mode != "add":
            raise HTTPException(status_code=400, detail="Strefa „matte”: tryb Usuń jeszcze nieobsługiwany (kreski „−” wymuszają tło)")
        if req.preset not in PRESETS:
            raise HTTPException(status_code=400, detail=f"Strefa „matte”: preset {'|'.join(PRESETS)}")
        # step 9: the description names the kind of detail -> preset, unless one was chosen explicitly (request keeps `hair`)
        plan = None
        if req.prompt.strip():
            from engine.localmatte_prompt import interpret_prompt
            plan = interpret_prompt(req.prompt)
            if plan.preset and req.preset == "hair" and plan.preset != fields["preset"]:
                fields["preset"] = plan.preset
        # engine / params omitted -> the preset's defaults (hair: vitmatte + flow_mean r5 x2, black 0.1, white 0.9); explicit values win
        def_matting, def_params = preset_defaults(fields["preset"])
        if fields.get("matting") is None:
            fields["matting"] = def_matting
            fields["params"] = {**def_params, **(fields.get("params") or {})}
        if fields["matting"] not in ENGINES:
            raise HTTPException(status_code=400, detail=f"Strefa „matte”: silnik {'|'.join(ENGINES)}, preset {'|'.join(PRESETS)}")
        model = _edge_engine_default_model(name)
        if model and fields["matting"] == "matanyone":
            fields["matting"] = "vitmatte"     # BiRefNet stage: MatAnyone2 is not offered (non-commercial)
        if fields["matting"] == "vitmatte" and model and "vitmatte_model" not in (fields.get("params") or {}):
            # a new zone takes the stage 5 engine of the object (BiRefNet -> its default model; ViTMatte = no key, as before)
            fields["params"] = {**(fields.get("params") or {}), "vitmatte_model": model}
        outline = str((fields.get("params") or {}).get("region", "draw")) == "outline"
        if len(req.polygon) < 3 and not req.strokes and not outline:   # outline mode: the drawing is an optional exclusion
            raise HTTPException(status_code=400, detail="Strefa „matte”: narysuj obszar (wielokąt albo pędzel +)")
    if fields.get("matting") is None:
        fields["matting"] = "matanyone"
    store = _objects()
    d = store.dir(name)
    zid = next_zone_id(d) if zone_id == "new" else zone_id
    if req.criterion == "matte":
        # one whole-outline zone per object (user decision 2026-10-25): every matte zone rides the shared object band and
        # a later one overwrites the earlier inside it – extra zones only cost time; existing ones stay as they are
        from engine.zones import load_zones
        have = [x.zone_id for x in load_zones(d) if x.criterion == "matte"]
        if have and zid not in have:
            raise HTTPException(status_code=409, detail=f"Obiekt {name} ma już strefę ViTMatte ({', '.join(have)}) – jedna strefa "
                                                        "„cały obrys” na obiekt; zmieniaj ustawienia istniejącej")
    z = Zone(zid, **fields)       # station: engine / params resolved from the (prompt-derived) preset above (hair = vitmatte + flow r3 x2)
    if req.criterion != "matte":
        plan = None
    if z.criterion == "color" and not z.color_lab:
        # Z24 bug: the UI did not send color_lab -> the key compared to the default grey [50, 0, 0]. Without a pipette
        # pick, the colour = median inside the drawn area at the zone's frame
        from engine.pipeline import PlateCropLoader
        from engine.zones import zone_median_lab
        try:
            z.color_lab = zone_median_lab(z, PlateCropLoader(STATE["manifest"]["plates"]["beauty"], _beauty_display()).frame(z.frame))
        except (FileNotFoundError, KeyError):
            z.color_lab = None
        if not z.color_lab:
            raise HTTPException(status_code=400, detail="Kryterium „kolor”: wybierz kolor pipetą albo narysuj obszar strefy")
    if z.criterion == "matte" and z.holdout:
        from engine.zones import MissingFront
        try:   # the objects in front must have masks (plan section 6) – checked at save time, not silently later
            _pipeline().front_holdout(name, [preview_frame] if preview_frame is not None else _shot_frames())
        except MissingFront as e:
            raise _missing_front_409(e)
    save_zone(d, z)
    if z.criterion == "matte" and str((z.params or {}).get("region", "draw")) == "outline":
        # a whole-outline zone (2026-10-24): band sliders given with the zone go through the one save path
        # (engine/objband.save_sliders – the shared object band; the zone file keeps none of its own while shared)
        from engine.objband import ZONE_SLIDER_KEYS, save_sliders
        if save_sliders(store, name, f"zone:{zid}", z.params, zone=z) == "shared":
            z.params = {k: v for k, v in (z.params or {}).items() if k not in ZONE_SLIDER_KEYS}
            save_zone(d, z)
            z = _load_zone_or_404(name, zid)   # the effective params (the shared band) for the answer / the preview
    store.update(name, tool={"final_valid": False})
    out: Dict[str, Any] = {"success": True, "zone": _zone_dict(name, z), **({"plan": plan.to_dict()} if plan else {})}
    if preview_frame is not None and z.criterion == "matte":
        pv = _matte_preview(name, d, z, preview_frame)
        if pv is not None:
            out["preview"] = pv
        return out
    if preview_frame is not None:
        cp = d / "core" / f"c_{preview_frame:04d}.png"
        core = cv2.imread(str(cp), cv2.IMREAD_GRAYSCALE)
        if core is not None:
            from engine.pipeline import PlateCropLoader
            loader = PlateCropLoader(STATE["manifest"]["plates"]["beauty"], _beauty_display())
            c = {preview_frame: core > 127}
            r = apply_zones([preview_frame], c, loader.frame, [z],
                            {zid: {preview_frame: np.eye(2, 3, dtype=np.float32)}})
            new = r.core[preview_frame]
            pv = d / "preview" / f"zone_{preview_frame:04d}.png"
            pv.parent.mkdir(parents=True, exist_ok=True)
            vis = np.zeros(new.shape + (3,), np.uint8)
            vis[new & c[preview_frame]] = (255, 255, 255)
            vis[new & ~c[preview_frame]] = (0, 255, 0)      # added
            vis[~new & c[preview_frame]] = (0, 0, 255)      # removed (red)
            cv2.imwrite(str(pv), vis)
            # stage-4 viewer overlay (view=zone_add / zone_remove): the preview used to exist only as pixel counts
            cv2.imwrite(str(d / "preview" / f"za_{preview_frame:04d}.png"), (new & ~c[preview_frame]).astype(np.uint8) * 255)
            cv2.imwrite(str(d / "preview" / f"zr_{preview_frame:04d}.png"), (~new & c[preview_frame]).astype(np.uint8) * 255)
            out["preview"] = {"path": str(pv), "added_px": int((new & ~c[preview_frame]).sum()),
                              "removed_px": int((~new & c[preview_frame]).sum())}
    return out


def _matte_preview(name: str, d: Path, z, frame: int) -> Optional[Dict[str, Any]]:
    """Preview of a `matte` zone in `frame` (< 2 s, crop of the zone): the region is the zone's KEY at that frame when
    one exists (plan step 5: painting = key, the preview follows the key), else the base drawing; `matanyone` shows its
    key hint (clean / chroma) with a `note`. None when the frame has no core yet. Overlays -> frame?view=zone_*."""
    from engine.localmatte import local_matte
    from engine.zones import key_zone, zone_bg_mask_at, zone_hints, zone_keys, zone_mask_at
    pipe = _pipeline()
    if pipe.group_members(name):   # a group entity: the zone works on its composition (members + seam), as its stages
        try:
            cb = pipe.preview_core(name, [frame])[frame]
        except FileNotFoundError:
            return None
    else:
        core = cv2.imread(str(d / "core" / f"c_{frame:04d}.png"), cv2.IMREAD_GRAYSCALE)
        if core is None:
            return None
        cb = (core > 127)
    hold_fn, used = pipe.front_holdout(name, [frame], need=z.holdout)
    is_key = frame in zone_keys(z)
    kz = key_zone(z, frame) if is_key else z
    region = zone_mask_at(kz, cb.shape)
    from engine.zones import region_mode
    try:
        outline = region_mode(z) == "outline"
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    from engine.zones import track_mode
    local = track_mode(z) == "local"
    if outline or (local and not is_key):
        # outline mode / local tracking without a key here (2026-10-15): the region the shot gets – propagated from the
        # keys (CoTracker, cached), minus the excluded objects and the parts of this object
        # the frames of the active version (as the dashed band, GET .../region): the cores exist only in the object's
        # life range – the whole shot asked for F1 and failed with 409 (user report 2026-10-16, CLIP2_A F44–70)
        frames = [x for x in _active_run_frames(name) if (d / "core" / f"c_{x:04d}.png").exists()] or [frame]
        try:
            # the band of this frame on the mask 1+2 the stages compute on, as the dashed band (2026-10-24)
            regs, _, _ = pipe.zone_regions(name, z, frames, pipe.preview_core(name, frames), only=[frame],
                                           band_core=pipe.preview_core(name, [frame]) if len(frames) > 1 else None)
        except (ValueError, FileNotFoundError) as e:
            raise HTTPException(status_code=409, detail=str(e))
        region = regs.get(frame, np.zeros_like(cb))
    try:
        fg_fn, _ = pipe.zone_fg(name, z, [frame])
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
    fgm = None
    if fg_fn is not None:     # parts of this object (one matte with it): out of the region, sure foreground of the trimap
        fgm = fg_fn(frame)
        region = region & ~fgm
        cb = cb | fgm
    clean_fn, clean_src = pipe.clean_source()
    if z.matting == "clean" and clean_fn is None:
        raise HTTPException(status_code=409, detail={"detail": "Silnik „clean” wymaga clean plate'u – „Policz z ujęcia (auto)” "
                                                     "(POST /api/project/cleanplate_auto) albo wczytaj clean plate w etapie 0",
                                                     "cleanplate": "brak"})
    cp = clean_fn(frame) if clean_fn else None
    try:
        pic = pipe.picture(name, "edge")      # beauty or backlit („Krawędź z”)
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
    eng = z.matting
    note = None
    if eng == "matanyone":   # the sequence engine runs at "Przelicz finalnie" / "Zastosuj"; the preview shows its key hint
        eng = "clean" if cp else "chroma"
        note = "podgląd = podpowiedź klucza (clean / chroma); MatAnyone2 na kadrze strefy liczy się przy „Przelicz finalnie” / „Zastosuj”"
    if eng == "vitmatte":    # per-frame engine on the zone crop: the preview IS the engine (one frame, no cache; station 2026-10-13)
        from engine.localmatte import LocalMatteResult
        from engine.zones import band_is_unknown, edge_model_px, edge_model_runner, vitmatte_tile_px, vitmatte_zone, zone_force_core
        hold_m = hold_fn(frame) if z.holdout else None
        # forced to 1 = as the full run (engine/zones.py zone_force_core): the core outside the band for a whole-outline
        # zone (2026-10-25), else the core eroded by the inset – without force_core ViTMatte pasted 1 into the WHOLE
        # core, the hard SAM3 edge in the raw preview alpha (user report 2026-10-17)
        fpx = int((kz.params or {}).get("force_core_erode_px", 0) or 0)
        band_unk = band_is_unknown(kz)
        force_pv = zone_force_core(kz, cb, region, fpx)
        bgm = zone_bg_mask_at(kz, cb.shape)
        pipe.release_comfy_gpu("podgląd ViTMatte")      # Comfy's models off the GPU first (idle queue only)
        al, tris, st = vitmatte_zone(kz, [frame], {frame: cb}, {frame: region}, pic.frame,
                                     edge_model_runner((kz.params or {}).get("vitmatte_model")),
                                     holdout=(lambda f: hold_m), bg=(lambda f: bgm),
                                     fg_erode_px=int((kz.params or {}).get("fg_erode_px", 2)),
                                     model_px=edge_model_px(kz.params),
                                     unknown_value=float((kz.params or {}).get("unknown_value", 0.5)),
                                     tile_px=vitmatte_tile_px(kz.params),
                                     fg_sure={frame: fgm} if fg_fn is not None else None,
                                     force_core={frame: force_pv} if (fpx > 0 or band_unk) else None,
                                     band_unknown=band_unk)
        a = al.get(frame, np.zeros(cb.shape, np.float32))
        res = LocalMatteResult(alpha=a, area=region, trimap=tris.get(frame, np.zeros(cb.shape, np.uint8)),
                               box=tuple(st.get("bbox", (0, 0, 0, 0))), scale=float(st.get("scale", 1.0)),
                               engines={"vitmatte": a}, stats={**st, "seconds": st.get("seconds", 0.0)})
        note = "podgląd = ViTMatte na kadrze strefy (bez wygładzenia czasowego; params.temporal działa przy liczeniu)"
    else:
        res = local_matte(pic.frame(frame), cb, region, bg_mask=zone_bg_mask_at(kz, cb.shape),
                          holdout=hold_fn(frame) if z.holdout else None, engine=eng, preset=z.preset,
                          params=z.params or None, hints=zone_hints(kz),
                          clean=cp[0] if cp else None, clean_conf=cp[1] if cp else None)
    from engine.zones import finish_zone_alpha
    # live finish sliders in the UI (2026-10-16): the alpha BEFORE the finish + the area it acts on (0 = outside,
    # 128 = region, 255 = region ∩ core – forced to 1), so black / white / blur recompute in the browser without the model
    pvd = d / "preview"; pvd.mkdir(parents=True, exist_ok=True)
    # the core interior outside the zone area is 1 in the preview images: the raw zone alpha is 0 there, and the proxy
    # downscale mixed that 0 into the inner border of the area – a dotted light line in the cut-out (user report
    # 2026-10-17); the full run lays the zone over the base (1 there) and never had it
    inner = cb.astype(bool) & ~region.astype(bool)
    raw_pv = np.clip(res.alpha, 0, 1).astype(np.float32)
    raw_pv[inner] = 1.0
    cv2.imwrite(str(pvd / f"zraw_{frame:04d}.png"), (raw_pv * 255).astype(np.uint8))
    # forced to 1 = the core eroded by the inset (force_core_erode_px), exactly as the full run (engine/zones.py
    # vitmatte_zone) – the preview forced the WHOLE core, so the inset rim ViTMatte computed was thrown away and the hard
    # SAM3 core edge showed as a pixel staircase (user report 2026-10-17); the result itself was right
    force = force_pv if eng == "vitmatte" else cb.astype(bool)
    area = region.astype(np.uint8) * 128
    area[region.astype(bool) & force] = 255
    cv2.imwrite(str(pvd / f"zarea_{frame:04d}.png"), area)
    res.alpha = finish_zone_alpha(res.alpha, region, force, kz.params or {})   # black / white / blur sliders, live on the key frame
    res.alpha = res.alpha.astype(np.float32).copy()
    res.alpha[inner] = 1.0
    return {**_write_matte_preview(d, frame, cb, res), "holdout_objects": used, "cleanplate": clean_src,
            "is_key": is_key, "frame": int(frame), "engine_used": eng, **({"note": note} if note else {})}


class ZoneKeyRequest(BaseModel):
    polygon: List[List[float]] = []
    strokes: List[Dict[str, Any]] = []
    bg_strokes: List[Dict[str, Any]] = []
    prompt: Optional[str] = None     # iteration note of the correction loop (plan step 7); None = keep, "" = clear


def _load_zone_or_404(name: str, zone_id: str):
    from engine.zones import load_zones
    z = next((x for x in load_zones(_objects().dir(name)) if x.zone_id == zone_id), None)
    if z is None:
        raise HTTPException(status_code=404, detail="Brak strefy")
    return z


class ZonePatchRequest(BaseModel):
    """Partial update of a zone from the panel card (plan step 5); absent fields stay as they are."""
    enabled: Optional[bool] = None
    prompt: Optional[str] = None
    preset: Optional[str] = None
    matting: Optional[str] = None
    holdout: Optional[bool] = None
    bg_static: Optional[bool] = None
    static: Optional[bool] = None
    params: Optional[Dict[str, Any]] = None
    engine_hints: Optional[Dict[str, float]] = None


@app.patch("/api/object/{name}/zones/{zone_id}")
@object_edit
def patch_zone(name: str, zone_id: str, req: ZonePatchRequest):
    """Zone card (plan step 5): enable / disable, description (prompt; the previous one goes to prompt_history), preset,
    engine, holdout ("Licz mimo to bez holdoutu"). Any change invalidates the final result (new version on recompute)."""
    from engine.localmatte import ENGINES, PRESETS
    from engine.zones import save_zone
    z = _load_zone_or_404(name, zone_id)
    changes = {k: v for k, v in req.model_dump().items() if v is not None}
    if not changes:
        raise HTTPException(status_code=400, detail="Nic do zmiany")
    from engine.objband import KEYS, ZONE_SLIDER_KEYS, mode, save_sliders
    if "params" in changes and mode(_objects().get(name), f"zone:{zone_id}") == "shared":
        # the card sends the params as shown (with the shared object band): the band is never written through a zone
        # (a stale copy would overwrite another stage's edit) – its edits / Ctrl+Z go to /band
        changes["params"] = {k: v for k, v in changes["params"].items() if k not in KEYS and k != "whole_core"}
        # the band sliders of a shared zone go through the one save path (engine/objband.save_sliders; only the ones
        # that changed – the inset = fg / force erode); the zone file keeps no slider of its own while shared
        pz, old = changes["params"], (z.params or {})
        sl = {k: pz.get(k) for k in ZONE_SLIDER_KEYS if pz.get(k) != old.get(k)}
        if "fg_erode_px" not in sl and "force_core_erode_px" in sl:
            sl["fg_erode_px"] = sl["force_core_erode_px"]
        if save_sliders(_objects(), name, f"zone:{zone_id}", sl, zone=z) == "shared":
            for k in ZONE_SLIDER_KEYS:
                changes["params"].pop(k, None)
    if "matting" in changes and changes["matting"] not in ENGINES:
        raise HTTPException(status_code=400, detail=f"Silnik: {'|'.join(ENGINES)}")
    if "preset" in changes and changes["preset"] not in PRESETS:
        raise HTTPException(status_code=400, detail=f"Preset: {'|'.join(PRESETS)}")
    plan = None
    if "prompt" in changes:
        changes["prompt"] = changes["prompt"].strip()
        if z.prompt and changes["prompt"] != z.prompt:
            z.prompt_history = list(z.prompt_history or []) + [z.prompt]
        from engine.localmatte_prompt import interpret_prompt
        plan = interpret_prompt(changes["prompt"])
        if plan.preset and "preset" not in changes and plan.preset != z.preset and z.criterion == "matte":
            changes["preset"] = plan.preset     # step 9: the description names the kind of detail
    if changes.get("matting") in ("matanyone", "vitmatte") and z.criterion == "matte":
        model = _edge_engine_default_model(name)       # BiRefNet stage (user decision 2026-10-21)
        if model and changes["matting"] == "matanyone":
            raise HTTPException(status_code=409, detail="Silnik etapu to BiRefNet – MatAnyone2 (niekomercyjny) niedostępny w strefie; "
                                                        "zmień silnik etapu strzałką ▾ przy etapie")
        from engine.birefnet import MODELS as BIREFNET
        if model and str((z.params or {}).get("vitmatte_model") or "") not in BIREFNET:
            z.params = {**(z.params or {}), "vitmatte_model": model}
    if "params" in changes and (z.params or {}).get("band_points") and "band_ref_out" not in changes["params"]:
        # band points set before the slider reference existed (2026-10-21): the sliders as they were = scale 1, so this
        # change already sizes the band the points shape
        from engine.zones import band_refs
        changes["params"] = {**changes["params"], **{k: (z.params or {}).get(k, v) for k, v in band_refs(z.params).items()}}
    for k, v in changes.items():
        setattr(z, k, v)
    d = _objects().dir(name)
    save_zone(d, z)
    _objects().update(name, tool={"final_valid": False})
    return {"success": True, "zone": _zone_dict(name, z), "changed": sorted(changes), "status": _zone_status(name, [z])[zone_id],
            **({"plan": plan.to_dict()} if plan else {})}


@app.post("/api/object/{name}/zones/{zone_id}/preview/{frame}")
def zone_preview_ep(name: str, zone_id: str, frame: int):
    """Automatic preview of the panel (plan step 5, debounce in the UI): the `matte` zone as saved, in `frame`
    (its key there when one exists) – nothing is written to the zone. 404 without a core in that frame."""
    from engine.gpu_manager import GPU
    from engine.zones import MissingFront
    z = _load_zone_or_404(name, zone_id)
    if z.criterion != "matte":
        raise HTTPException(status_code=400, detail="Podgląd automatyczny tylko dla strefy „matte” (inne: „Podgląd (ta klatka)”)")
    try:   # not a job (it never blocks the app): its GPU wait shows on the bar as the work's own label
        with GPU.work(f"Podgląd strefy {zone_id}, klatka {frame}"):
            pv = _matte_preview(name, _objects().dir(name), z, frame)
    except MissingFront as e:
        raise _missing_front_409(e)
    if pv is None:
        raise HTTPException(status_code=404, detail=f"Brak rdzenia w klatce {frame} – „▶▶ Przelicz nieaktualne” (etap 1 / 2)")
    return {"success": True, "zone_id": zone_id, "preview": pv}


@app.put("/api/object/{name}/zones/{zone_id}/keys/{frame}")
@object_edit
def put_zone_key(name: str, zone_id: str, frame: int, req: ZoneKeyRequest):
    """Zone key (plan step 4): the drawing of the zone in `frame` (polygon / '+' strokes / '-' strokes). Painting in a
    frame without a key creates one; the base key (zone.frame) is updated when frame == zone.frame."""
    from engine.zones import save_zone, set_zone_key, zone_key_prompt, zone_keys
    from engine.stages import zone_kind
    z = _load_zone_or_404(name, zone_id)
    brush = zone_kind(z) == "brush"     # stage 2 correction: an empty key = the correction ends here (fades to it)
    if z.criterion != "matte" and not brush:
        raise HTTPException(status_code=400, detail="Klucze strefy dotyczą stref „matte” i poprawek pędzlem („Poprawki rdzenia”)")
    outline = str((z.params or {}).get("region", "draw")) == "outline"   # drawing = optional exclusion
    if len(req.polygon) < 3 and not req.strokes and not outline and not brush:
        raise HTTPException(status_code=400, detail="Klucz strefy: narysuj obszar (wielokąt albo pędzel +)")
    set_zone_key(z, frame, req.polygon, req.strokes, req.bg_strokes, req.prompt)
    proj = STATE.get("shot_project")
    from datetime import datetime
    from engine import held
    if brush and proj is not None and len(held.pictures(proj.data, STATE["manifest"]).frames_with(frame)) > 1:
        # held frames: of two drawings in one group the newest counts (ObjectPipeline.apply_zones)
        drawn = dict((z.params or {}).get("drawn") or {})
        z.params = {**(z.params or {}), "drawn": {**drawn, str(int(frame)): datetime.now().isoformat(timespec="milliseconds")}}
    save_zone(_objects().dir(name), z)
    _objects().update(name, tool={"final_valid": False})
    return {"success": True, "zone": _zone_dict(name, z), "keys": list(zone_keys(z)),
            "key": {**zone_keys(z)[int(frame)], "prompt": zone_key_prompt(z, int(frame))}}


@app.delete("/api/object/{name}/zones/{zone_id}/keys/{frame}")
@object_edit
def delete_zone_key(name: str, zone_id: str, frame: int):
    from engine.zones import delete_zone_key, save_zone, zone_keys
    z = _load_zone_or_404(name, zone_id)
    try:
        delete_zone_key(z, frame)
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
    save_zone(_objects().dir(name), z)
    _objects().update(name, tool={"final_valid": False})
    return {"success": True, "zone": _zone_dict(name, z), "keys": list(zone_keys(z))}


@app.get("/api/object/{name}/zones/{zone_id}/keys")
def get_zone_keys(name: str, zone_id: str):
    from engine.zones import zone_key_prompt, zone_keys
    z = _load_zone_or_404(name, zone_id)
    return {"zone_id": zone_id, "base": int(z.frame), "prompt": z.prompt, "prompt_history": list(z.prompt_history or []),
            "keys": {str(k): {"polygon_pts": len(v["polygon"]), "strokes": len(v["strokes"]), "bg_strokes": len(v["bg_strokes"]),
                              "prompt": zone_key_prompt(z, k)} for k, v in zone_keys(z).items()}}


@app.get("/api/object/{name}/zones/{zone_id}/region/{frame}")
@long_job("Obszar strefy {zone_id} w klatce {frame}", quiet=True)
def get_zone_region(name: str, zone_id: str, frame: int):
    """The propagated region of the zone in `frame` (contours in plate px, bbox) – the starting point of a correction.
    The propagation transforms are cached (zones_cache/<zone>/transforms_*.npz); the first call tracks (CoTracker3)."""
    _load_zone_or_404(name, zone_id)
    outside = _band_outside(name, frame)
    if outside:   # not an error (user report 2026-11-06: an error window + 20 retries at F140 of a F1–60 core)
        return {"frame": frame, "contours": [], "outside": outside}
    try:
        # only frames with a core on disk (the work range): an object without an active version gave the whole shot and
        # the tracking stopped at the first frame past the range („brak rdzenia klatki 51”, user report 2026-10-30)
        from engine.zones import zone_keys
        pipe, frames = _pipeline(), _band_frames(name, frame)      # held frames: the area of the picture, as apply_zones
        src = pipe.core_pictures(name).source(frame, set(frames), zone_keys(_load_zone_or_404(name, zone_id)))
        return {**pipe.zone_region(name, zone_id, frames, src), "frame": frame}
    except (RuntimeError, FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=409, detail=str(e))


# ---- band control points of an outline zone (2026-10-21, engine/bandmap.py): position + two whiskers per key frame
def _band_frames(name: str, frame: int) -> List[int]:
    """Frames the points are tracked over – the same span as the zone preview (active version, cores on disk)."""
    d = _objects().dir(name)
    if (_objects().get(name) or {}).get("kind") == "group":
        # a group has no core/ of its own (its outline = the members' composition): the span was [frame], so the points
        # were never tracked in the preview while the run tracked them (SH160_150, 2026-11-24)
        return _active_run_frames(name) or [frame]
    return [x for x in _active_run_frames(name) if (d / "core" / f"c_{x:04d}.png").exists()] or [frame]


def _band_outside(name: str, frame: int) -> Optional[str]:
    """Why the band / zone area cannot be shown in `frame`: the frame is past the computed SAM 3.1 core (e.g. core F1–60,
    frame 140) – nothing to track or snap the points to there. None = inside."""
    frames = _band_frames(name, frame)
    if frame in frames:
        return None
    return (f"F{frame} poza policzonym rdzeniem SAM 3.1 (F{frames[0]}–{frames[-1]}) – pas i jego punkty tylko w tym "
            f"zakresie; dalsze klatki = policz „Rdzeń” dla nich (obszar roboczy)")


class _BandOwner:
    """A band with control points (one band system, user decision 2026-10-22): a whole-outline zone of stage 5 or a
    stage with a band (VideoMaMa). Its params hold `band_points` + the sliders' reference `band_ref_out / _in`;
    `out` / `inn` = the sliders now (the constant band), `owner_id` = the tracking cache key."""

    def __init__(self, name: str, kind: str, params: Dict[str, Any], owner_id: str, out: float, inn: float, save):
        self.name, self.kind, self.params, self.owner_id = name, kind, dict(params or {}), owner_id
        self.out, self.inn, self._save = float(out), float(inn), save
        self.key, self.obj_name = "", name      # band owner key (engine/objband.py) and the object it belongs to
        self.inset_feather = 0.0                # the inset feather slider now (the proposal's inset floor, 2026-10-26)

    def defaults(self) -> Dict[str, Any]:
        return {"out": int(round(self.out)), "in": int(round(self.inn))}

    def scales(self) -> Tuple[float, float]:
        from engine.objband import BandSettings, scales
        return scales(BandSettings(self.out, self.inn, 0.0, 0.0, band_ref_out=self.params.get("band_ref_out"),
                                   band_ref_in=self.params.get("band_ref_in")))

    def refs(self) -> Dict[str, float]:
        return {"band_ref_out": self.out, "band_ref_in": self.inn}

    def store(self, pts) -> None:
        params = {**self.params, "band_points": pts}
        if not pts:   # no points = the constant band again (bit-identical)
            params["band_points"] = []
            params["band_ref_out"] = None
            params["band_ref_in"] = None
        self.params = params
        self._save(params)
        _objects().update(self.name, tool={"final_valid": False})


def _shared_save(root: str):
    """Save of the shared object band (engine/objband.py): the main object of the group, field `band`."""
    from engine.objband import KEYS

    def save(params):   # the points; the band's sliders (2026-10-24) stay as they are
        store = _objects()
        store.update(root, band={**(store.get(root).get("band") or {}), **{k: params.get(k) for k in KEYS}})
    return save


def _zone_own_save(name: str, z):
    from engine.objband import KEYS
    from engine.zones import save_zone

    def save(params):
        z.params = {k: v for k, v in {**(z.params or {}), **params}.items() if not (k in KEYS and not v)}
        save_zone(_objects().dir(name), z)
    return save


def _zone_owner(name: str, z) -> _BandOwner:
    """The band of a whole-outline zone (engine/objband.band_for): the shared object band (default, 2026-10-22) or its
    own points (detached)."""
    from engine.objband import KEYS, band_for
    store = _objects()
    obj = store.get(name)
    key = f"zone:{z.zone_id}"
    b = band_for(obj, key, root=obj, zone=z)
    p = z.params or {}
    if b.shared:
        ow = _BandOwner(name, "zone", {**{k: v for k, v in p.items() if k not in KEYS}, **b.points_params()},
                        b.owner_id, b.out_px, b.in_px, _shared_save(name))
    else:
        ow = _BandOwner(name, "zone", p, b.owner_id, b.out_px, b.in_px, _zone_own_save(name, z))
    ow.key, ow.obj_name = key, name
    ow.inset_feather = float(b.inset_feather_px or 0.0)
    return ow


BAND_STAGES = ("videomama", "matanyone", "ltx")


def _stage_own_save(name: str, stage: str):
    """The save of a stage's own band points (detached): the object field `edge_band` (stage 3), the stage dict (4 / 7)."""
    from engine.objband import KEYS
    store = _objects()
    if stage == "matanyone":
        def save_ma(params):
            pts = params.get("band_points") or []
            store.update(name, edge_band={k: params.get(k) for k in KEYS} if pts else None)
        return save_ma

    def save(params):
        cur = dict(store.get(name).get(stage) or {})
        cur.update({k: params.get(k) for k in KEYS})
        store.update(name, **{stage: cur})
    return save


def _stage_owner(name: str, stage: str) -> _BandOwner:
    """The band of a stage (engine/objband.band_for): the shared object band (default, 2026-10-22) or the stage's own
    points (detached); a part = its group. `stage` = a stage name or "zone:<zone_id>" (a whole-outline zone of stage 5).
    The band settings of the stage come from its settings function (edge_settings / videomama / ltx object_settings –
    an instance of the one model), so a detached stage reads defaults.json like its run does."""
    if stage.startswith("zone:"):
        return _zone_owner(name, _load_zone_or_404(name, stage[5:]))
    if stage not in BAND_STAGES:
        raise HTTPException(status_code=400, detail=f"Pas z punktami: etap {'|'.join(BAND_STAGES)}")
    store = _objects()
    b = _stage_settings(stage, store.get(name))["band"]
    if not b.active:
        raise HTTPException(status_code=409, detail="Wynik LTX-2.5 „surowy” nie ma pasa – wybierz „pas” w palecie LTX-2.5")
    if b.shared:
        ow = _BandOwner(name, "stage", b.points_params(), b.owner_id, b.out_px, b.in_px, _shared_save(name))
    else:
        own = {"videomama": store.get(name).get("videomama"), "ltx": store.get(name).get("ltx"),
               "matanyone": store.get(name).get("edge_band")}[stage] or {}
        from engine.objband import KEYS
        ow = _BandOwner(name, "stage", {k: own.get(k) for k in KEYS}, b.owner_id, b.out_px, b.in_px, _stage_own_save(name, stage))
    ow.key, ow.obj_name = stage, name
    ow.inset_feather = float(b.inset_feather_px or 0.0)
    return ow


def _stage_settings(stage: str, obj: Dict[str, Any], overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The settings dict of a stage with a band – each an instance of the one band settings model (`s["band"]` =
    engine/objband.BandSettings); `overrides` = palette values not saved yet (canonical names)."""
    if stage == "ltx":
        from engine.ltx_alpha import object_settings
    elif stage == "videomama":
        from engine.videomama import object_settings
    else:
        from engine.edge import edge_settings as object_settings
    return object_settings(obj, overrides)


def _band_state(name: str, z, frame: int) -> Dict[str, Any]:
    return _band_state_o(name, _zone_owner(name, z), frame)


def _band_state_o(name: str, ow: "_BandOwner", frame: int) -> Dict[str, Any]:
    from engine.bandmap import band_points
    from engine.bandtrack import track_positions
    from engine.zonecache import ZoneCache
    name = ow.name
    pts = band_points(ow.params)
    defaults = ow.defaults()
    if not pts:
        return {"frame": frame, "points": [], "defaults": defaults}
    pipe = _pipeline()
    frames = _band_frames(name, frame)
    # the same frame span as the zone preview (one tracking per point set, shared); never waited for here – the
    # nearest keys' positions until the background tracking is done ("tracking": true, the UI polls)
    tracker = pipe._zone_tracker()
    front_fn, _ = pipe.front_holdout(name, frames, need=False)
    tinfo: Dict[str, Any] = {}
    pos = track_positions(pts, frames, tracker, pipe._band_tracker_frames(name) if tracker else None,
                          ZoneCache(_objects().dir(name), ow.owner_id).dir, core_at=pipe.band_core_at(name),
                          occluder_at=front_fn, resolve=[frame], wait=False, info=tinfo).get(frame)
    if pos is None:                     # a frame outside the tracked span: the nearest key's position
        from engine.bandmap import static_positions
        pos = static_positions(pts, [frame])[frame]
    try:   # the outline the band is built on (a group: its members with the seam) – snap + normal for the whiskers
        core = pipe.preview_core(name, [frame])[frame]
    except FileNotFoundError:
        core = None
    so, si = ow.scales()        # the sliders size the band, the points shape it (2026-10-21)
    from engine.bandedit import state_points
    out = state_points(pts, frame, pos, core, so, si)
    return {"frame": frame, "points": out, "defaults": defaults, "tracking": bool(tinfo.get("pending")),
            "scale": {"out": round(so, 4), "in": round(si, 4)}}


@app.get("/api/object/{name}/zones/{zone_id}/band/{frame}")
def get_zone_band(name: str, zone_id: str, frame: int):
    """Band control points of the zone in `frame`: tracked position (CoTracker3, cached), visibility, the two widths
    (animated between keys) and whether `frame` is a key of the point. Not a job: it never waits (tracking runs in the
    background) – as a job it marked the app busy and the band area of the same frame was skipped (user report
    2026-10-21: „dalej nie widać zakresu”)."""
    z = _load_zone_or_404(name, zone_id)
    try:
        return _band_state(name, z, frame)
    except (RuntimeError, FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=409, detail=str(e))


class BandPointRequest(BaseModel):
    id: Optional[str] = None             # absent = a new point
    x: Optional[float] = None            # position in this frame (full-frame px); absent = where the point is now
    y: Optional[float] = None
    out: Optional[float] = None          # whisker into the background (px); absent = the current (animated) value
    in_: Optional[float] = Field(None, alias="in")   # whisker into the object (px)
    ang: Optional[float] = None          # tilt of the whisker pair round the point, degrees (0 = along the normal; ±80 max)


@app.put("/api/object/{name}/zones/{zone_id}/band/{frame}")
@object_edit
def put_zone_band(name: str, zone_id: str, frame: int, req: BandPointRequest):
    """Add a band point in `frame` or set a key of an existing one there (position and / or widths). Width 0 on both
    sides = a gap in the band. Any change invalidates the zone's result (new version on „Zastosuj”)."""
    from engine.zones import region_mode
    z = _load_zone_or_404(name, zone_id)
    if z.criterion != "matte" or region_mode(z) != "outline":
        raise HTTPException(status_code=400, detail="Punkty pasa tylko dla strefy „cały obrys”")
    return _band_put(_zone_owner(name, z), frame, req)


def _band_put(ow: "_BandOwner", frame: int, req: "BandPointRequest") -> Dict[str, Any]:
    from engine.bandmap import band_points
    name = ow.name
    outside = _band_outside(name, frame)
    if outside:   # a key there is never tracked nor snapped (user report 2026-11-06)
        raise HTTPException(status_code=409, detail=outside)
    pts = [dict(p) for p in band_points(ow.params)]
    if not ow.params.get("band_ref_out"):   # the sliders as they are now = scale 1 for these points
        ow.params = {**ow.params, **ow.refs()}
    state = _band_state_o(name, ow, frame)
    from engine.bandedit import BandEditError, put_point
    so, si = ow.scales()
    try:
        pts, pid = put_point(pts, frame, {q["id"]: q for q in state["points"]}, state["defaults"], so, si,
                             id=req.id, x=req.x, y=req.y, out=req.out, in_=req.in_, ang=req.ang)
    except BandEditError as e:
        raise HTTPException(status_code=e.status, detail=e.detail)
    ow.store(pts)
    return {"success": True, "point": pid, "band": _band_state_o(name, ow, frame)}


@app.delete("/api/object/{name}/zones/{zone_id}/band/{point_id}")
@object_edit
def delete_zone_band(name: str, zone_id: str, point_id: str, frame: Optional[int] = None):
    """Remove a band point, or only its key in `frame` (?frame=N; the last key removes the point)."""
    return _band_delete_point(_zone_owner(name, _load_zone_or_404(name, zone_id)), point_id, frame)


def _band_delete_point(ow: "_BandOwner", point_id: str, frame: Optional[int]) -> Dict[str, Any]:
    from engine.bandedit import BandEditError, delete_point
    from engine.bandmap import band_points
    try:
        pts = delete_point(band_points(ow.params), point_id, frame)
    except BandEditError as e:
        raise HTTPException(status_code=e.status, detail=e.detail)
    ow.store(pts)
    return {"success": True}


@app.delete("/api/object/{name}/zones/{zone_id}/band")
@object_edit
def delete_zone_band_keys(name: str, zone_id: str, frame: Optional[int] = None):
    """Band keys of ALL points in `frame` (?frame=N – playback bar 🔑✕ / Delete / RMB on the triangle, 2026-10-21; a point
    left without keys goes too), or every band point (no frame = the constant band again)."""
    return _band_delete_keys(_zone_owner(name, _load_zone_or_404(name, zone_id)), frame)


def _band_delete_keys(ow: "_BandOwner", frame: Optional[int]) -> Dict[str, Any]:
    from engine.bandedit import BandEditError, delete_keys
    from engine.bandmap import band_points
    try:
        pts, removed = delete_keys(band_points(ow.params), frame)
    except BandEditError as e:
        raise HTTPException(status_code=e.status, detail=e.detail)
    ow.store(pts)
    return {"success": True, "removed": removed, "points": [p["id"] for p in pts]}


# ----------------------------------------------------------------------------- band of a stage (one band system)
class BandParamsRequest(BaseModel):
    band_points: List[Dict[str, Any]] = []
    band_ref_out: Optional[float] = None
    band_ref_in: Optional[float] = None


@app.get("/api/object/{name}/stage_band/{stage}/params")
def get_stage_band_params(name: str, stage: str):
    """The band points of a stage as stored (+ the sliders' reference) – what Ctrl+Z restores."""
    ow = _stage_owner(name, stage)
    return {k: ow.params.get(k) for k in ("band_points", "band_ref_out", "band_ref_in")}


@app.put("/api/object/{name}/stage_band/{stage}/params")
@object_edit
def put_stage_band_params(name: str, stage: str, req: BandParamsRequest):
    """Ctrl+Z of a band edit (static/bandpoints.js): the points and their reference exactly as given."""
    ow = _stage_owner(name, stage)
    ow.params = {**ow.params, "band_ref_out": req.band_ref_out, "band_ref_in": req.band_ref_in}
    ow.store([dict(p) for p in req.band_points])
    return {"success": True}


class BandModeRequest(BaseModel):
    mode: str                            # "shared" | "own"


@app.put("/api/object/{name}/stage_band/{stage}/mode")
@object_edit
def put_stage_band_mode(name: str, stage: str, req: BandModeRequest):
    """„Odłącz → własny pas” (own: the stage gets a copy of the shared band – nothing changes in its result) or „wróć do
    wspólnego” (shared: the stage's own points are dropped, it reads the object band again). `stage` = a stage or
    "zone:<zone_id>"."""
    from engine.objband import mode
    if req.mode not in ("shared", "own"):
        raise HTTPException(status_code=400, detail="mode: shared | own")
    store = _objects()
    ow = _stage_owner(name, stage)
    obj_name, key = ow.obj_name, ow.key
    if mode(store.get(obj_name), key) == req.mode:
        return {"success": True, "mode": req.mode, "changed": False}
    if req.mode == "own":
        from engine.objband import band_for, save_sliders
        zone = _load_zone_or_404(obj_name, key[5:]) if key.startswith("zone:") else None
        # the band as this stage works with it now (the shared one): one detach for the points AND the sliders
        # (2026-10-24) – the stage keeps a copy of both in its own fields (objband.save_sliders in the own mode)
        b = band_for(store.get(obj_name), key, root=store.get(obj_name), zone=zone)
        _set_band_mode(obj_name, key, "own")
        save_sliders(store, obj_name, key, b.slider_dict(), zone=zone)
        from engine.objband import save_whole
        save_whole(store, obj_name, key, b.whole_core, zone=zone)
        own = _stage_owner(name, stage)
        own.params = {**own.params, **b.points_params()}
        if b.band_points:
            own.store(b.points_params()["band_points"])
    else:
        ow.params = {**ow.params, "band_ref_out": None, "band_ref_in": None}
        ow.store([])
        _set_band_mode(obj_name, key, "shared")
    store.update(obj_name, tool={"final_valid": False})
    return {"success": True, "mode": req.mode, "changed": True}


def _set_band_mode(obj_name: str, key: str, md: str) -> None:
    store = _objects()
    modes = dict(store.get(obj_name).get("band_modes") or {})
    if md == "own":
        modes[key] = "own"
    else:
        modes.pop(key, None)
    store.update(obj_name, band_modes=modes)


@app.get("/api/object/{name}/stage_band/{stage}/{frame}")
def get_stage_band(name: str, stage: str, frame: int):
    """Band control points of a stage with a band (VideoMaMa) in `frame` – as the zone's band (2026-10-22)."""
    try:
        return _band_state_o(name, _stage_owner(name, stage), frame)
    except (RuntimeError, FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.put("/api/object/{name}/stage_band/{stage}/{frame}")
@object_edit
def put_stage_band(name: str, stage: str, frame: int, req: BandPointRequest):
    """Add a band point of the stage in `frame` or set its key there (position / widths); invalidates the stage."""
    return _band_put(_stage_owner(name, stage), frame, req)


@app.delete("/api/object/{name}/stage_band/{stage}/{point_id}")
@object_edit
def delete_stage_band(name: str, stage: str, point_id: str, frame: Optional[int] = None):
    """Remove a band point of the stage, or only its key in `frame` (?frame=N; the last key removes the point)."""
    return _band_delete_point(_stage_owner(name, stage), point_id, frame)


@app.delete("/api/object/{name}/stage_band/{stage}")
@object_edit
def delete_stage_band_keys(name: str, stage: str, frame: Optional[int] = None):
    """Band keys of ALL points of the stage in `frame` (?frame=N), or every band point (no frame = constant band)."""
    return _band_delete_keys(_stage_owner(name, stage), frame)


class BandCopyRequest(BaseModel):
    source: str                          # "zone:<zone_id>" | "<stage>" | "band" (the shared object band)


@app.post("/api/object/{name}/stage_band/{stage}/copy")
@object_edit
def copy_band_points(name: str, stage: str, req: BandCopyRequest):
    """„Kopiuj klucze pasa z …” (user decision 2026-10-22): the band points of another owner (a stage-5 whole-outline zone
    or another stage) replace this band's; widths as the source SHOWS them (its slider scale), this band's sliders
    become the reference. `stage` = a stage name or "zone:<zone_id>" (copy into a zone)."""
    from engine.bandmap import band_points
    def owner(key: str) -> _BandOwner:
        if key == "band":   # the shared object band as stored (scale 1)
            from engine.objband import SHARED_OWNER, shared
            root = name
            b = shared(_objects().get(root))
            return _BandOwner(root, "object", b, SHARED_OWNER, b["band_ref_out"] or 0.0, b["band_ref_in"] or 0.0, _shared_save(root))
        if key.startswith("zone:"):
            return _zone_owner(name, _load_zone_or_404(name, key[5:]))
        return _stage_owner(name, key)
    src, dst = owner(req.source), owner(stage)
    if dst.owner_id == "band":
        raise HTTPException(status_code=409, detail="Etap czyta wspólny pas obiektu – „odłącz” go, żeby skopiować do niego "
                                                    "punkty z innego etapu, albo „ustaw jako wspólny” w źródle")
    so, si = src.scales()
    pts = []
    for p in band_points(src.params):
        keys = {k: {**v, "out": float(v.get("out", 0)) * so, "in": float(v.get("in", 0)) * si} for k, v in p["keys"].items()}
        pts.append({"id": p["id"], "keys": keys})
    if not pts:
        raise HTTPException(status_code=404, detail="Źródło nie ma punktów pasa")
    dst.params = {**dst.params, **dst.refs()}
    dst.store(pts)
    return {"success": True, "points": len(pts), "keys": sorted({int(k) for p in pts for k in p["keys"]})}


# ----------------------------------------------------------------------------- the shared object band (2026-10-22)
def _band_owner_keys(name: str) -> List[Tuple[str, str]]:
    """(object, key) of every band owner of `name`: the stages + its whole-outline zones (a group member has its own
    band, PLAN_GROUP_COMPOSE 2026-10-29)."""
    from engine.zones import load_zones, region_mode
    store = _objects()
    out = [(name, k) for k in BAND_STAGES]
    for z in load_zones(store.dir(name)):
        try:
            if z.criterion == "matte" and region_mode(z) == "outline":
                out.append((name, f"zone:{z.zone_id}"))
        except ValueError:
            continue
    return out


def _band_active(obj: Dict[str, Any], key: str) -> bool:
    """Whether the stage reads band points in its current mode: always, apart from LTX-2.5 „raw” (no band, 2026-10-24)."""
    if key == "ltx":
        from engine.ltx_alpha import object_settings as ltx_object_settings
        return ltx_object_settings(obj)["combine"] == "band"
    return True


def _has_clear_plate() -> bool:
    plates = (STATE.get("manifest") or {}).get("plates") or {}
    return bool(plates.get("cleanplate_align") or plates.get("cleanplate"))


@app.get("/api/object/{name}/band")
def get_object_band(name: str):
    """The shared band of the object (its group): points, keys, reference and the mode of every band owner
    (stages 3 / 4 / 7, the whole-outline zones of stage 5) – shared or own (detached, with its own point count)."""
    from engine.bandmap import band_points
    from engine.objband import SHARED_OWNER, mode, own_params, shared
    store = _objects()
    root = name
    b = shared(store.get(root))
    pts = band_points(b)
    owners = []
    for m, key in _band_owner_keys(name):
        obj = store.get(m)
        md = mode(obj, key)
        if md == "own":
            if key.startswith("zone:"):
                own = _load_zone_or_404(m, key[5:]).params or {}
            else:
                own = own_params(obj, key)
            n = len(band_points(own))
        else:
            n = len(pts)
        from engine.objband import band_for
        zd = _load_zone_or_404(m, key[5:]) if key.startswith("zone:") else None
        wc = band_for(obj, key, root=obj, zone=zd).whole_core   # „Wcięcie: cały rdzeń” as this owner works with it
        owners.append({"object": m, "key": key, "mode": md, "points": n, "active": _band_active(obj, key), "whole_core": wc})
    from engine.objband import band_for, sliders_migrated
    # the object band ITSELF (key SHARED_OWNER – never detached), not what some stage shows (a detached stage shows its own)
    sl = band_for(store.get(root), SHARED_OWNER).slider_dict() if sliders_migrated(store.get(root)) else None
    return {"object": root, "points": len(pts), "keys": sorted({int(k) for p in pts for k in p["keys"]}),
            "band_ref_out": b["band_ref_out"], "band_ref_in": b["band_ref_in"], "owners": owners,
            "sliders": sl,   # the shared sliders (2026-10-24; None = the object is not migrated yet)
            "whole_core": bool((store.get(root).get("band") or {}).get("whole_core")),
            # „Popraw clear plate'em”: shown only with a clear plate loaded (user decision 2026-12-14)
            "clear_plate": _has_clear_plate(), "clear_fix": store.get(root).get("clear_fix") or {}}


class BandWholeRequest(BaseModel):
    stage: str      # matanyone | videomama | ltx | zone:<id> – the palette the switch was used in
    on: bool


@app.put("/api/object/{name}/band_whole")
@object_edit
def put_band_whole(name: str, req: BandWholeRequest):
    """„Wcięcie: cały rdzeń” (user decision 2026-10-29): the band covers the whole core – the model replaces it
    everywhere, the inset feather keeps that much core around the core's middle (engine/bandsys `whole`). Saved like the
    sliders: the shared object band (every shared stage ↻) or the detached owner's own field."""
    from engine.objband import save_whole
    key = req.stage
    if key not in ("matanyone", "videomama", "ltx") and not key.startswith("zone:"):
        raise HTTPException(status_code=400, detail="stage: matanyone | videomama | ltx | zone:<id>")
    zone = _load_zone_or_404(name, key[5:]) if key.startswith("zone:") else None
    m = save_whole(_objects(), name, key, req.on, zone=zone)
    return {"success": True, "mode": m, "whole_core": bool(req.on)}


class ClearFixRequest(BaseModel):
    stage: str      # matanyone | videomama | ltx | zone:<id> (= stage 5) – the palette the switch was used in
    on: bool


@app.put("/api/object/{name}/clear_fix")
@long_job("Popraw clear plate'em: {name}")
async def put_clear_fix(name: str, req: ClearFixRequest):
    """„Popraw clear plate'em” (user decision 2026-12-14, engine/clearfix.py): the present result of the stage corrected
    with the clear plate (a version of its own), or back to the model's version; saved per stage, so every later run of
    it does the same. No model run. 409 without a clear plate."""
    from engine.clearfix import STAGES as CF_STAGES, switch
    stage = "vitmatte" if req.stage.startswith("zone:") else req.stage
    if stage not in CF_STAGES:
        raise HTTPException(status_code=400, detail="stage: matanyone | videomama | ltx | zone:<id>")
    _objects().get(name)
    pipe = _pipeline()
    try:
        res = await asyncio.get_running_loop().run_in_executor(None, lambda: switch(pipe, name, stage, req.on))
    except (RuntimeError, FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=409, detail=f"Popraw clear plate'em: {e}")
    from engine.export import mark_dependents
    return {"success": True, "stage": stage, **res, "dependents_to_recompute": mark_dependents(_objects(), name)}


@app.get("/api/object/{name}/band/params")
def get_object_band_params(name: str):
    """The shared band as stored (what Ctrl+Z restores)."""
    from engine.objband import shared
    store = _objects()
    return shared(store.get(name))


@app.put("/api/object/{name}/band/params")
@object_edit
def put_object_band_params(name: str, req: BandParamsRequest):
    """The shared band exactly as given (Ctrl+Z of „odłącz” / „ustaw jako wspólny” / a band edit)."""
    store = _objects()
    root = name
    pts = [dict(p) for p in req.band_points]
    store.update(root, band={**(store.get(root).get("band") or {}), "band_points": pts,
                             "band_ref_out": req.band_ref_out if pts else None, "band_ref_in": req.band_ref_in if pts else None})
    store.update(root, tool={"final_valid": False})
    return {"success": True}


@app.delete("/api/object/{name}/band")
@object_edit
def delete_object_band(name: str, frame: Optional[int] = None):
    """Keys of the shared band in `frame` (?frame=N), or the whole shared band (every stage on it = constant band)."""
    from engine.objband import SHARED_OWNER, shared
    store = _objects()
    root = name
    ow = _BandOwner(root, "object", shared(store.get(root)), SHARED_OWNER, 0.0, 0.0, _shared_save(root))
    return _band_delete_keys(ow, frame)


class BandFromRequest(BaseModel):
    source: str                          # a stage or "zone:<zone_id>" (detached) whose points become the shared band


@app.post("/api/object/{name}/band/from")
@object_edit
def set_object_band_from(name: str, req: BandFromRequest):
    """„Ustaw jako wspólny”: the points of a detached stage / zone become the shared band of the object (as stored, with
    their reference – the source's result does not change) and the source reads it again (shared). Every other stage on
    the shared band changes with it (↻ where computed)."""
    from engine.bandmap import band_points
    from engine.objband import KEYS
    src = _stage_owner(name, req.source)
    if src.owner_id == "band":
        raise HTTPException(status_code=409, detail="To już jest wspólny pas obiektu")
    pts = band_points(src.params)
    if not pts:
        raise HTTPException(status_code=404, detail="Źródło nie ma punktów pasa")
    store = _objects()
    root = src.obj_name
    # „ustaw jako wspólny” = this owner's band – its points AND its sliders (one band, 2026-10-24) – becomes the object's
    from engine.objband import band_for
    zone = _load_zone_or_404(src.obj_name, src.key[5:]) if src.key.startswith("zone:") else None
    b = band_for(store.get(src.obj_name), src.key, root=store.get(root), zone=zone)
    nb = {**(store.get(root).get("band") or {}), **{k: src.params.get(k) for k in KEYS}, **b.slider_dict()}
    nb.pop("whole_core", None)
    if b.whole_core:
        nb["whole_core"] = True
    store.update(root, band=nb)
    src.params = {**src.params, "band_ref_out": None, "band_ref_in": None}
    src.store([])
    _set_band_mode(src.obj_name, src.key, "shared")
    store.update(root, tool={"final_valid": False})
    return {"success": True, "points": len(pts), "keys": sorted({int(k) for p in pts for k in p["keys"]})}


class BandProposeRequest(BaseModel):
    frame: int
    stage: str                           # the band being edited: a stage (matanyone | videomama | ltx) or "zone:<id>"
    replace: bool = False                # the band already has points: replace them (the UI asks first)


@app.post("/api/object/{name}/band/propose")
@object_edit
@long_job("Propozycja pasa (Sapiens2-seg-0.4B): {name}", quiet=True)
def propose_band(name: str, req: BandProposeRequest):
    """„Zaproponuj pas” (plan docs/PLAN_SAPIENS2.md point 1, user decisions 2026-10-22): Sapiens2-seg-0.4B body parts
    of the person in `frame` -> band points of the band the stage works with (the shared object band unless the stage
    is detached), one key in `frame`: hair wide, clothing narrow, skin thin, each point max(rule, automatic width
    measured on the plate). Only people. Points the band already has are replaced only with `replace` (409 asks)."""
    from engine import sapiens2
    from engine.bandmap import band_points
    from engine.bandseed import MIN_PERSON, person_share, propose
    from engine.edge import adaptive_band_width
    ow = _stage_owner(name, req.stage)
    have = band_points(ow.params)
    if have and not req.replace:
        raise HTTPException(status_code=409, detail=f"Pas ma już {len(have)} punktów – zastąpić je propozycją?")
    pipe = _pipeline()
    try:
        core = np.asarray(pipe.preview_core(ow.obj_name, [req.frame])[req.frame]) > 0.5
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    if not core.any():
        raise HTTPException(status_code=404, detail=f"Pusta maska obiektu w klatce {req.frame}")
    img = np.clip(np.asarray(pipe.loader.frame(req.frame), np.float32), 0, 1)
    pipe.release_comfy_gpu("sapiens2")
    try:
        cls = sapiens2.segment_object(sapiens2.get_runner(), img, core)
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    if person_share(core, cls) < MIN_PERSON:
        raise HTTPException(status_code=422, detail="Sapiens2 nie widzi tu osoby – propozycja pasa działa tylko dla ludzi")
    g = img.mean(axis=2)
    flow = None
    fr = _shot_frames()
    if fr and req.frame - 1 >= fr[0]:
        u8 = lambda x: np.clip(x * 255, 0, 255).astype(np.uint8)
        gp = np.clip(np.asarray(pipe.loader.frame(req.frame - 1), np.float32), 0, 1).mean(axis=2)
        flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST).calc(u8(gp), u8(g), None)
    auto_w = adaptive_band_width(core, g, flow, pipe.shutter, 1.0)
    # „Wcięcie w rdzeń” at 0 means 0 (user decision 2026-10-23: the proposed points cut 10–14 px into the core): no
    # inset on any point; the 0 reference keeps them at scale 1, so a whisker dragged on one point is plain px there
    # (as hand-set points made at 0)
    # every point's inset >= the inset feather now: the proposal never makes the feather ramp cross the core edge
    # (2026-10-26); the points are at scale 1 for the sliders as they are (refs below), so px compare directly
    pts, stats = propose(core, cls, req.frame, auto_w, (ow.out, ow.inn), inset=ow.inn > 0, min_in=ow.inset_feather)
    if not pts:
        raise HTTPException(status_code=422, detail="Brak części ciała na obrysie – pas zostaje stały")
    ow.params = {**ow.params, **ow.refs()}      # the sliders as they are now = scale 1 for these points
    ow.store(pts)
    return {"success": True, "points": len(pts), "keys": [req.frame], "replaced": len(have), **stats,
            "model": sapiens2.LABEL}


_LINES_CACHE = LockedLRU(160)   # band lines by CONTENT (stage_band_lines)


def _band_lines_cached(name: str, frame: int, mask: np.ndarray, out: float, inn: float, fi: float, fo: float, pts,
                       cacheable: bool, unit: float = 0.0) -> Dict[str, Any]:
    """The band lines of `mask` (bool, plate px) for the sliders / points / feathers, computed ONCE per content: every
    stage on the shared band (3 / 4 / 7 on the same base) asks for the very same lines – one entry serves them all
    (user request 2026-10-24: connected stages share one cache). Not kept while the mask is the stand-in or the band
    points are still tracked (`cacheable`)."""
    from engine.bandsys import band_lines
    m = np.asarray(mask) > 0.5
    pts = list(pts or [])
    key = json.dumps([name, frame, list(m.shape), int(zlib.crc32(np.packbits(m).tobytes())), float(out), float(inn),
                      float(fi), float(fo), [[round(float(v), 2) for v in p] for p in pts], float(unit)])
    hit = _LINES_CACHE.get(key) if cacheable else None
    if hit is not None:
        return dict(hit)
    # one function, on the band's crop (engine/bandsys.band_lines – the same lines, ~4x faster on a 6K frame)
    res = band_lines(m, out, inn, fi, fo, pts, unit)
    if cacheable:
        _LINES_CACHE.put(key, res)
    return dict(res)


def _zone_band_lines(name: str, zone_id: str, frame: int) -> Dict[str, Any]:
    """The band lines of a whole-outline zone with nothing painted (stage 5: ViTMatte / BiRefNet) on the SAME path as
    stages 3 / 4 / 7 (user request 2026-11-20: the zone band preview was slow): a plain GET, never a long_job (the
    region endpoint answered 409 while any job ran and the UI gave up after ~12 s), cached by content in
    _LINES_CACHE. The geometry stays the zone's own (pipeline.zone_region: outline_regions + area_lines), so the
    lines show exactly what „Zastosuj” computes. A zone with a drawing (exclusion tracked by CoTracker3) -> 409,
    its area comes from …/zones/{id}/region/{f}."""
    from engine import bandtrack
    from engine.zones import outline_without_drawing
    z = _load_zone_or_404(name, zone_id)
    if not outline_without_drawing(z):
        raise HTTPException(status_code=409, detail=f"Strefa {zone_id} ma rysunek – obszar z …/zones/{zone_id}/region/{frame}")
    outside = _band_outside(name, frame)
    if outside:
        return {"frame": frame, "contours": [], "outside": outside}
    pipe = _pipeline()
    try:
        mask = np.asarray(pipe.preview_core(name, [frame])[frame]) > 0.5
        span = _band_frames(name, frame)   # the points tracked as „Zastosuj” places them (2026-11-24)
        pf = pipe.band_points_fn(name, pipe.zone_band(name, z), span, only=[frame])
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    approx = bool(pipe.last_mask12_approx)
    pts = [[round(float(v), 2) for v in p] for p in ((pf(frame) if pf else None) or [])]
    # cached only when nothing outside this object's mask and band shapes the area (excluded objects, group members
    # read other objects' masks, which change without touching this key)
    plain = not (z.params or {}).get("exclude_objects") and not pipe.group_members(name) and not pipe._is_group(name)
    cacheable = plain and not approx and not bandtrack._RUNNING
    key = json.dumps(["zone", name, zone_id, frame, list(mask.shape), int(zlib.crc32(np.packbits(mask).tobytes())),
                      z.params, (_objects().get(name) or {}).get("band"), pts], sort_keys=True, default=str)
    hit = _LINES_CACHE.get(key) if cacheable else None
    if hit is not None:
        return dict(hit)
    try:
        res = pipe.zone_region(name, zone_id, span, frame)
    except (RuntimeError, FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=409, detail=str(e))
    if cacheable and not res.get("approx"):
        _LINES_CACHE.put(key, res)
    return dict(res)


def _STATE_PLATE_KEY() -> Any:
    m = STATE.get("manifest") or {}
    return [(m.get("plates") or {}).get("beauty_clean") or (m.get("plates") or {}).get("beauty"), _mask_plate_denoise(),
            list(_exposure_of("beauty"))]


@app.get("/api/object/{name}/mask12_status")
def mask12_status(name: str):
    """Is the exact mask 1+2 of the work area ready (the band previews stop being „przybliżony” then)? A cheap poll –
    nothing is computed here (the batch runs once in the background, started by the first preview; 2026-10-24)."""
    return _pipeline().mask12_status(name)


@app.get("/api/object/{name}/stage_band/{stage}/{frame}/lines")
def stage_band_lines(name: str, stage: str, frame: int, outer_feather_px: Optional[float] = None,
                     reach_px: Optional[float] = None, inset_px: Optional[float] = None, feather_px: Optional[float] = None,
                     band_scale: Optional[float] = None, shift_px: Optional[float] = None):
    """Preview lines of a stage band in `frame` (plate px): band edges (dashed), where the inset / outer feather end
    (thin dashes) – one lines function for every band (engine/bandsys.py; a zone's lines come with GET
    …/zones/{id}/region/{f}) and ONE cache by content (_band_lines_cached, 2026-10-24): stages 3 / 4 / 7 on the shared
    band with the same base mask get the same entry. Slider values may be given for a live preview."""
    from engine import bandtrack
    if stage.startswith("zone:"):    # stage 5 whole-outline zone: the same path, the zone's own geometry
        return _zone_band_lines(name, stage[5:], frame)
    ow = _stage_owner(name, stage)   # every stage has its band (2026-10-24: no adaptive / region modes – no 409)
    pipe = _pipeline()
    # the band = the one settings model (engine/objband.BandSettings) with the palette values on top; the only thing
    # a stage adds is WHICH base mask its band lies on (mask 1+2 for 3, the VideoMaMa base for 4, the LTX mask source for 7)
    s = _stage_settings(stage, _objects().get(ow.name), {"out_px": reach_px, "in_px": inset_px, "inset_feather_px": feather_px,
                                                        "outer_feather_px": outer_feather_px})
    b = s["band"]
    try:
        if stage == "ltx":
            mask = pipe.ltx_mask(ow.name, [frame], s, pipe.preview_core(ow.name, [frame]))[frame]
        elif stage == "matanyone":
            mask = pipe.mask12_preview(ow.name, frame)[0]
        else:
            mask = pipe.vmm_base(ow.name, [frame], s, pipe.preview_core(ow.name, [frame]))[0][frame]
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    # the points as the run places them: tracked (CoTracker3) over the same span as the points' own state (_band_state_o),
    # never waited for here – a single-frame span had no keys inside, so the lines showed the core-motion positions
    # while the run used the tracks (SH160_150 F24, 2026-11-24: the preview looked right, the result cut the edge)
    pf = pipe.band_points_fn(ow.name, b, _band_frames(ow.name, frame), only=[frame])
    out, _inn, fi, fo = b.sliders
    inn = b.in_w   # inf with „cały rdzeń” (the band covers the whole core)
    pts = pf(frame) if pf else []
    approx = bool(pipe.last_mask12_approx)
    # band points: their positions settle when the CoTracker3 tracking ends – kept only when no tracking runs
    lines = _band_lines_cached(ow.name, frame, mask, out, inn, fi, fo, pts, cacheable=not approx and not bandtrack._RUNNING,
                               unit=_inn if b.whole_core else 0.0)
    return {"frame": frame, "approx": approx, **lines}


# ---- band export (Nuke Roto / After Effects masks, 2026-11-23) -> api/band_export.py
from api.band_export import make as _make_band_export
_r, _x = _make_band_export(STATE=STATE, long_job=lambda *a, **k: long_job(*a, **k), objects=lambda: _objects(),
                           lines_fn=lambda n, s, f: stage_band_lines(n, s, f), band_frames=lambda n, f: _band_frames(n, f),
                           work_frames=lambda: _work_frames(), plate_size=lambda: _plate_size(),
                           points_fn=lambda n, s, f: get_stage_band(n, s, f))
app.include_router(_r)


@app.post("/api/object/{name}/zones/{zone_id}/apply")
@long_job("Zastosuj strefę {zone_id}: {name}")
async def apply_zone_ep(name: str, zone_id: str, stage: Optional[str] = None):
    """„Zastosuj” (plan step 4): only the zones are recomputed (cache) on the base alpha of the active version -> a new
    version runs/v### (QA + edge report); 409 with `missing_front` when objects in front lack masks.
    `?stage=vitmatte` (stage 4, 2026-10-15): on the stage-3 MatAnyone2 version, brush + matte zones only."""
    from engine.zones import MissingFront
    _load_zone_or_404(name, zone_id)
    if stage not in (None, "vitmatte"):
        raise HTTPException(status_code=400, detail="stage: vitmatte (albo brak)")
    if stage:
        _require_stage(name, "vitmatte")
    pipe = _pipeline()
    cb = _ws_progress("object_progress", name)
    try:
        _, run_dir, info = await asyncio.get_running_loop().run_in_executor(
            None, lambda: pipe.apply_zone(name, _work_frames(), zone_id, cb, stage=stage))   # the work area, like stages 3 / 4 (2026-10-22)
    except MissingFront as e:
        raise _missing_front_409(e)
    except (RuntimeError, FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=409, detail=str(e))
    from engine.export import mark_dependents
    deps = mark_dependents(_objects(), name)
    return {"success": True, "run": run_dir.name, **info, "dependents_to_recompute": deps}


@app.get("/api/object/{name}/color_lab/{frame}")
def zone_color_pick(name: str, frame: int, x: float, y: float):
    """Pipette of the "color" zone criterion (Z24): median Lab of 5 x 5 px of the plate-to-mask display image (the image
    the zone key is computed on) around (x, y) in plate px; only those scanlines are decoded."""
    from engine.pipeline import PlateCropLoader
    from engine.zones import sample_lab
    w, h = _plate_size()
    if not (0 <= x < w and 0 <= y < h):
        raise HTTPException(status_code=400, detail="Punkt poza kadrem")
    xi, yi = int(x), int(y)
    y0, y1, x0, x1 = max(0, yi - 2), min(h, yi + 3), max(0, xi - 2), min(w, xi + 3)
    loader = PlateCropLoader(STATE["manifest"]["plates"]["beauty"], _beauty_display())
    try:
        patch = loader._rows(frame, y0, y1, x0, x1)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Brak klatki {frame}")
    bgr = np.median(np.clip(patch, 0, 1).reshape(-1, 3), axis=0)
    hexc = "#" + "".join(f"{int(round(float(c) * 255)):02x}" for c in bgr[::-1])
    return {"frame": frame, "x": xi, "y": yi, "lab": sample_lab(patch), "hex": hexc}


@app.delete("/api/object/{name}/zones/{zone_id}")
@object_edit
def delete_zone(name: str, zone_id: str):
    from engine.zones import zone_file
    try:
        p = zone_file(_objects().dir(name), zone_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not p.exists():
        raise HTTPException(status_code=404, detail="Brak strefy")
    p.unlink()
    _objects().update(name, tool={"final_valid": False})
    return {"success": True}


@app.get("/api/object/{name}/runs")
def object_runs(name: str):
    """Versions of the final result (Z2): runs/v### with run.json + qa.json summary; `active` = tool.active_run."""
    store = _objects()
    active = store.get(name)["tool"].get("active_run")
    out = []
    rd = store.dir(name) / "runs"
    # origin of the Experiments versions (2026-10-16): is their base still the current result of its stage?
    cur_stage = dict((store.get(name)["tool"].get("stage_runs") or {}))
    for d in sorted(rd.glob("v[0-9][0-9][0-9]")) if rd.is_dir() else []:
        try:
            rj = json.loads((d / "run.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue   # unfinished version (no run.json)
        qa = {}
        if (d / "qa.json").exists():
            try:
                qa = json.loads((d / "qa.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                qa = {}
        flags = qa.get("flags") or {}
        zones = {}
        edge_engine = _run_edge_engine(rj)
        for zid, st in (rj.get("zones") or {}).items():   # "Szczegóły" of the version: engines and time per frame
            if not isinstance(st, dict):
                continue
            fr, sec = st.get("frames") or 0, st.get("seconds")
            zones[zid] = {k: st.get(k) for k in ("engine", "preset", "frames", "seconds", "computed", "cached", "engine_share", "cleanplate")}
            zones[zid]["s_per_frame"] = round(float(sec) / fr, 2) if sec is not None and fr else None
        out.append({"run": d.name, "edge_mode": rj.get("edge_mode"), "seconds": rj.get("seconds"),
                    "created_at": rj.get("created_at"), "smoothing": rj.get("smoothing"), "band_px": rj.get("band_px"),
                    "gate_ok": qa.get("gate_ok") if qa else None, "flicker_median": qa.get("flicker_median"),
                    "n_flags": sum(1 for v in flags.values() if v),   # frames with at least one flag
                    "edge_corrected": (qa.get("edge") or {}).get("corrected"), "active": d.name == active,
                    "zones": zones, "applied_from": rj.get("applied_from"), "applied_zone": rj.get("applied_zone"),
                    "picture": "backlit" if str(rj.get("exposure") or "").startswith("backlit") else "beauty",   # engine/picture.py
                    "stage": rj.get("stage"),         # matanyone / vitmatte / core (stage 3 / 4 result, base 1+2) or None
                    "edge_engine": edge_engine,       # stage 5 versions: vitmatte | birefnet
                    "base": rj.get("base"),           # vitmatte: core | matanyone
                    "motion_blur": rj.get("motion_blur"),   # legacy: versions made before 2026-10-24 (the stage-version motion blur was removed, Final Touch only)
                    "base_run": rj.get("base_run"), "base_stage": rj.get("base_stage"),   # Experiments: made from this version
                    "base_outdated": bool(rj.get("base_run") and rj.get("base_stage") in ("matanyone", "videomama", "vitmatte", "ltx", "core")
                                          and rj.get("base_run") not in cur_stage.values()),
                    "ltx_mask_run": (rj.get("ltx") or {}).get("mask_source")
                    if re.fullmatch(r"v\d{3,}", str((rj.get("ltx") or {}).get("mask_source", ""))) else None,
                    "coverage": _run_cov(d.parent.parent, d.name)})   # frames the version computed ([[a, b], ...])
    return {"object": name, "active_run": active, "runs": out}


@app.delete("/api/object/{name}/runs/{run}")
@object_edit
def delete_run(name: str, run: str, dry: bool = False):
    """Delete a version (user request 2026-10-25, stage 5 "Version comparison"): `dry=1` = what would go (size) and
    what still uses it; otherwise the folder is deleted from disk for good (engine/run_delete.py, user decision
    2026-11-13). A version still named by the object (active, a stage's current result, the base of another version …)
    is refused with 409 + where."""
    from engine.run_delete import RUN_RE, delete_run as _delete_run, run_refs, run_size
    store = _objects()
    od = store.dir(name)
    if not RUN_RE.fullmatch(run) or not (od / "runs" / run).is_dir():
        raise HTTPException(status_code=404, detail=f"Brak wersji {run}")
    refs = run_refs(od, run)
    size = run_size(od / "runs" / run)
    if dry:
        return {"run": run, **size, "refs": refs}
    if refs:
        raise HTTPException(status_code=409, detail=f"Wersja {run} jest w użyciu – nie usuwam: {'; '.join(refs[:5])}")
    freed = _delete_run(od, run)
    return {"success": True, "run": run, **size, "freed_bytes": freed}


def _run_cov(obj_dir: Path, run: str):
    from engine.workarea import run_coverage
    try:
        return run_coverage(obj_dir, run)
    except (OSError, ValueError):
        return None


class ActiveRunRequest(BaseModel):
    run: str


@app.put("/api/object/{name}/active_run")
@object_edit
def set_active_run(name: str, req: ActiveRunRequest):
    """'Ustaw jako aktywną' (Z2): export and dependent objects use this version; final_valid from its qa.json."""
    store = _objects()
    d = store.dir(name) / "runs" / req.run
    if not (d / "run.json").exists():
        raise HTTPException(status_code=404, detail=f"Brak wersji {req.run}")
    qp = d / "qa.json"
    qa = json.loads(qp.read_text(encoding="utf-8")) if qp.exists() else None
    store.update(name, tool={"active_run": req.run, "final_valid": qa is not None,
                             "status": ("QA OK" if qa.get("gate_ok") else "QA: flagi") if qa else "brak QA"})
    from engine.export import mark_dependents
    deps = mark_dependents(store, name)
    return {"success": True, "active_run": req.run, "final_valid": qa is not None, "dependents_to_recompute": deps}


@app.get("/api/object/{name}/qa")
def object_qa(name: str, v: Optional[str] = None):
    store = _objects()
    run = v or store.get(name)["tool"].get("active_run")
    p = store.dir(name) / "runs" / (run or "") / "qa.json"
    if not run or not p.exists():
        return {}   # no version yet (Z17: 200 {} instead of a 404 in the console)
    return {**json.loads(p.read_text(encoding="utf-8")), "run": run}


class ObjectSettingsRequest(BaseModel):
    band_scale: Optional[float] = None
    shift_px: Optional[float] = None
    temporal_smoothing: Optional[str] = None
    thin_lens: Optional[str] = None
    use_backlit: Optional[bool] = None
    lupa_box: Optional[List[float]] = None
    depth_order: Optional[int] = None
    flags: Optional[List[str]] = None
    prompts: Optional[List[str]] = None  # SAM3 text prompt(s); changing it does not touch user keys (SPEC 7.1)
    ma_scale_mode: Optional[str] = None  # MatAnyone scale in 'Przelicz finalnie': auto (VRAM probe) | 1.0 | 0.75 | 0.5 | 0.35 | 0.25
    core_stabilize: Optional[bool] = None  # temporal stabilisation of the SAM3 core before the edge mode / zones (engine/corestab)
    core_invert: Optional[bool] = None  # „Odwróć”: SAM 3.1 selects the background, the object = the rest (engine/invert.py)
    core_soft_start: Optional[bool] = None  # MatAnyone edge band starts from the SAM3 probabilities (CoreCombine core_mode=soft)
    key_band_same: Optional[bool] = None  # key frames get the same edge band as the other frames (not the spec's +-3 px)
    correction_region_only: Optional[bool] = None  # Z21: recompute after a correction changes the core only in its tracked region
    vitmatte_base: Optional[str] = None  # stage 4 base (2026-10-15): "core" = mask 1+2 (stages 1+2) | "matanyone" = stage 3
    band_out_px: Optional[float] = None  # px mode of the edge band (2026-10-16): at least this far out of the mask 1+2 edge
    band_in_px: Optional[float] = None   # ... and into it; the adaptive width wins where larger; no shift of the mask
    band_in_feather_px: Optional[float] = None   # feather of the inset into the core (0 = hard switch, 2026-10-17)
    band_out_feather_px: Optional[float] = None  # feather from the outer band edge into the core (band system 2026-10-22)


def _edge_engine_default_model(name: str) -> Optional[str]:
    """`vitmatte_model` a new stage-5 zone gets from the object's engine: BiRefNet -> birefnet_hr_matting,
    ViTMatte -> None (the zone keeps the ViTMatte default)."""
    from engine.stage_models import edge_engines, effective_edge_engine
    eng = effective_edge_engine(_objects().get(name).get("edge_engine"), edge_engines(load_config()))
    return "birefnet_hr_matting" if eng == "birefnet" else None


class EdgeEngineRequest(BaseModel):
    engine: str                          # vitmatte | birefnet


@app.put("/api/object/{name}/edge_engine")
@object_edit
def put_edge_engine(name: str, req: EdgeEngineRequest):
    """Stage 5 engine of the object (user decision 2026-10-21: arrow menu in the stage bar when both are installed,
    default ViTMatte). Matte zones on a model of the other engine move to this engine's default model (their results
    become stale); a zone already on this engine (e.g. Lucida, ViTMatte small) keeps its model."""
    from engine.birefnet import MODELS as BIREFNET
    from engine.stage_models import EDGE_ENGINE_LABEL, EDGE_ENGINES, edge_engines
    from engine.zones import load_zones, save_zone
    if req.engine not in EDGE_ENGINES:
        raise HTTPException(status_code=400, detail=f"silnik etapu: {' | '.join(EDGE_ENGINES)}")
    if not edge_engines(load_config()).get(req.engine):
        raise HTTPException(status_code=409, detail=f"{EDGE_ENGINE_LABEL[req.engine]} nie jest zainstalowany – Doktor")
    store = _objects()
    d = store.dir(name)
    changed = []
    for z in load_zones(d):
        if z.criterion != "matte" or z.matting not in ("vitmatte", "matanyone"):
            continue
        cur = str((z.params or {}).get("vitmatte_model") or "base")
        if z.matting == "matanyone":
            if req.engine != "birefnet":
                continue
            z.matting = "vitmatte"     # BiRefNet stage: no MatAnyone2 zones (non-commercial; user decision 2026-10-21)
        elif (cur in BIREFNET) == (req.engine == "birefnet"):
            continue
        params = dict(z.params or {})
        if req.engine == "birefnet":
            params["vitmatte_model"] = "birefnet_hr_matting"
        else:
            params.pop("vitmatte_model", None)
        params.pop("model_px", None)          # each engine has its own default crop side (engine/zones.py edge_model_px)
        z.params = params
        save_zone(d, z)
        changed.append(z.zone_id)
    obj = store.update(name, edge_engine=req.engine, **({"tool": {"final_valid": False}} if changed else {}))
    return {"success": True, "edge_engine": req.engine, "zones_changed": changed, "object": obj}


@app.put("/api/object/{name}/settings")
@object_edit
def object_settings(name: str, req: ObjectSettingsRequest):
    """Object panel options (SPEC 1.2); any change invalidates the final result (new version on recompute)."""
    upd: Dict[str, Any] = {}
    if req.vitmatte_base is not None:   # only which base stage 4 lays its zones on: no result is invalidated
        from engine.stages import VITMATTE_BASES
        if req.vitmatte_base not in VITMATTE_BASES:
            raise HTTPException(status_code=400, detail=f"baza ViTMatte: {' | '.join(VITMATTE_BASES)}")
        if len([v for v in req.model_dump().values() if v is not None]) == 1:
            return {"success": True, "object": _objects().update(name, vitmatte_base=req.vitmatte_base)}
        upd["vitmatte_base"] = req.vitmatte_base
    from engine.edge import clamp_band_scale, clamp_shift_px
    if req.band_scale is not None:   # any typed value (sanity guards only; was 0.5–2 / ±3 px before 2026-10-16)
        upd["band_scale"] = clamp_band_scale(req.band_scale)
    if req.shift_px is not None:
        upd["shift_px"] = clamp_shift_px(req.shift_px)
    from engine.edge import clamp_band_px
    sl = {"out_px": None if req.band_out_px is None else clamp_band_px(req.band_out_px),
          "in_px": None if req.band_in_px is None else clamp_band_px(req.band_in_px),
          "inset_feather_px": None if req.band_in_feather_px is None else float(min(64.0, max(0.0, req.band_in_feather_px))),
          "outer_feather_px": None if req.band_out_feather_px is None else float(min(200.0, max(0.0, req.band_out_feather_px)))}
    from engine.objband import save_sliders
    save_sliders(_objects(), name, "matanyone", sl)   # the one save path of every palette (engine/objband)
    if req.temporal_smoothing is not None:
        if req.temporal_smoothing not in ("weak", "normal", "strong"):
            raise HTTPException(status_code=400, detail="wygładzanie: weak | normal | strong")
        upd["temporal_smoothing"] = req.temporal_smoothing
    if req.thin_lens is not None:
        if req.thin_lens not in ("auto", "off", "box"):
            raise HTTPException(status_code=400, detail="lupa: auto | off | box")
        upd["thin_lens"] = req.thin_lens
    if req.use_backlit is not None:
        upd["use_backlit"] = bool(req.use_backlit)
    if req.ma_scale_mode is not None:
        from engine.refine import MA_SCALE_MODES
        m = str(req.ma_scale_mode).strip()
        m = {"1": "1.0", "0.50": "0.5"}.get(m, m)
        if m not in MA_SCALE_MODES:
            raise HTTPException(status_code=400, detail="skala MatAnyone2: auto | 1.0 | 0.75 | 0.5 | 0.35 | 0.25")
        upd["ma_scale_mode"] = m
    if req.core_stabilize is not None:
        upd["core_stabilize"] = bool(req.core_stabilize)
    if req.core_invert is not None:
        from engine.core_import import core_source
        if _objects().get(name).get("kind") == "group":
            raise HTTPException(status_code=409, detail="Grupa nie ma własnego rdzenia – odwróć maskę w jej obiekcie")
        od = _objects().dir(name)
        if core_source(od):       # the user's mask: no SAM 3.1 run would do it
            from engine.invert import flip_imported_core
            flip_imported_core(od, bool(req.core_invert))
        upd["core_invert"] = bool(req.core_invert)
    if req.core_soft_start is not None:
        upd["core_soft_start"] = bool(req.core_soft_start)
    if req.key_band_same is not None:
        upd["key_band_same"] = bool(req.key_band_same)
    if req.correction_region_only is not None:
        upd["correction_region_only"] = bool(req.correction_region_only)
    if req.depth_order is not None:
        upd["depth_order"] = int(req.depth_order)
    if req.flags is not None:
        upd["flags"] = list(req.flags)
    store = _objects()
    if req.prompts is not None:
        det = dict(store.get(name).get("detect") or {})
        det["prompts"] = [p.strip() for p in req.prompts if p and p.strip()]
        det.setdefault("type", "text")
        if len(upd) == 0 and req.lupa_box is None:
            return {"success": True, "object": store.update(name, detect=det)}
        upd["detect"] = det
    tool: Dict[str, Any] = {"final_valid": False}
    if req.lupa_box is not None:
        tool["lupa_box"] = req.lupa_box
    obj = store.update(name, **upd, tool=tool)
    return {"success": True, "object": obj}


def _export_dir() -> Path:
    """Export folder (Z29): project.json -> export_dir, default <work>/matte_desk/export."""
    proj = STATE.get("shot_project")
    d = (proj.data.get("export_dir") if proj else None) or ""
    return Path(d) if d else Path(STATE["work_dir"]) / "export"


def _inside(p: Path, root: Path) -> bool:
    try:
        p.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


@app.get("/api/project/export_dir")
def get_export_dir():
    if not STATE.get("work_dir"):
        raise HTTPException(status_code=400, detail="Brak otwartego projektu")
    default = Path(STATE["work_dir"]) / "export"
    cur = _export_dir()
    shot_root = Path(STATE["work_dir"]).parent
    return {"path": str(cur).replace("\\", "/"), "default": str(default).replace("\\", "/"),
            "is_default": cur.resolve() == default.resolve(), "outside_work": not _inside(cur, shot_root)}


class ExportDirRequest(BaseModel):
    path: Optional[str] = None          # None / "" = default
    confirmed: bool = False             # a folder outside the shot's <work> needs the user's confirmation (EXR written there)


@app.put("/api/project/export_dir")
@when_idle("Zmiana katalogu eksportu")
def set_export_dir(req: ExportDirRequest):
    """Z29: export folder stored in project.json (the shot manifest is never written)."""
    proj = STATE.get("shot_project")
    if not proj:
        raise HTTPException(status_code=400, detail="Brak otwartego projektu")
    if req.path:
        p = Path(req.path)
        if not p.is_absolute():
            raise HTTPException(status_code=400, detail="Podaj pełną ścieżkę katalogu")
        if p.exists() and not p.is_dir():
            raise HTTPException(status_code=400, detail="To nie jest katalog")
        if not _inside(p, Path(STATE["work_dir"]).parent) and not req.confirmed:
            raise HTTPException(status_code=400, detail=f"Katalog poza projektem ({p}) – eksport zapisze tam EXR; potwierdź ('confirmed': true)")
        proj.data["export_dir"] = str(p).replace("\\", "/")
    else:
        proj.data.pop("export_dir", None)
    proj.save()
    return get_export_dir()


def _export_format_setting() -> str:
    """project.json -> export_format: auto (default) / png / exr. Never stored in the shot manifest."""
    proj = STATE.get("shot_project")
    return ((proj.data.get("export_format") if proj else None) or "auto").lower()


def _export_format_info(fmt: Optional[str] = None) -> Dict[str, Any]:
    from engine.export import EXPORT_FORMATS, resolve_export_format
    bit = int(STATE["manifest"].get("bit_depth", 16))
    cur = fmt or _export_format_setting()
    return {"format": cur, "resolved": resolve_export_format(cur, bit), "auto_resolves_to": resolve_export_format("auto", bit),
            "bit_depth": bit, "choices": list(EXPORT_FORMATS)}


@app.get("/api/project/export_format")
def get_export_format():
    """Mask export format (decision 2026-10-13): auto = PNG sequence for 8-bit sources, EXR for EXR sources."""
    if not STATE.get("work_dir"):
        raise HTTPException(status_code=400, detail="Brak otwartego projektu")
    return _export_format_info()


class ExportFormatRequest(BaseModel):
    format: str = "auto"                 # auto / png / exr


@app.put("/api/project/export_format")
@when_idle("Zmiana formatu eksportu")
def set_export_format(req: ExportFormatRequest):
    """Export format stored in project.json -> export_format (the shot manifest is never written)."""
    from engine.export import EXPORT_FORMATS
    proj = STATE.get("shot_project")
    if not proj:
        raise HTTPException(status_code=400, detail="Brak otwartego projektu")
    f = (req.format or "auto").lower()
    if f not in EXPORT_FORMATS:
        raise HTTPException(status_code=400, detail=f"Format musi być jednym z: {', '.join(EXPORT_FORMATS)}")
    if f == "auto":
        proj.data.pop("export_format", None)
    else:
        proj.data["export_format"] = f
    proj.save()
    return get_export_format()


@app.get("/api/project/mask_plate_denoise")
def get_mask_plate_denoise():
    """Plate-to-mask denoise (SPEC 4b, stage 0): auto = on for EXR / > 8-bit sources, off for 8-bit; `effective` used by
    the core and the final pass; defaults.json mplate.enabled = false turns it off everywhere."""
    if not STATE.get("work_dir"):
        raise HTTPException(status_code=400, detail="Brak otwartego projektu")
    return _mask_plate_denoise_info()


class MaskPlateDenoiseRequest(BaseModel):
    setting: str = "auto"                # auto / on / off


@app.put("/api/project/mask_plate_denoise")
@when_idle("Zmiana odszumiania plate'u do maskowania")
def set_mask_plate_denoise(req: MaskPlateDenoiseRequest):
    """Stored in project.json -> mask_plate_denoise (never in the shot manifest). Objects whose core was computed with
    the other effective value become stale ('do przeliczenia'); the interval cache hash includes the flag."""
    from engine.mplate import DENOISE_CHOICES, DENOISE_KEY
    from engine.stages import denoise_changed
    proj = STATE.get("shot_project")
    if not proj:
        raise HTTPException(status_code=400, detail="Brak otwartego projektu")
    v = (req.setting or "auto").lower()
    if v not in DENOISE_CHOICES:
        raise HTTPException(status_code=400, detail=f"Ustawienie musi być jednym z: {', '.join(DENOISE_CHOICES)}")
    before = _mask_plate_denoise()
    if v == "auto":
        proj.data.pop(DENOISE_KEY, None)
    else:
        proj.data[DENOISE_KEY] = v
    proj.save()
    info = _mask_plate_denoise_info()
    store = _objects()
    info["changed"] = info["effective"] != before
    info["stale_objects"] = [o["name"] for o in store.list() if denoise_changed(store, o["name"], info["effective"])]
    return info


def _merge_plate() -> Tuple[str, str, Optional[str]]:
    """(beauty pattern, colorspace, log curve of the plate colour profile) of the manifest / project – the plate Read of
    the .nk backdrop MERGEMATTE (RGB from the plate) and the curve an object's `log_curve` = `project` resolves to."""
    m = STATE.get("manifest") or {}
    pc = _project_curve()
    return (str((m.get("plates") or {}).get("beauty") or "").replace("\\", "/"), str(m.get("colorspace") or ""),
            pc.get("id") if pc else None)


def _project_curve() -> Optional[Dict[str, Any]]:
    """The project's plate colour profile as a MergeMatte log curve {"id", "label", "reason"} (api/color_profile.py,
    included below the MergeMatte router); None without a project."""
    return _color_profile_curve()


@app.post("/api/export/nk")
def export_nk_only():
    """'Tylko .nk' (Z29): the Nuke script for the existing export (outputs.json), without writing EXR again."""
    from engine.nuke_mattes import write_mattes_nk
    from engine.outputs import load_outputs, update_outputs
    if not STATE.get("work_dir"):
        raise HTTPException(status_code=400, detail="Brak otwartego projektu")
    data = load_outputs(STATE["work_dir"])
    if not data.get("objects") and not data.get("mattes_all"):
        raise HTTPException(status_code=409, detail="Brak eksportu – najpierw „Eksport”")
    m = STATE["manifest"]
    w, h = _plate_size()
    fr = data.get("frame_range") or [_shot_frames()[0], _shot_frames()[-1]]
    shot = data.get("shot") or m.get("shot", "shot")
    root = Path(data.get("export_dir") or _export_dir())
    from engine.final_touch import merge_matte_export
    from engine.ft_nuke import specs as ft_specs
    merge = merge_matte_export(STATE["work_dir"], [e["name"] for e in data.get("objects", [])], *_merge_plate())
    nk = write_mattes_nk(root / f"{shot}_mattes.nk", data, shot, int(fr[0]), int(fr[1]), w, h,
                         channels=data.get("mattes_all_channels") if data.get("mattes_all") else None, merge=merge,
                         ft=ft_specs(STATE["work_dir"], data))
    update_outputs(STATE["work_dir"], "mattes_nk", str(nk).replace("\\", "/"))
    return {"success": True, "nk": str(nk).replace("\\", "/")}


@app.get("/api/export/nk_text")
def export_nk_text():
    """The export's Nuke script as text (2026-11-16, „⧉ Kopiuj do schowka”): regenerated like „tylko .nk” (current
    Final Touch nodes, MergeMatte knobs), so Ctrl+V in Nuke's node graph pastes what the file holds."""
    r = export_nk_only()
    return {"success": True, "nk": r["nk"], "text": Path(r["nk"]).read_text(encoding="utf-8")}


def _active_run_frames(name: str) -> List[int]:
    """Frames of the object's active version (a version computed on a work area covers only it)."""
    from engine.workarea import run_frames
    o = _objects()
    fr = run_frames(o.dir(name), o.get(name)["tool"].get("active_run"))
    return [f for f in _shot_frames() if f in set(fr)] if fr else _shot_frames()


def _run_edge_engine(rj: Optional[Dict[str, Any]]) -> Optional[str]:
    """Stage 5 engine of a version (run.json; 2026-10-22: the HUD offers the other engine's mask): "birefnet" when a zone
    used a BiRefNet model, else "vitmatte"; None for a version of another stage. One rule for the version list and the
    group „Do grupy z:” picker."""
    if not rj or rj.get("stage") != "vitmatte":
        return None
    from engine.birefnet import MODELS as _BIREFNET_IDS
    ids = set(_BIREFNET_IDS.values()) | set(_BIREFNET_IDS)
    used = [str((st or {}).get("model") or "") for st in (rj.get("zones") or {}).values() if isinstance(st, dict)]
    return "birefnet" if any(m in ids for m in used) else "vitmatte"


class ExportRequest(BaseModel):
    objects: List[str] = []          # empty = all objects with a final result
    scope: str = "all"               # "all" = the whole shot, "work_area" = the work area (project.json work_area)
    multichannel: bool = True
    with_core: bool = False
    with_depth: bool = False
    format: Optional[str] = None     # auto / png / exr for this export only; None = project.json export_format
    # source of the matte (stage layout 2026-10-15): active = the active version with a valid final result (as before);
    # core = the mask 1+2 (SAM3 core + brush corrections, stage 2); matanyone / vitmatte = the result of stage 3 / 4;
    # version = the version `run` (stage 5 list; default the active one) of the one exported object
    source: str = "active"
    run: Optional[str] = None
    # the names are the selected object / group (+ the group's members switched on, user decision 2026-10-29): a
    # full export of exactly them – the shot's multi-EXR (their channels) is written too
    selection: bool = False


from engine.final_touch import FT_PREFIX, base_run as ft_base_run, set_context_provider as _ft_set_ctx   # noqa: E402

_ft_set_ctx(lambda: _ft_context())   # the Final Touch motion blur reads the open shot's plate through the app



def _group_coverage(group: str, frames: List[int]) -> List[List[int]]:
    """Frames of `frames` where every member of the group brings its „Do grupy z:” result (outside a member's life
    range it brings nothing – counted as covered): the coverage of the group's composition."""
    from engine.groups import member_run, members as group_members_of
    from engine.workarea import intervals_from_frames, is_visible, object_life, run_coverage
    store = _objects()
    ok = set(int(f) for f in frames)
    for m in group_members_of(store, group):
        r = member_run(store, m)
        run = ft_base_run(r["run"]) if r["run"] else r["run"]   # "ft:v002" covers what its base v002 covers
        if run == "core":
            try:
                cov = json.loads((store.dir(m) / "core_fix" / "core_fix.json").read_text(encoding="utf-8")).get("coverage")
            except (OSError, ValueError):
                cov = None
            if not cov:
                from engine.workarea import core_coverage
                cov = core_coverage(store.dir(m)) or []
        else:
            cov = run_coverage(store.dir(m), run) or [] if run else []
        life = object_life(store.get(m))
        ok = {f for f in ok if not is_visible(f, life) or any(a <= f <= b for a, b in cov)}
    return intervals_from_frames(sorted(ok)) if ok else []


def _export_source_run(name: str, source: str, run: Optional[str] = None, build_core: bool = False):
    """(run | "core" | None, why) of an object for an export source. "core" needs a current core (stage 1); the mask
    1+2 is (re)built by the caller when `build_core` (core_fix stale / missing)."""
    from engine.stages import blocked_for_export, core_fix_state, object_stages, stage_run
    store = _objects()
    tool = store.get(name)["tool"]
    if source == "core" and store.get(name).get("kind") == "group":
        # a group entity: "core" = its composition (members' „Do grupy z:” alphas + seams), nothing to (re)build
        from engine.export import CORE_RUN
        from engine.groups import member_run, members as group_members_of
        ms = group_members_of(store, name)
        if not ms:
            return None, "grupa jest pusta"
        miss = [r for r in (member_run(store, m) for m in ms) if not r["run"]]
        if miss:
            return None, "; ".join(f"„{r['member']}” – {r['why']}" for r in miss)
        return CORE_RUN, ""
    if source == "active":
        if blocked_for_export(store, [name], Path(STATE["work_dir"]), _mask_plate_denoise()):
            return None, "brak aktualnego wyniku finalnego (aktywnej wersji)"
        return tool.get("active_run"), ""
    if source in ("matanyone", "videomama", "vitmatte", "ltx"):
        r, ok, why = stage_run(store, name, source)
        if r and ok:
            return r, ""
        return None, why or {"matanyone": "brak wyniku etapu 3 MatAnyone2", "videomama": "brak wyniku etapu 4 VideoMaMa",
                             "vitmatte": "brak wyniku etapu 5 ViTMatte", "ltx": "brak wyniku etapu 7 LTX-2.5 Alpha-Gen"}[source]
    if source == "version":
        r = run or tool.get("active_run")
        if not r or not (store.dir(name) / "runs" / r / "run.json").exists():
            return None, f"brak wersji {r or ''}".strip()
        return r, ""
    if source == "final_touch":   # base + hand corrections (stage Final Touch): "ft:<base version>"
        b = _ft_base(name, build_core=build_core)
        return (FT_PREFIX + b["run"], "") if b["run"] else (None, b["why"])
    if source == "roto":   # curves with corrections not written yet: the export writes them (as a stale core_fix)
        from engine.roto import only_unsaved
        r, ok, why = stage_run(store, name, "roto")
        if r and (ok or (build_core and only_unsaved(store, name))):
            return r, ""
        return None, why or "maska nie jest zamieniona na krzywe (etap Roto)"
    st = {s["id"]: s["state"] for s in object_stages(store, name, Path(STATE["work_dir"]), mplate=_mask_plate_denoise())["stages"]}
    if st["core"] != "done":
        return None, "rdzeń SAM 3.1 nieaktualny albo nie policzony – „▶▶ Przelicz nieaktualne” (etap 1)"
    if not build_core and not core_fix_state(store, name)[1]:
        return None, "rdzeń + poprawki nieaktualna – „▶▶ Zastosuj poprawki” (etap 2)"
    return "core", ""


async def _export_by_source(req: "ExportRequest"):
    """Export with a chosen source (2026-10-15): every written object / group strictly from `req.source` (409 with the
    reasons); a full export takes objects without that source from EXPORT_FALLBACK. Every matte is written whole, as the
    preview shows it: objects in front are not subtracted (user decision 2026-12-21).
    The plain export (source "active", no version, no group named): objects only, any object without a current final
    result among those it writes = 409 „Przelicz finalnie”, a full export too."""
    from engine.export import core_fix_warning, export_objects
    from engine.groups import life_of
    from engine.workarea import missing_detail, need_missing, run_coverage
    if req.source not in EXPORT_SOURCES:
        raise HTTPException(status_code=400, detail=f"source: {' | '.join(EXPORT_SOURCES)}")
    if req.scope not in ("all", "work_area"):
        raise HTTPException(status_code=400, detail="scope = all | work_area")
    store = _objects()
    from engine.groups import group_depth, group_mask, is_group, list_groups, whole_results
    plain = req.source == "active" and not req.run and not any(
        (store.dir(n) / "object.json").exists() and is_group(store.get(n)) for n in req.objects)
    # group entities (PLAN_GROUP_COMPOSE): one layer each, at their front-most member; an empty group is no layer
    ents = [] if plain else [{**g, "depth_order": group_depth(store, g["name"])} for g in list_groups(store) if g.get("members")]
    every = store.list() + ents
    gnames = {g["name"] for g in ents}
    names = {o["name"] for o in every}
    want, needed = None, set(names)
    if req.objects:
        want, needed = [], set()
        for n in req.objects:
            if n not in names:
                raise HTTPException(status_code=404, detail=f"nieznany obiekt / grupa: {n}")
            needed.add(n)
            want.append(n)
    if plain:
        from engine.stages import blocked_for_export
        stale = blocked_for_export(store, sorted(needed) if want is not None else [o["name"] for o in every],
                                   Path(STATE["work_dir"]), _mask_plate_denoise())
        if stale:
            raise HTTPException(status_code=409, detail=f"Najpierw „Przelicz finalnie” (eksport nie bierze rdzenia ani nieaktualnego wyniku): {', '.join(stale)}")
    one = req.objects[0] if (req.run and len(req.objects) == 1 and req.objects[0] in names) else None
    runs, bad, fell, rotos = {}, {}, {}, set()
    for o in every:
        n = o["name"]
        if n not in needed:   # not written = not looked at (no matte depends on another one)
            continue
        strict = want is not None
        chain = [req.source] if strict else EXPORT_FALLBACK[req.source]
        if n in gnames and "core" not in chain and not whole_results(store, n):
            chain = chain + ["core"]   # a group with nothing computed on the whole: its composition (user 2026-10-29)
        if n in gnames and not strict:   # the mask picked in the group's row (user request 2026-11-30) goes first
            gm = group_mask(store, n)
            if gm:
                chain = [gm] + [c for c in chain if c != gm]
        why0 = ""
        for src in chain:
            r, why = _export_source_run(n, src, req.run if n == one else None, build_core=(src in ("core", "final_touch", "roto") and n in needed))
            if r:
                runs[n] = r
                if src == "roto":
                    rotos.add(n)
                if src != req.source:
                    fell[n] = EXPORT_SOURCE_LABEL[src]
                break
            why0 = why0 or why
        if n not in runs and n in needed:
            bad[n] = why0
    if want is None:      # full export: objects without any result are left out (like before: no final = not exported)
        needed = {n for n in needed if n in runs}
        bad = {}
    if bad:
        raise HTTPException(status_code=409, detail="Brak wyniku ze źródła „" + EXPORT_SOURCE_LABEL[req.source] + "”: " +
                            "; ".join(f"{n}: {w}" for n, w in sorted(bad.items())))
    # stage Roto: corrections made after the last „Zapisz wynik” go into the export
    from engine.roto import only_unsaved as roto_unsaved, write_run as roto_write
    for n in sorted(rotos & needed):
        if roto_unsaved(store, n):
            runs[n] = await asyncio.get_running_loop().run_in_executor(None, lambda n=n: roto_write(store, n))
    # the mask 1+2 of the written objects: rebuilt when stale (stage 2 „Zastosuj poprawki” done on the way)
    from engine.stages import core_fix_state
    pipe = None
    for n in sorted(needed - gnames):
        if runs.get(n) and ft_base_run(runs[n]) == "core" and not core_fix_state(store, n)[1]:
            pipe = pipe or _pipeline()
            JOBS.progress(f"Rdzeń + poprawki: {n}")
            from engine.workarea import core_coverage
            cov = core_coverage(store.dir(n)) or []
            fr = [f for f in _shot_frames() if any(a <= f <= b for a, b in cov)]
            await asyncio.get_running_loop().run_in_executor(None, lambda n=n, fr=fr: pipe.build_core_fix(n, fr))
    frames = _work_frames() if req.scope == "work_area" else _shot_frames()
    objs = [{**o, "tool": {**o["tool"], "active_run": runs[o["name"]]}} for o in every if o["name"] in runs]

    def coverage(n: str):
        if n in gnames and ft_base_run(runs[n]) == "core":
            return _group_coverage(n, frames)
        if ft_base_run(runs[n]) == "core":
            try:
                return json.loads((store.dir(n) / "core_fix" / "core_fix.json").read_text(encoding="utf-8")).get("coverage") or []
            except (OSError, ValueError):
                return []
        return run_coverage(store.dir(n), ft_base_run(runs[n])) or []
    holes = {}
    for n in sorted(runs):
        miss = need_missing((frames[0], frames[-1]), coverage(n), life_of(store, n))   # a group: members' union
        if miss:
            holes[n] = miss
    if holes:
        lbl = "całym ujęciu" if req.scope == "all" else f"zakresie pracy F{frames[0]}–{frames[-1]}"
        raise HTTPException(status_code=409, detail=missing_detail("Wynik finalny" if plain else EXPORT_SOURCE_LABEL[req.source], lbl, holes))
    m = STATE["manifest"]
    w, h = _plate_size()
    depth = None
    if req.with_depth:
        from engine.outputs import load_outputs
        depth = load_outputs(STATE["work_dir"]).get("depth", {}).get("path")
    from engine.export import EXPORT_FORMATS
    fmt = (req.format or _export_format_setting()).lower()
    if fmt not in EXPORT_FORMATS:
        raise HTTPException(status_code=400, detail=f"Format musi być jednym z: {', '.join(EXPORT_FORMATS)}")
    cb = _ws_progress("export_progress", "*")
    out = await asyncio.get_running_loop().run_in_executor(None, lambda: export_objects(
        Path(STATE["work_dir"]), m.get("shot", "shot"), objs, frames, w, h, int(m.get("bit_depth", 16)),
        req.multichannel and (want is None or req.selection), depth, req.with_core, cb, want, export_dir=_export_dir(),
        export_format=fmt, selection=req.selection,
        merge_plate=_merge_plate()))
    from engine.contract import validate
    warn = []
    if fell:
        warn.append("Inne źródło (brak wyniku „" + EXPORT_SOURCE_LABEL[req.source] + "”): " +
                    ", ".join(f"{n} → {s}" for n, s in sorted(fell.items())))
    warn.append(core_fix_warning(out))
    fb = [f"{e['name']}: {e['final_touch']['nuke']['why']}" for e in out.get("objects", [])
          if e["name"] in needed and ((e.get("final_touch") or {}).get("nuke") or {}).get("requested")]
    if fb:
        warn.append("Final Touch wpalony zamiast węzłów Nuke'a – " + "; ".join(fb))
    return {"success": True, "outputs": out, "contract_errors": validate(out), "written": want or "all",
            "warning": " · ".join(x for x in warn if x), "format": out.get("export_format"), "scope": req.scope,
            "frames": [frames[0], frames[-1]], "source": req.source, "runs": {n: runs[n] for n in sorted(needed)}}


@app.post("/api/export")
@long_job("Eksport mattów")
async def export_mattes(req: ExportRequest = ExportRequest()):
    """Export (SPEC 9): full-frame alpha per object (whole, as in the preview), multi-EXR, outputs.json.
    `objects` empty = every object (+ multi-EXR); otherwise only these mattes – object and group names (a group: its
    whole result / Final Touch / composition, PLAN_GROUP_COMPOSE; `selection` = the selected object / group (+ members), with the
    multi-EXR). Objects in front are not subtracted, so a single export equals that object in a full export.
    `source` / `run` (2026-10-15): mattes from the mask 1+2, the stage-3 / stage-4 result or a chosen version;
    the default "active" is the export of the final results of objects (_export_by_source)."""
    return await _export_by_source(req)


class ObjectExportRequest(BaseModel):
    format: Optional[str] = None     # auto / png / exr; None = project.json export_format
    scope: str = "all"               # all | work_area
    source: str = "active"           # active | core | matanyone | vitmatte | version (ExportRequest)
    run: Optional[str] = None


@app.post("/api/object/{name}/export")
async def export_one(name: str, req: Optional[ObjectExportRequest] = None):
    return await export_mattes(ExportRequest(objects=[name], format=req.format if req else None,
                                             scope=req.scope if req else "all", source=req.source if req else "active",
                                             run=req.run if req else None))


# ------------------------------------------------------------------------------------------------ stage Final Touch
# PLAN_FINAL_TOUCH.md step 1 (2026-10-22): hand corrections of the alpha frame by frame (bitmap brush) over a chosen base
# version; stored as stroke paths in objects/<obj>/final_touch/final_touch.json (engine/final_touch.py)

def _ft_base(name: str, build_core: bool = True) -> Dict[str, Any]:
    """Base of the object's Final Touch: {source, run, chosen, stale, why} – the chosen export source (final_touch.json
    base), else the result of the last computed stage (DEFAULT_BASE_ORDER). run = a version, "core" (mask 1+2) or None.
    A stage result that is no longer current STAYS the base, marked stale (user decision 2026-10-30): the default base
    used to jump silently to the next current stage and the hand corrections landed on another alpha."""
    from engine.final_touch import DEFAULT_BASE_ORDER, load as ft_load
    from engine.stages import stage_run

    def resolve(src, run):   # (run | None, stale, why)
        r, why = _export_source_run(name, src, run, build_core=build_core)
        if r:
            return r, False, ""
        if src in ("matanyone", "videomama", "vitmatte", "ltx"):
            sr, _ok, swhy = stage_run(_objects(), name, src)
            if sr:
                return sr, True, swhy or why or "wynik nieaktualny"
        return None, False, why
    b = ft_load(_objects().dir(name)).get("base") or {}
    if b.get("source"):
        r, stale, why = resolve(b["source"], b.get("run"))
        return {"source": b["source"], "run": r, "chosen": True, "stale": stale,
                "why": "" if r and not stale else f"baza „{EXPORT_SOURCE_LABEL.get(b['source'], b['source'])}”: {why}"}
    for src in DEFAULT_BASE_ORDER:
        r, stale, why = resolve(src, None)
        if r:
            return {"source": src, "run": r, "chosen": False, "stale": stale, "why": why if stale else ""}
    return {"source": None, "run": None, "chosen": False, "stale": False,
            "why": "brak policzonej wersji – najpierw rdzeń SAM 3.1 (etap 1)"}


def _ft_info(name: str) -> Dict[str, Any]:
    from engine.final_touch import corrections_sig, frames_of, load as ft_load
    d = ft_load(_objects().dir(name))
    fin = d.get("finish") or {}
    from engine.ft_nuke import available as nuke_available
    nk_ok, nk_why = nuke_available(fin)
    return {"base": _ft_base(name), "base_choice": d.get("base"), "frames": {str(f): d["frames"][str(f)] for f in frames_of(d)},
            "finish": fin, "shutter_manifest": _pipeline()._mb_shutter(None),
            "shutter_source": getattr(_pipeline(), "shutter_source", "manifest"), "sig": corrections_sig(d),
            "nuke": {"mode": d["nuke_mode"], "available": nk_ok, "why": nk_why}}


@app.get("/api/object/{name}/final_touch")
def get_final_touch(name: str):
    """Final Touch of the object: the base (chosen / default, resolved to a version), the strokes per frame, their hash."""
    if not STATE.get("work_dir"):
        raise HTTPException(status_code=400, detail="Brak otwartego projektu")
    return _ft_info(name)


class FinalTouchBaseRequest(BaseModel):
    source: Optional[str] = None     # an export source (engine/final_touch.BASE_SOURCES); None = default (last stage)
    run: Optional[str] = None        # the version for source "version"


@app.put("/api/object/{name}/final_touch")
@object_edit
def put_final_touch_base(name: str, req: FinalTouchBaseRequest):
    """Choose the base (DECYZJA: any computed version, changeable at any time – the corrections stay, on the new base)."""
    from engine.final_touch import set_base
    _require_stage(name, "final_touch")
    if req.source == "version" and not (req.run and (_objects().dir(name) / "runs" / req.run / "run.json").exists()):
        raise HTTPException(status_code=400, detail=f"brak wersji {req.run or ''}".strip())
    try:
        set_base(_objects().dir(name), req.source, req.run)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return _ft_info(name)


class FinalTouchFinishRequest(BaseModel):
    black: Optional[float] = None    # engine/final_touch.FINISH_DEFAULT / FINISH_RANGE; absent = keep
    white: Optional[float] = None
    gamma: Optional[float] = None
    erode_px: Optional[float] = None   # > 0 erode, < 0 dilate
    blur_px: Optional[float] = None
    mb_strength: Optional[float] = None       # motion blur of the alpha (0 = off), x the shutter's physical blur
    mb_shutter_deg: Optional[float] = None    # absent = keep; set `mb_shutter_manifest` to go back to the manifest
    mb_shutter_manifest: Optional[bool] = None
    mb_measured: Optional[bool] = None        # strength per edge segment measured on the plate (hybrid), else global


def _ft_gpu():
    """GPU worker for the Final Touch motion blur (user request 2026-10-22): `mb_device` auto | gpu | cpu as the
    „Motion blur alfy” palette; one worker kept open for the session (a preview per frame cannot pay a process start
    every time), the device decision cached for 30 s (it asks ComfyUI's queue). None = the CPU.
    Only the first decision is made in the request; a stale one is refreshed in the background while the request uses
    the previous one (measured 2026-11-06: ComfyUI's /queue took 1.3–2.5 s while it computed, paid by the first frame
    after every 30 s pause)."""
    import time as _t
    from engine import align_gpu
    dec = STATE.get("ft_mb_device")
    if not dec:
        dec = _ft_mb_decide()
    elif _t.time() - dec[1] > 30.0 and not STATE.get("ft_mb_refreshing"):
        STATE["ft_mb_refreshing"] = True
        threading.Thread(target=_ft_mb_decide, daemon=True, name="ft-mb-device").start()
    if dec[0] != "gpu":
        return None
    g = STATE.get("ft_gpu")
    if g is None:
        g = STATE["ft_gpu"] = align_gpu.open_aligner()
    return g


def _ft_mb_decide():
    """('gpu' | 'cpu', time) of the Final Touch motion blur (`mb_device`), stored in STATE."""
    import time as _t
    from engine import align_gpu
    from engine.motionblur import mb_device
    try:
        try:
            dec = (mb_device()[0], _t.time())
        except align_gpu.GpuWorkerError:
            dec = ("cpu", _t.time())
        STATE["ft_mb_device"] = dec
        return dec
    finally:
        STATE["ft_mb_refreshing"] = False


def _ft_gpu_error(e: Exception) -> None:
    """The worker failed: drop it (the next call opens a fresh one after the 30 s decision window)."""
    from engine import align_gpu
    g = STATE.pop("ft_gpu", None)
    align_gpu.close_aligner(g)
    STATE["ft_mb_device"] = ("cpu", __import__("time").time())
    logger.warning("Final Touch motion blur: GPU worker failed, CPU for the next 30 s: %s", e)


def _ft_context() -> Optional[Dict[str, Any]]:
    """Plate context of the Final Touch motion blur (engine/final_touch.set_context_provider): gray plate frames of
    the open shot, its shutter, the GPU worker (lazily, `mb_device`); the per-object cache dir is added by
    final_touch.apply."""
    if not STATE.get("work_dir"):
        return None
    pipe = _pipeline()
    return {"gray": pipe._mb_gray(_shot_frames()), "shutter_deg": pipe._mb_shutter(None), "gpu": _ft_gpu,
            "on_gpu_error": _ft_gpu_error}


@app.put("/api/object/{name}/final_touch/finish")
@object_edit
def put_final_touch_finish(name: str, req: FinalTouchFinishRequest):
    """Global finishing of the Final Touch (levels / gamma / erode / blur, user decision 2026-10-22: moved here from the
    ViTMatte zone sliders): applied on the base before the strokes, live in the preview and in the export."""
    from engine.final_touch import set_finish
    _require_stage(name, "final_touch")
    body = {k: v for k, v in req.model_dump().items() if v is not None and k != "mb_shutter_manifest"}
    if req.mb_shutter_manifest:
        body["mb_shutter_deg"] = None
    try:
        set_finish(_objects().dir(name), body)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return _ft_info(name)


class FinalTouchNukeRequest(BaseModel):
    mode: str                        # engine/final_touch.NUKE_MODES: bake | grade | paint


@app.put("/api/object/{name}/final_touch/nuke")
@object_edit
def put_final_touch_nuke(name: str, req: FinalTouchNukeRequest):
    """How the object's Final Touch goes to Nuke in the export's .nk (engine/ft_nuke, 2026-11-16): baked into the
    alpha, the finish as nodes, or the strokes as a RotoPaint + the finish as nodes. The app's alpha never changes."""
    from engine.final_touch import set_nuke_mode
    try:
        set_nuke_mode(_objects().dir(name), req.mode)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return _ft_info(name)


@app.get("/api/object/{name}/final_touch/nk")
def get_final_touch_nk(name: str, part: str):
    """One section of the Final Touch palette as Nuke nodes (its „⇪ Export” button, 2026-11-16): part = grade (Grade →
    Dilate → Blur with the current values) | paint (the strokes as a RotoPaint). Clipboard text (Ctrl+V in the node
    graph connects to the selected node), also written to objects/<o>/final_touch/FT_<part>_<o>.nk."""
    from engine.final_touch import load as ft_load
    from engine.ft_nuke import paste_text
    if not STATE.get("work_dir"):
        raise HTTPException(status_code=400, detail="Brak otwartego projektu")
    od = _objects().dir(name)
    w, h = _plate_size()
    try:
        text, nodes = paste_text(part, ft_load(od), w, h, name)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    path = od / "final_touch" / f"{nodes[0]}.nk"          # FT_grade_<o>.nk / FT_paint_<o>.nk
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, "utf-8", newline="\n")
    return {"text": text, "path": str(path).replace("\\", "/"), "nodes": nodes}


class FinalTouchFrameRequest(BaseModel):
    strokes: List[Dict[str, Any]] = []   # [{mode add|remove|erase, radius_px, hardness, p: [[x, y(, r)], ...]}] plate px


@app.put("/api/object/{name}/final_touch/frames/{frame}")
@object_edit
def put_final_touch_frame(name: str, frame: int, req: FinalTouchFrameRequest):
    """Replace the strokes of one frame (the UI appends a stroke, Ctrl+Z puts the previous list back); [] = none."""
    from engine.final_touch import set_frame
    _require_stage(name, "final_touch")
    if frame not in set(_shot_frames()):
        raise HTTPException(status_code=400, detail=f"klatka {frame} poza ujęciem")
    try:
        set_frame(_objects().dir(name), frame, req.strokes)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return _ft_info(name)


@app.delete("/api/object/{name}/final_touch/frames/{frame}")
@object_edit
def delete_final_touch_frame(name: str, frame: int):
    """Remove the corrections of one frame (🔑✕ / Delete in the stage)."""
    from engine.final_touch import set_frame
    set_frame(_objects().dir(name), frame, [])
    return _ft_info(name)


@app.get("/api/object/{name}/final_touch/layer/{frame}")
def final_touch_layer(name: str, frame: int, c: Optional[str] = None):
    """Overlay of the frame's correction layer C (engine/final_touch.layer) as a BGRA proxy PNG: green where the
    strokes add (C > 0), red where they remove (C < 0), alpha = |C| – what the strokes really do after the eraser and
    the hardness, not their history (user report 2026-10-22). 404 without corrections in this frame."""
    from engine.final_touch import layer, load as ft_load
    d = ft_load(_objects().dir(name))
    strokes = (d.get("frames") or {}).get(str(int(frame))) or []
    if not strokes:
        raise HTTPException(status_code=404, detail="brak korekt w tej klatce")
    w, h = _plate_size()
    cl = layer(strokes, w, h)
    sc = _proxy_scale()
    small = cv2.resize(cl, (max(1, round(w * sc)), max(1, round(h * sc))), interpolation=cv2.INTER_AREA)
    bgra = np.zeros(small.shape + (4,), np.uint8)
    pos, neg = np.clip(small, 0, 1), np.clip(-small, 0, 1)
    bgra[..., 1] = (pos * 255).astype(np.uint8) + (neg * 60).astype(np.uint8)        # G
    bgra[..., 2] = (neg * 255).astype(np.uint8) + (pos * 80).astype(np.uint8)        # R
    bgra[..., 0] = (pos * 120).astype(np.uint8) + (neg * 90).astype(np.uint8)        # B
    bgra[..., 3] = (np.maximum(pos, neg) * 255).astype(np.uint8)   # the palette's opacity slider scales it
    return _png_response(bgra)


_FT_BASE_CACHE = LockedLRU(2)   # the base of a Final Touch frame (+ its quantized copies) – strokes do not change it


def _ft_base_sig(od: Path, b: str, frame: int) -> tuple:
    """Stat signature of every file the base loader reads for `frame` (a recomputed base changes it)."""
    def st(p: Path):
        try:
            x = p.stat(); return (str(p), x.st_mtime_ns, x.st_size)
        except OSError:
            return (str(p), None, None)
    if b == "core":
        from engine.export import _is_group_dir
        if _is_group_dir(od):   # a group entity: its composition = the members' files + the group signature
            from engine.groups import group_sig, member_run, members as group_members_of
            store = _objects()
            sig = [group_sig(store, od.name)]
            for m in group_members_of(store, od.name):
                r = member_run(store, m)
                sig += [_ft_base_sig(store.dir(m), r["run"], frame)] if r["run"] else []
            return tuple(sig)
        return tuple(st(od / sub / f"c_{frame:04d}.png") for sub in ("core_fix", "core"))
    rd = od / "runs" / b
    return (st(rd / "run.json"),) + tuple(st(p) for p in sorted(rd.glob(f"alpha/*/a_{frame:04d}.exr")))


def _ft_base_entry(od: Path, b: str, frame: int, w: int, h: int) -> dict:
    """The cached base of a Final Touch frame (+ its quantized copies / proxies, added by the callers)."""
    from engine.export import resolve_export_format, run_alpha_loader
    fmt = resolve_export_format(_export_format_setting(), int(STATE["manifest"].get("bit_depth", 16)))
    key = (str(od), b, int(frame), w, h, fmt, _proxy_scale(), _ft_base_sig(od, b, frame))
    ent = _FT_BASE_CACHE.get(key)
    if ent is None:
        ent = {"base": run_alpha_loader(od, b, w, h)(frame)}
        _FT_BASE_CACHE.put(key, ent)
    return ent


def _ft_frame_quantized(od: Path, b: str, frame: int, w: int, h: int) -> np.ndarray:
    """What the export writes for source „Final Touch” in `frame` (base + corrections, `_export_quantize`d), full
    resolution – the same pixels as _export_quantize(run_alpha_loader(od, FT_PREFIX + b, w, h)(frame)). The base and
    its quantized copy are cached per frame; a stroke only recomputes its own box (outside it the correction is 0)."""
    from engine.export import run_alpha_loader
    from engine import final_touch as ft
    d = ft.load(od)
    if ft.finish_active(d.get("finish") or {}):   # motion blur / levels / blur act on the whole frame: the plain path
        return _export_quantize(run_alpha_loader(od, FT_PREFIX + b, w, h)(frame))
    strokes = (d.get("frames") or {}).get(str(int(frame))) or []
    ent = _ft_base_entry(od, b, frame, w, h)
    if not strokes:
        if "q0" not in ent:
            ent["q0"] = _export_quantize(ent["base"])
        return ent["q0"]
    if "q1" not in ent:   # corrected frames go through compose's clip(0, 1)
        ent["q1"] = _export_quantize(np.clip(ent["base"], 0.0, 1.0).astype(np.float32))
    c, box = ft.layer_box(strokes, w, h)
    out = ent["q1"].copy()
    if box is not None:
        x0, y0, x1, y1 = box
        out[y0:y1, x0:x1] = _export_quantize(ft.compose(ent["base"][y0:y1, x0:x1], c[y0:y1, x0:x1]))
    return out


def _ft_proxy_size(w: int, h: int):
    s = _proxy_scale()
    return max(1, round(w * s)), max(1, round(h * s))


def _ft_proxy_u8(a: np.ndarray, pw: int, ph: int) -> np.ndarray:
    return _alpha_u8(cv2.resize(a, (pw, ph), interpolation=cv2.INTER_AREA))


def _ft_frame_proxy(od: Path, b: str, frame: int, w: int, h: int, base_only: bool = False) -> np.ndarray:
    """The proxy u8 of `_ft_frame_quantized` (what GET final_touch/frame shows) without a full 4K pass per stroke
    (NEXT_STEPS 7c): the proxies of the base are cached with it, a stroke recomputes only the column strip of its box
    aligned to the INTER_AREA blocks (q plate px -> p proxy px, full height) – the same pixels bit for bit
    (tests/test_final_touch.py::test_proxy_preview_equals_full_resize). base_only = the base without this frame's
    strokes and without the finish (the GPU preview's texture, static/ft_gpu.js)."""
    from fractions import Fraction
    from engine import final_touch as ft
    pw, ph = _ft_proxy_size(w, h)
    d = ft.load(od)
    if not base_only and ft.finish_active(d.get("finish") or {}):   # whole-frame finishing: the plain path
        return _ft_proxy_u8(_ft_frame_quantized(od, b, frame, w, h), pw, ph)
    ent = _ft_base_entry(od, b, frame, w, h)
    if "q1" not in ent:
        ent["q1"] = _export_quantize(np.clip(ent["base"], 0.0, 1.0).astype(np.float32))
    if "p1" not in ent:
        ent["p1"] = _ft_proxy_u8(ent["q1"], pw, ph)
    if base_only:
        return ent["p1"]
    strokes = (d.get("frames") or {}).get(str(int(frame))) or []
    if not strokes:
        if "q0" not in ent:
            ent["q0"] = _export_quantize(ent["base"])
        if "p0" not in ent:
            ent["p0"] = _ft_proxy_u8(ent["q0"], pw, ph)
        return ent["p0"]
    box, c = ft.layer_roi(strokes, w, h)
    if box is None:
        return ent["p1"]
    x0, y0, x1, y1 = box
    fr = Fraction(w, pw)
    q, p = fr.numerator, fr.denominator
    ox0, ox1 = (x0 // q) * p, min(pw, -(-x1 // q) * p)
    ix0, ix1 = ox0 * q // p, (w if ox1 >= pw else ox1 * q // p)
    if 2 * (ox1 - ox0) > pw:   # a wide box: the whole frame is as cheap
        ox0, ox1, ix0, ix1 = 0, pw, 0, w
    strip = ent["q1"][:, ix0:ix1].copy()
    strip[y0:y1, x0 - ix0:x1 - ix0] = _export_quantize(ft.compose(ent["base"][y0:y1, x0:x1], c))
    out = ent["p1"].copy()
    out[:, ox0:ox1] = _ft_proxy_u8(strip, ox1 - ox0, ph)
    return out


def _ft_png(img: np.ndarray):
    """PNG of a Final Touch proxy, fast compression (level 1: the u8 alpha is mostly flat, ~3x faster than the default)."""
    from fastapi.responses import Response
    ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return Response(content=buf.tobytes(), media_type="image/png")


@app.get("/api/object/{name}/final_touch/frame/{frame}")
def final_touch_frame(name: str, frame: int, b: Optional[str] = None, c: Optional[str] = None, base: int = 0):
    """Proxy PNG of base + corrections in `frame` – the alpha the export writes for source „Final Touch” (same loader,
    8-bit rounding like view=alpha). `b` = the resolved base version from GET final_touch (saves resolving it per frame);
    `c` = the corrections hash (cache buster only); base=1 = the base alone (no strokes, no finish) for the GPU preview."""
    from engine.workarea import fmt_intervals, run_coverage, run_frames
    store = _objects()
    od = store.dir(name)
    if b is None:
        b = _ft_base(name)["run"]
    if not b or (b != "core" and not (od / "runs" / b / "run.json").exists()):
        raise HTTPException(status_code=404, detail="Brak bazy Final Touch – najpierw policzony etap (albo wybierz bazę)")
    if b != "core":
        rf = run_frames(od, b)
        if rf is not None and frame not in set(rf):
            raise HTTPException(status_code=404, detail=f"Baza {b} obejmuje {fmt_intervals(run_coverage(od, b))} – klatka {frame} poza nią")
    w, h = _plate_size()
    return _ft_png(_ft_frame_proxy(od, b, frame, w, h, base_only=bool(base)))


@app.post("/api/object/{name}/recompute_dependents")
@long_job("Przelicz zależne: {name}")
async def recompute_dependents(name: str):
    """'Przelicz zależne' (7.3): objects behind `name` marked 'do przeliczenia' are recomputed (core + final)."""
    store = _objects()
    todo = [o["name"] for o in store.list() if name in o["tool"].get("depends_on", []) and o["tool"].get("status") == "do przeliczenia"]
    done = []
    for o in todo:
        await run_object_core(o)
        await finalize_object(o, FinalizeRequest())
        store.update(o, tool={"depends_on": [d for d in store.get(o)["tool"].get("depends_on", []) if d != name]})
        done.append(o)
    return {"success": True, "recomputed": done}


class LibrarySaveRequest(BaseModel):
    object: str
    project: Optional[str] = None


@app.post("/api/library")
def library_save(req: LibrarySaveRequest):
    from engine.library import save_to_library
    store = _objects()
    obj = store.get(req.object)
    thumbs = []
    keys = store.keys(req.object)
    for f in sorted(keys)[:3]:
        m = store.key_mask(req.object, f)
        ys, xs = np.where(m)
        if len(xs):
            img = _load_proxy_display(f)
            s = _proxy_scale()
            x0, y0, x1, y1 = int(xs.min() * s), int(ys.min() * s), int(xs.max() * s) + 1, int(ys.max() * s) + 1
            thumbs.append(img[y0:y1, x0:x1])
    project = req.project or STATE["manifest"].get("project") or STATE["manifest"].get("shot", "PROJECT")
    p = save_to_library(obj, project, thumbs)
    return {"success": True, "path": str(p)}


@app.get("/api/library")
def library_list():
    from engine.library import list_library
    return {"items": list_library()}


class LibraryAddRequest(BaseModel):
    item: str
    name: Optional[str] = None


@app.post("/api/library/add")
def library_add(req: LibraryAddRequest):
    from engine.library import add_from_library
    try:
        obj = add_from_library(_objects(), req.item, req.name)
    except (FileNotFoundError, FileExistsError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"success": True, "object": obj}


class ReviewImportRequest(BaseModel):
    set_entry: Dict[str, Any]
    marks: List[Dict[str, Any]]
    radius_px: float = 6.0


@app.post("/api/object/{name}/import_review")
@object_edit
def import_review(name: str, req: ReviewImportRequest):
    """Strokes from 'Przegląd klatek' (r = remove, g = add) -> user keys (core +/- strokes)."""
    from engine.keys import KeyHistory, apply_strokes
    from engine.review import strokes_from_marks
    store = _objects()
    hist = KeyHistory(store, name)
    saved = []
    for f, strokes in strokes_from_marks(req.set_entry, req.marks, req.radius_px).items():
        cp = store.dir(name) / "core" / f"c_{f:04d}.png"
        base = cv2.imread(str(cp), cv2.IMREAD_GRAYSCALE)
        if base is None:
            continue
        hist.save_key(f, apply_strokes(base > 127, strokes), author="user", kind="brush", strokes=strokes, source="review")
        saved.append(f)
    if saved:
        store.update(name, tool={"final_valid": False, "stale_from": min(saved)})
    return {"success": True, "keys": saved}


QUEUE_STATE: Dict[str, Any] = {"thread": None, "stop": False}


def _queue():
    from engine.queue import JobQueue
    return JobQueue(REPO_DIR / "queue" / "queue.json")


class QueueAddRequest(BaseModel):
    object: str
    manifest_path: Optional[str] = None


@app.post("/api/queue")
def queue_add(req: QueueAddRequest):
    mp = req.manifest_path or STATE.get("manifest_path")
    if not mp:
        raise HTTPException(status_code=400, detail="Brak manifestu")
    return {"success": True, "job": _queue().add(mp, req.object), "report": _queue().report()}


class CleanplateAutoRequest(BaseModel):
    frames: Optional[List[int]] = None     # [first, last] subset (default: whole shot)
    grow_px: int = 40
    max_samples: int = 60


@app.post("/api/project/cleanplate_auto")
@long_job("Clean plate (auto)")
async def cleanplate_auto_build(req: CleanplateAutoRequest = CleanplateAutoRequest()):
    """„Policz z ujęcia (auto)” (docs/PLAN_CLEANPLATE.md): median of the uncovered pixels of the shot (cores of ALL objects
    needed -> 409 with the missing ones), holes by LaMa (Comfy) or OpenCV; registered as plate `cleanplate_auto` in
    project.json (manifest untouched); the stage-0 compare tools and the `clean` zone engine use it."""
    from engine.zones import MissingFront
    frames = _shot_frames()
    if req.frames and len(req.frames) == 2:
        frames = [f for f in frames if req.frames[0] <= f <= req.frames[1]]
    pipe = _pipeline()
    try:
        stats = await asyncio.get_running_loop().run_in_executor(
            None, lambda: pipe.build_auto_cleanplate(frames, req.grow_px, req.max_samples))
    except MissingFront as e:
        raise HTTPException(status_code=409, detail={"detail": "Brak rdzeni obiektów: " + ", ".join(e.missing) +
                                                     " – najpierw „Licz ujęcie” (clean plate liczy się po rdzeniu)",
                                                     "missing_front": e.missing, "queue": e.queue})
    except (RuntimeError, FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=409, detail=str(e))
    proj = STATE.get("shot_project")
    if proj is not None:
        proj.set_plate("cleanplate_auto", stats["pattern"])
        STATE["manifest"] = proj.effective_manifest()
        STATE["project"] = proj.to_dict()
    return {"success": True, **stats}


@app.get("/api/project/cleanplate_auto")
def cleanplate_auto_status():
    """Clean plate state for the zone card: source (projekt / auto / brak), stats of the auto plate when built."""
    if not STATE.get("work_dir"):
        raise HTTPException(status_code=400, detail="Brak otwartego projektu")
    from engine.cleanplate_auto import load_cleanplate
    m = STATE.get("manifest") or {}
    plates = m.get("plates") or {}
    src = "projekt" if (plates.get("cleanplate_align") or plates.get("cleanplate")) else "brak"
    cp = load_cleanplate(Path(STATE["work_dir"]) / "cleanplate_auto")
    out: Dict[str, Any] = {"source": src, "auto": None}
    if cp is not None:
        out["auto"] = {k: v for k, v in cp[2].items() if k != "frames_sampled"}
        if src == "brak":
            out["source"] = "auto"
    return out


@app.post("/api/queue/preset/all")
def queue_preset_all():
    """„Policz wszystko” (plan section 6): every object of the open project without a valid final result, front to back
    (depth_order) – core + „Przelicz finalnie” each (the queue worker does both; unchanged cores come from cache)."""
    mp = STATE.get("manifest_path")
    if not mp:
        raise HTTPException(status_code=400, detail="Brak projektu")
    store = _objects()
    q = _queue()
    added = []
    for o in store.list():
        if o["tool"].get("final_valid") and o["tool"].get("active_run"):
            continue
        added.append(q.add(mp, o["name"], "run+finalize")["id"])
    return {"success": True, "added": added, "objects": [o["name"] for o in store.list() if not (o["tool"].get("final_valid") and o["tool"].get("active_run"))],
            "report": q.report()}


@app.get("/api/queue")
def queue_report():
    r = _queue().report()
    r["running"] = bool(QUEUE_STATE["thread"] and QUEUE_STATE["thread"].is_alive())
    return r


def _queue_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    """One queued object: open its shot (read-only manifest), core + 'Przelicz finalnie' + QA. Keys untouched.
    The pipeline is the UI's (`_pipeline_for`: backlit, gain maps, clean plate, shutter – audit 2026-11-02 #1) and the
    model gate of the UI holds here too (user rule 2026-10-16: a stage without its model is unavailable)."""
    from engine.ingest import ProjectCreator
    from engine.stage_models import model_gate
    g = model_gate(load_config()).get("core")
    if g:
        raise RuntimeError(g["why"])
    data = ProjectCreator().init_project_from_manifest(job["manifest_path"])
    proj = data["shot_project"]
    m = proj.effective_manifest()
    frames = list(range(int(m["first"]), int(m["last"]) + 1))
    _held_ready(proj)
    pipe = _pipeline_for(proj, None)
    pipe.run_core(job["object"], frames)
    _, rep, run_dir = pipe.finalize(job["object"], frames)
    qa = json.loads((run_dir / "qa.json").read_text(encoding="utf-8"))
    flagged = sorted(int(f) for f, c in qa["colours"].items() if c != "green")
    return {"run": run_dir.name, "qa_status": "ok" if qa["gate_ok"] else "flags", "first_flag": flagged[0] if flagged else None}


@app.post("/api/queue/run")
def queue_run():
    import threading
    if QUEUE_STATE["thread"] and QUEUE_STATE["thread"].is_alive():
        return {"success": True, "already_running": True}
    try:
        jid = JOBS.try_start("queue", "Kolejka na noc", "*")
    except JobBusy as e:
        raise HTTPException(status_code=409, detail=str(e))
    QUEUE_STATE["stop"] = False

    def run():
        JOBS.bind(jid)
        try:
            _queue().run(_queue_worker, lambda: QUEUE_STATE["stop"] or JOBS.cancelled())
            JOBS.finish(jid, "cancelled" if JOBS.cancelled() else "done")
        except Exception as e:
            JOBS.finish(jid, "cancelled" if isinstance(e, JobCancelled) else "error", str(e))
    t = threading.Thread(target=run, daemon=True)
    QUEUE_STATE["thread"] = t
    t.start()
    return {"success": True, "eta_s": _queue().eta_s()}


class IntervalEngineRequest(BaseModel):
    frame: int
    engine: str   # sam3 | points


@app.put("/api/object/{name}/interval_engine")
@object_edit
def set_interval_engine(name: str, req: IntervalEngineRequest):
    """Propagation engine of the key interval containing `frame` (7.2 pkt 7): SAM 3.1 or CoTracker3 points."""
    if req.engine not in ("sam3", "points"):
        raise HTTPException(status_code=400, detail="silnik: sam3 | points")
    store = _objects()
    ks = sorted(store.keys(name))
    if not ks:
        raise HTTPException(status_code=400, detail="Brak kluczy")
    before = [k for k in ks if k <= req.frame]
    after = [k for k in ks if k > req.frame]
    a = before[-1] if before else None
    b = after[0] if after else None
    if a is not None and a == req.frame and after:
        b = after[0]
    iname = f"{'start' if a is None else a}-{'end' if b is None else b}"
    eng = dict(store.get(name)["tool"].get("interval_engines", {}))
    eng[iname] = req.engine
    store.update(name, tool={"interval_engines": eng, "final_valid": False})
    return {"success": True, "interval": iname, "engines": eng}


# ---- Groups (PLAN_GROUP_COMPOSE, 2026-10-29) -> api/groups.py (audit 2026-11-02 step 8); included here so the route order is unchanged
from api.groups import make as _make_groups
_r, _x = _make_groups(_alpha_u8=lambda *a, **k: _alpha_u8(*a, **k), _objects=lambda *a, **k: _objects(*a, **k), _plate_size=lambda *a, **k: _plate_size(*a, **k), _png_response=lambda *a, **k: _png_response(*a, **k), _proxy_scale=lambda *a, **k: _proxy_scale(*a, **k), _run_edge_engine=lambda *a, **k: _run_edge_engine(*a, **k), when_idle=lambda *a, **k: when_idle(*a, **k))
app.include_router(_r)
_group_payload = _x["_group_payload"]
_mask_info = _x["_mask_info"]
del _r, _x


@app.get("/api/objects")
def list_objects():
    """Objects in depth order; `has` = results on disk (core / final alpha of the active version) – the UI shows the masks
    of the OTHER computed objects as extra overlay layers."""
    store = _objects()
    out = []
    for o in store.list():
        od = store.dir(o["name"])
        run = (o.get("tool") or {}).get("active_run")
        o = dict(o)
        o["has"] = {"core": (od / "core" / "core.json").exists(),
                    "final": bool(run) and (od / "runs" / run / "run.json").exists()}
        if not o.get("group") and o.get("kind") != "group":   # an object outside a group: its own mask (2026-11-15)
            try:
                o["mask_info"] = _mask_info(store, o["name"])
            except Exception:  # noqa: BLE001 – a broken object must not hide the list
                o["mask_info"] = None
        out.append(o)
    # group entities (PLAN_GROUP_COMPOSE): listed too – selecting one opens its stages (3 / 4 / 5 / 7, band, Final
    # Touch) like an object; `group` = the palette payload (members, „Do grupy z:”, seam, whole results)
    from engine.groups import list_groups
    groups = []
    for g in list_groups(store):
        info = _group_payload(g["name"])
        run = (g.get("tool") or {}).get("active_run")
        groups.append(info)
        out.append({**g, "depth_order": info["depth_order"] if info["depth_order"] is not None else len(out),
                    "group": None, "group_info": info,
                    "has": {"core": any(m["on"] for m in info["members"]) and all(m["run"] for m in info["members"] if m["on"]),
                            "final": bool(run) and (store.dir(g["name"]) / "runs" / run / "run.json").exists()}})
    out.sort(key=lambda o: (o.get("depth_order", 0), o.get("kind") != "group"))   # a group above its members
    return {"objects": out, "groups": groups}


class ObjectsOrderRequest(BaseModel):
    names: List[str]          # all objects, front (closest to the camera) first


@app.put("/api/objects/order")
@when_idle("Zmiana kolejności obiektów")
def set_objects_order(req: ObjectsOrderRequest):
    """Depth order by drag & drop (spec 6 pkt 2, Z3): depth_order = index, atomically, no gaps / duplicates. Objects
    whose set of objects in front changed and that have a final result -> 'do przeliczenia' (their mattes subtract a
    different set of front objects). A group stands at its front-most member (engine/groups.group_depth)."""
    store = _objects()
    objs = store.list()
    names = [o["name"] for o in objs]
    if len(set(req.names)) != len(req.names) or sorted(req.names) != sorted(names):
        raise HTTPException(status_code=400, detail=f"Kolejność musi zawierać dokładnie wszystkie obiekty bez powtórzeń: {', '.join(names)}")
    pos = {n: i for i, n in enumerate(req.names)}
    old_front = {o["name"]: {x["name"] for x in objs if x.get("depth_order", 0) < o.get("depth_order", 0)} for o in objs}
    changed = []
    for o in objs:
        n = o["name"]
        new_front = set(req.names[:pos[n]])
        upd: Dict[str, Any] = {}
        tool: Dict[str, Any] = {}
        if new_front != old_front[n] and o["tool"].get("active_run"):
            tool = {"status": "do przeliczenia", "final_valid": False}
            changed.append(n)
        if o.get("depth_order") != pos[n] or tool:
            store.update(n, depth_order=pos[n], tool=tool, **upd)
    return {"success": True, "objects": store.list(), "to_recompute": changed}


@app.post("/api/object")
def create_object(req: ObjectCreateRequest):
    try:
        obj = _objects().create(req.name, req.prompts, req.depth_order, req.flags)
    except (ValueError, FileExistsError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"success": True, "object": obj}


def _export_files(work: Path, name: str) -> List[Path]:
    """Exported files of an object from outputs.json (matte / core sequences of `name` and of `<name>_full`); the
    multichannel file of all objects (`mattes_all`) is not one of them."""
    import re as _re
    from engine.outputs import load_outputs
    outs = load_outputs(work)
    files: List[Path] = []
    for e in outs.get("objects", []):
        if e.get("name") not in (name, f"{name}_full"):
            continue
        for key in ("matte", "core"):
            pat = e.get(key)
            if not pat:
                continue
            pp = Path(pat)
            rx = _re.compile("^" + _re.sub(r"#+", lambda m: r"\d{%d,}" % len(m.group(0)), _re.escape(pp.name).replace(r"\#", "#")) + "$")
            if pp.parent.is_dir():
                files += sorted(f for f in pp.parent.iterdir() if f.is_file() and rx.match(f.name))
    return list(dict.fromkeys(files))


def _size_info(files: List[Path]) -> Dict[str, Any]:
    total = 0
    for f in files:
        try:
            total += f.stat().st_size
        except OSError:
            pass
    return {"files": len(files), "mb": round(total / 2**20, 1)}


@app.get("/api/object/{name}/delete_info")
def object_delete_info(name: str):
    """What deleting the object removes for good (for the confirmation dialog): its folder and, optionally, its
    exported masks (outputs.json)."""
    store = _objects()
    try:
        store.get(name)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    od = store.dir(name)
    folder = [f for f in od.rglob("*") if f.is_file()]
    exports = _export_files(Path(STATE["work_dir"]), name)
    return {"name": name, "folder": {**_size_info(folder), "path": str(od)},
            "exports": {**_size_info(exports), "dirs": sorted({str(f.parent) for f in exports})},
            "parts": [], "group": store.get(name).get("group")}


class RenameObjectRequest(BaseModel):
    new_name: str


@app.put("/api/object/{name}/rename")
@when_idle("Zmiana nazwy obiektu")
def rename_object(name: str, req: RenameObjectRequest):
    """Rename an object: folder objects/<name> -> objects/<new_name> and every exact reference (parts, holdouts,
    groups). Only when nothing is being computed. Exported masks keep their old file names."""
    new = req.new_name.strip()
    if new == name:
        return {"success": True, "name": name, "files": 0}
    store = _objects()
    try:
        n = store.rename(name, new)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except FileExistsError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"success": True, "name": new, "files": n}


@app.delete("/api/object/{name}")
@object_edit
def delete_object(name: str, exports: int = 0):
    """Delete an object: its folder is deleted from disk for good (user decision 2026-11-13: no project trash), entry
    removed from outputs.json, objects behind it that used it as a front object get 'do przeliczenia'. exports=1: its
    exported masks (outputs.json) are deleted for good too; without it the exported files on disk stay."""
    from engine import deletion as DEL
    from engine.export import mark_dependents
    from engine.outputs import load_outputs, update_outputs
    store = _objects()
    try:
        store.get(name)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    work = Path(STATE["work_dir"])
    exp_files = _export_files(work, name) if exports else []
    marked = mark_dependents(store, name)
    freed = store.remove(name)
    exp_freed = 0
    if exp_files:
        exp_freed = DEL.remove(*exp_files)
        for d in {f.parent for f in exp_files}:
            try:
                d.rmdir()          # only when empty
            except OSError:
                pass
    outs = load_outputs(work)
    drop = {name, f"{name}_full"} if exports else {name}
    if any(e.get("name") in drop for e in outs.get("objects", [])):
        update_outputs(work, "objects", [e for e in outs["objects"] if e.get("name") not in drop])
    return {"success": True, "freed_bytes": freed + exp_freed, "marked_for_recompute": marked,
            "exports_deleted": len(exp_files), "exports_freed_bytes": exp_freed}


@app.post("/api/object/{name}/detect")
@long_job("Wykryj: {name}", quiet=True)
def detect_object(name: str, req: ObjectDetectRequest):
    """Instance choice (SPEC 5.2 pkt 0): SAM3_Detect on the letterboxed proxy, candidates stored as PNG."""
    from engine.crop import choose_instance
    _require_plates_ok()
    store = _objects()
    obj = store.get(name)
    prompt = req.prompt or (obj.get("detect", {}).get("prompts") or [None])[0]
    s = _proxy_scale()
    try:
        cands = choose_instance(_sam3_runner(), _load_proxy_display(req.frame, _picture_plate(name, "core")), prompt=prompt,
                                positive=[(x * s, y * s) for x, y in req.positive] or None,
                                negative=[(x * s, y * s) for x, y in req.negative] or None)
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    cdir = store.dir(name) / "candidates"
    if cdir.exists():
        for p in cdir.glob("c_*.png"):
            p.unlink()
    cdir.mkdir(parents=True, exist_ok=True)
    boxes = []
    for i, m in enumerate(cands):
        cv2.imwrite(str(cdir / f"c_{i:02d}.png"), ((m > 0.5) * 255).astype(np.uint8))
        ys, xs = np.where(m > 0.5)
        boxes.append([float(xs.min() / s), float(ys.min() / s), float((xs.max() + 1) / s), float((ys.max() + 1) / s)])
    store.update(name, tool={"candidates_frame": req.frame})
    return {"success": True, "frame": req.frame, "candidates": boxes,
            "auto_choice": 0 if len(cands) == 1 else None}


@app.get("/api/object/{name}/candidate/{index}")
def candidate_thumbnail(name: str, index: int, side: int = 160):
    """Z10: thumbnail of SAM 3.1 candidate `index` – the proxy crop of its bbox with the mask as alpha (BGRA PNG, longer
    side <= `side` px) for the candidate list of stage 1."""
    store = _objects()
    obj = store.get(name)
    m = cv2.imread(str(store.dir(name) / "candidates" / f"c_{int(index):02d}.png"), cv2.IMREAD_GRAYSCALE)
    f = obj["tool"].get("candidates_frame")
    if m is None or f is None:
        raise HTTPException(status_code=404, detail="Brak kandydata – najpierw „Wykryj kandydatów”")
    img = (_load_proxy_display(int(f)) * 255).astype(np.uint8)
    if m.shape != img.shape[:2]:
        m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    ys, xs = np.where(m > 127)
    if not len(xs):
        raise HTTPException(status_code=404, detail="Pusta maska kandydata")
    pad = 8
    x0, x1 = max(0, int(xs.min()) - pad), min(img.shape[1], int(xs.max()) + 1 + pad)
    y0, y1 = max(0, int(ys.min()) - pad), min(img.shape[0], int(ys.max()) + 1 + pad)
    crop = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2BGRA)
    crop[..., 3] = np.where(m[y0:y1, x0:x1] > 127, 255, 70).astype(np.uint8)   # the rest of the crop dimmed, not hidden
    side = max(16, min(512, int(side)))
    sc = min(1.0, side / max(crop.shape[0], crop.shape[1]))
    if sc < 1.0:
        crop = cv2.resize(crop, (max(1, round(crop.shape[1] * sc)), max(1, round(crop.shape[0] * sc))), interpolation=cv2.INTER_AREA)
    return _png_response(np.ascontiguousarray(crop))


@app.post("/api/object/{name}/choose")
@object_edit
def choose_object_instance(name: str, req: ObjectChooseRequest):
    """Chosen candidate -> automatic key (author=auto) at full plate resolution."""
    store = _objects()
    p = store.dir(name) / "candidates" / f"c_{req.candidate:02d}.png"
    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise HTTPException(status_code=404, detail="Brak kandydata – najpierw wykryj obiekt")
    w, h = _plate_size()
    full = cv2.resize(m.astype(np.float32) / 255.0, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
    key = store.save_key(name, req.frame, full, author="auto", kind="mask")
    store.update(name, tool={"start_frame": req.frame, "status": "wybrano instancję"})
    return {"success": True, "key": key}


@app.post("/api/object/{name}/crops")
@long_job("Kadrowanie: {name}")
async def compute_crops(name: str):
    return await asyncio.get_running_loop().run_in_executor(None, lambda: _compute_crops(name))


def _compute_crops(name: str) -> Dict[str, Any]:
    """Crop segments of the object from its keys (stage Kadruj; automatic in „Przelicz nieaktualne”)."""
    from engine.crop import run_crop_engine, save_crops
    _require_plates_ok()
    store = _objects()
    obj = store.get(name)
    keys = store.keys(name)
    start = store.start_frame(name, keys)   # a stale start key (deleted) -> the nearest existing key
    if start is None:
        raise HTTPException(status_code=400, detail="Najpierw wybierz instancję obiektu (klucz startowy)")
    manifest = STATE["manifest"]
    frames = list(range(int(manifest.get("first", 1)), int(manifest.get("last", 1)) + 1))
    span = _life_span(name)
    if span:   # bug 2026-11-30: crops only where the object lives (not the whole shot)
        frames = [f for f in frames if span[0] <= f <= span[1]]
        keys = {f: k for f, k in keys.items() if span[0] <= f <= span[1]}
        if not keys:
            raise HTTPException(status_code=400, detail=f"Brak klucza w zakresie życia obiektu F{span[0]}–{span[1]}")
        if start not in keys:
            start = min(keys, key=lambda f: (abs(f - start), f))
    w, h = _plate_size()
    s = _proxy_scale()
    to_proxy = lambda m: cv2.resize(m.astype(np.float32), (max(1, round(w * s)), max(1, round(h * s))),
                                    interpolation=cv2.INTER_AREA)
    key_masks = {f: to_proxy(store.key_mask(name, f)) > 0.5 for f, k in keys.items() if k.get("author") == "user"}
    defaults = load_defaults()
    pic = _picture_plate(name, "core")
    try:
        res = run_crop_engine(
            _sam3_runner(), lambda f: _load_proxy_display(f, pic), frames, start, to_proxy(store.key_mask(name, start)), s, w, h,
            cfg=defaults.get("crop", {}), thin_parts="thin_parts" in obj.get("flags", []),
            key_masks_proxy=key_masks, for_ltx=obj.get("edge_mode") == "ltx")
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    save_crops(store.dir(name) / "crops.json", res.segments,
               {"flags": {str(k): v for k, v in res.flags.items()},
                "bboxes": {str(k): v for k, v in res.bboxes.items()}})
    store.update(name, tool={"status": "kadrowanie gotowe"})
    return {"success": True, "segments": [x.to_dict() for x in res.segments],
            "flags": {str(k): v for k, v in res.flags.items()}}


@app.get("/api/object/{name}/crops")
def get_crops(name: str):
    p = _objects().dir(name) / "crops.json"
    if not p.exists():
        return {"exists": False}
    return {"exists": True, **json.loads(p.read_text(encoding="utf-8"))}


@app.put("/api/object/{name}/crops/{seg_id}")
@object_edit
def override_crop(name: str, seg_id: str, req: CropOverrideRequest):
    """Manual frame of a segment (SPEC 5.2 pkt 8): stored with manual=true, snapped square, padding recomputed."""
    from engine.crop import load_crops, save_crops, square_crop
    p = _objects().dir(name) / "crops.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Brak crops.json")
    data = json.loads(p.read_text(encoding="utf-8"))
    segs = load_crops(p)
    w, h = _plate_size()
    x, y, side = req.crop[0], req.crop[1], req.crop[2]
    for sgm in segs:
        if sgm.seg_id == seg_id:
            crop, pad = square_crop(x + side / 2, y + side / 2, side, w, h, pad_ratio=1.0, margin=0.0, snap=16)
            sgm.crop, sgm.pad, sgm.manual = crop, pad, True
            sgm.scale_to_1008 = round(1008 / crop[2], 4)
            break
    else:
        raise HTTPException(status_code=404, detail=f"Brak odcinka {seg_id}")
    save_crops(p, segs, {k: v for k, v in data.items() if k not in ("schema", "segments")})
    return {"success": True, "segments": [s.to_dict() for s in segs]}


# Mount static assets
# deflicker: measurement -> automatic settings -> 1024 px preview (docs/PLAN_DEFLICKER_AUTO.md); routes built with this namespace
from api_deflicker import make_router as _make_deflicker_router   # noqa: E402
app.include_router(_make_deflicker_router(globals()))

# MergeMatte (Final Touch palette, PLAN_FINAL_TOUCH.md §11): settings + region preview of the Nuke group's port
from engine.merge_matte_api import make_router as _make_mm_router   # noqa: E402
app.include_router(_make_mm_router(objects=lambda: _objects(), require_stage=lambda n, s: _require_stage(n, s),
                                   ft_base=lambda n: _ft_base(n), ft_alpha=lambda *a: _ft_frame_quantized(*a),
                                   plate_size=lambda: _plate_size(), display_u8=lambda p, f: _full_display_u8(p, f),
                                   has_project=lambda: bool(STATE.get("work_dir")), project_curve=lambda: _project_curve(),
                                   job=long_job,   # progress in % (rounds of the knob search, not frames); JOBS.check = „Przerwij”
                                   progress=lambda d, t: (JOBS.check(), JOBS.update(done=round(100 * d / max(1, t)), total=100, unit="pct"))))

# Plate colour profile (stage 0, 2026-11-03): project.json color_profile -> the log curve MergeMatte / the .nk export default to
from api.color_profile import make as _make_color_profile   # noqa: E402
_r, _x = _make_color_profile(STATE=STATE)
app.include_router(_r)
_color_profile_curve = _x["_project_curve"]

# EV + gamma of the picture shown and given to the models (user 2026-12-21): engine/exposure.py
from api.exposure import make as _make_exposure   # noqa: E402
_r, _x = _make_exposure(STATE=STATE, when_idle=when_idle, refresh_manifest=lambda: _refresh_manifest_view(),
                        objects=lambda: _objects())
app.include_router(_r)
del _r, _x

# held frames of the shot (stop motion, user 2026-12-26): engine/held.py
from api.held import make as _make_held   # noqa: E402
_r, _x = _make_held(STATE=STATE)
app.include_router(_r)
del _r, _x

# „Rdzeń z” / „Krawędź z”: beauty or backlit per object and phase (user 2026-12-21): engine/picture.py
from api.picture import make as _make_picture   # noqa: E402
_r, _x = _make_picture(STATE=STATE, object_edit=object_edit, objects=lambda: _objects(), plate_size=lambda: _plate_size())
app.include_router(_r)
del _r, _x

# Stage Roto (user 2026-12-27, docs/PLAN_ROTO_KRZYWE.md): engine/roto.py
from api.roto import make as _make_roto   # noqa: E402
_r, _x = _make_roto(STATE=STATE, long_job=lambda *a, **k: long_job(*a, **k), object_edit=object_edit, objects=lambda: _objects(),
                    shot_frames=lambda: _shot_frames(), plate_size=lambda: _plate_size(), proxy_scale=lambda: _proxy_scale(),
                    require_stage=lambda *a: _require_stage(*a), pose=lambda: _roto_pose())
app.include_router(_r)
del _r, _x


def _roto_pose():
    """„Podziel na części ciała” of stage Roto: (frame -> the beauty as the models see it, (picture, matte) -> joints)."""
    from engine import sapiens2
    run = sapiens2.pose_runner()                      # RuntimeError with the Doctor's item when it cannot run
    if not sapiens2.pose_cached():
        raise RuntimeError(f"Brak wag {sapiens2.POSE_LABEL} – Doktor → „{run.doctor_item}”")
    pipe = _pipeline()
    pipe.release_comfy_gpu("sapiens2-pose")
    return (lambda f: np.clip(np.asarray(pipe.loader.frame(f), np.float32), 0, 1)), run.joints


# GPU memory forecast before a stage (2026-11-06, engine/vram_forecast.py): VideoMaMa run / frame preview vs the card
from api.vram import make as _make_vram   # noqa: E402
_r, _x = _make_vram(objects=lambda: _objects(), pipeline=lambda: _pipeline(), work_frames=lambda: _work_frames(),
                    shot_frames=lambda: _shot_frames(),
                    comfy_client=lambda: _comfy_client())
app.include_router(_r)
del _r, _x

# Plate cleaning – the „Czyszczenie” mode (MVP 2026-11-06, engine/cleanup.py): remove objects, fill from the clear plate / LaMa
from api.cleanup import make as _make_cleanup   # noqa: E402
_r, _x = _make_cleanup(STATE=STATE, objects=lambda: _objects(), plate_size=lambda: _plate_size(),
                       work_frames=lambda: _work_frames(), proxy_scale=lambda: _proxy_scale(),
                       comfy_client=lambda: _comfy_client(),
                       long_job=lambda *a, **k: long_job(*a, **k), refresh_manifest=lambda: _refresh_manifest_view())
app.include_router(_r)
_cleanup_exports = _x   # the MVP's plate / alpha / fill-source helpers, shared with Cleanup 3D below
del _r, _x

# The band of Cleanup step C1 „Inpaint” (2026-11-11, engine/inpaint_band.py): the editor's points, preview lines
from api.inpaint_band import make as _make_inpaint_band   # noqa: E402
_r, _x = _make_inpaint_band(STATE=STATE, plate_size=lambda: _plate_size(), cleanup=_cleanup_exports,
                            long_job=lambda *a, **k: long_job(*a, **k))
app.include_router(_r)
del _r, _x

# Cleanup 3D (docs/PLAN_CLEANUP_3D.md, 2026-11-09): camera solve, cards, keys per card, key regeneration, projection
from api.cleanup3d import make as _make_cleanup3d   # noqa: E402
_r, _x = _make_cleanup3d(STATE=STATE, objects=lambda: _objects(), plate_size=lambda: _plate_size(),
                         work_frames=lambda: _work_frames(), proxy_scale=lambda: _proxy_scale(),
                         comfy_client=lambda: _comfy_client(),
                         long_job=lambda *a, **k: long_job(*a, **k), refresh_manifest=lambda: _refresh_manifest_view(),
                         cleanup=_cleanup_exports)
app.include_router(_r)
del _r, _x

# Shutter angle measured on the plate (2026-11-08, engine/shutter.py): project.json `shutter` > manifest > 180
from api.shutter import make as _make_shutter   # noqa: E402
_r, _x = _make_shutter(STATE=STATE, pipeline=lambda: _pipeline(), shot_frames=lambda: _shot_frames(),
                       long_job=lambda *a, **k: long_job(*a, **k))
app.include_router(_r)
del _r, _x

# Other programs on the GPU (2026-12-14, engine/gpu_users.py): the progress window and the Doctor
from api.gpu_users import make as _make_gpu_users   # noqa: E402
_r, _x = _make_gpu_users(users=None)
app.include_router(_r)
del _r, _x

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return FileResponse(STATIC_DIR / "favicon.svg", media_type="image/svg+xml")


@app.get("/")
def serve_index():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return HTMLResponse("<h1>MatteDesk</h1><p>Frontend static files loading...</p>")


# ---- Plate QA + fix (stage 0, Z26) -> api/plate_qa.py (audit 2026-11-02 step 8); included here so the route order is unchanged
from api.plate_qa import make as _make_plate_qa
_r, _x = _make_plate_qa(STATE=STATE, _objects=lambda *a, **k: _objects(*a, **k), _shot_frames=lambda *a, **k: _shot_frames(*a, **k), long_job=lambda *a, **k: long_job(*a, **k))
app.include_router(_r)
_plate_gate = _x["_plate_gate"]
_require_plates_ok = _x["_require_plates_ok"]
del _r, _x


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8765)


