# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""engine/final_touch.py - stage Final Touch (PLAN_FINAL_TOUCH.md, step 1): hand corrections of the alpha, frame by
frame, before the export – a bitmap brush over a chosen computed version (the base), no tracking yet.

Storage: `<obj dir>/final_touch/final_touch.json` (never the shot manifest):
  {"base": {"source": "matanyone", "run": null}, "finish": {...}, "frames": {"12": [stroke, ...]}, "updated": <time>}
  finish (user decision 2026-10-22, moved here from the ViTMatte zone sliders) = global finishing applied AFTER the
  strokes (user decision, later that day: the blur / erode also shape the edges of the painted corrections): black /
  white levels, gamma, erode_px (negative = dilate; grey morphology, soft edges stay soft), blur_px (Gaussian). All at
  their defaults = base + strokes bit for bit.
  base.source = an export source (core | matanyone | videomama | vitmatte | ltx | active | version; run = the version for
  "version"); None = the default (the result of the last computed stage, like the export source).
  stroke = {"mode": "add" | "remove" | "erase", "radius_px": r, "hardness": 0..1, "opacity": 0..1 (absent = 1),
            "p": [[x, y] | [x, y, r], ...]} in plate
  pixels – strokes are kept as PATHS (plan §3: re-rasterised at any resolution, later tracked), the raster is computed.
Correction layer C in [-1, 1] per frame (strokes in order, opacity m = the soft brush mask):
  add: C += m (1 - C) (towards +1) · remove: C -= m (1 + C) (towards -1) · erase: C *= 1 - m (back to the base)
Result: a = finish(base + C (1 - base) where C > 0, base (1 + C) where C < 0) – untouched pixels keep the base exactly
(before the finish).
Export / preview: the version token `ft:<base run>` (FT_PREFIX) – engine/export.run_alpha_loader applies the layer.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import cv2
import numpy as np

FT_DIR = "final_touch"
FT_PREFIX = "ft:"          # export version token: "ft:v012" = version v012 + the corrections, "ft:core" = mask 1+2 + them
MODES = ("add", "remove", "erase")
BASE_SOURCES = ("core", "matanyone", "videomama", "vitmatte", "ltx", "active", "version")
# default base = the result of the last computed stage (same order as the UI's default export source)
DEFAULT_BASE_ORDER = ("ltx", "vitmatte", "videomama", "matanyone", "active", "core")
HARDNESS_DEFAULT = 0.6
FINISH_DEFAULT = {"black": 0.0, "white": 1.0, "gamma": 1.0, "erode_px": 0.0, "blur_px": 0.0,
                  # motion blur of the alpha (user decision 2026-10-22: the last finishing step, after the erode, before
                  # the blur): strength x the physical blur of the shutter; shutter None = the manifest's; measured = the
                  # hybrid (strength per edge segment from the plate, engine/mb_map.py), else one strength everywhere
                  "mb_strength": 0.0, "mb_shutter_deg": None, "mb_measured": True}
FINISH_RANGE = {"black": (0.0, 0.9), "white": (0.1, 1.0), "gamma": (0.2, 5.0), "erode_px": (-50.0, 50.0), "blur_px": (0.0, 50.0),
                "mb_strength": (0.0, 10.0), "mb_shutter_deg": (0.0, 720.0)}
FINISH_FLAGS = ("mb_measured",)
# how the corrections go to Nuke in the export's .nk (engine/ft_nuke.py, user decision 2026-11-16): baked into the
# alpha, the finish as nodes (strokes baked), or the strokes as a RotoPaint + the finish as nodes
NUKE_MODES = ("bake", "grade", "paint")
# plate context of the motion blur (gray frames, the shot's shutter), given by the app (set_context_provider) – the
# alpha loaders of the export / preview have no plate of their own; None = the motion blur is skipped
_CONTEXT_PROVIDER: Optional[Callable[[], Optional[Dict[str, Any]]]] = None


def set_context_provider(fn: Optional[Callable[[], Optional[Dict[str, Any]]]]) -> None:
    """`fn()` -> {"gray": f -> uint8 gray | None, "shutter_deg": float, "gpu": worker | callable -> worker | None}
    or None. The worker (engine/align_gpu) may be given lazily; a GpuWorkerError falls back to the CPU."""
    global _CONTEXT_PROVIDER
    _CONTEXT_PROVIDER = fn


def context() -> Optional[Dict[str, Any]]:
    try:
        return _CONTEXT_PROVIDER() if _CONTEXT_PROVIDER else None
    except Exception:
        return None


def ft_path(obj_dir: Path) -> Path:
    return Path(obj_dir) / FT_DIR / "final_touch.json"


def load(obj_dir: Path) -> Dict[str, Any]:
    """The corrections as they act. Held frames (engine/held.py): every copy of a picture carries the strokes of the copy
    corrected last; `held` = the groups. What is on disk = `stored` (the only thing to be saved)."""
    d = stored(obj_dir)
    from engine.held import object_pictures
    P = object_pictures(obj_dir)
    d["held"] = P.groups
    if P and d["frames"]:
        t = d.get("times") or {}
        when = {int(f): t.get(f) for f in d["frames"]}
        d["frames"] = {str(f): d["frames"][str(P.source(k, keyed=when))] for k in when for f in P.frames_with(k)}
        d["frames"] = {f: s for f, s in d["frames"].items() if s}
    return d


def stored(obj_dir: Path) -> Dict[str, Any]:
    try:
        d = json.loads(ft_path(obj_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        d = {}
    d.setdefault("base", {"source": None, "run": None})
    d.setdefault("frames", {})
    d["finish"] = {**FINISH_DEFAULT, **{k: v for k, v in (d.get("finish") or {}).items() if k in FINISH_DEFAULT}}
    d["finish"]["mb_measured"] = bool(d["finish"].get("mb_measured", True))
    if d.get("nuke_mode") not in NUKE_MODES:
        d["nuke_mode"] = "bake"
    return d


def save(obj_dir: Path, d: Dict[str, Any]) -> Dict[str, Any]:
    p = ft_path(obj_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    d["updated"] = time.time()
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)
    return d


def clean_stroke(s: Dict[str, Any]) -> Dict[str, Any]:
    """Validated copy of a stroke (ValueError on a bad one)."""
    mode = s.get("mode")
    if mode not in MODES:
        raise ValueError(f"mode: {' | '.join(MODES)}")
    pts = s.get("p") or []
    if not pts or any(len(q) < 2 for q in pts):
        raise ValueError("p: [[x, y] | [x, y, r], ...] – co najmniej jeden punkt")
    r = float(s.get("radius_px") or 8)
    h = float(s.get("hardness", HARDNESS_DEFAULT))
    op = max(0.0, min(1.0, float(s.get("opacity", 1.0))))   # brush opacity (user request 2026-12-06): the whole stroke's strength
    return {"mode": mode, "radius_px": max(0.5, min(2000.0, r)), "hardness": max(0.0, min(1.0, h)),
            **({"opacity": round(op, 3)} if op < 1.0 else {}),   # absent = 1: old strokes and their signatures unchanged
            "p": [[round(float(c), 2) for c in q[:3]] for q in pts]}


def set_frame(obj_dir: Path, f: int, strokes: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Replace the strokes of frame f (an empty list removes the frame's corrections)."""
    from engine.held import object_pictures
    d = stored(obj_dir)
    cl = [clean_stroke(s) for s in strokes]
    f, t = int(f), d.setdefault("times", {})
    # held frames: the other copies keep what they had on disk, but this newer list acts – an empty one too
    others = [x for x in object_pictures(obj_dir).frames_with(f) if x != f and d["frames"].get(str(x))]
    if cl or others:
        d["frames"][str(f)] = cl
        # always later than the other corrections: the Windows clock stands still for ~15 ms
        t[str(f)] = f"{max([time.time()] + [float(x) + 1e-5 for x in t.values()]):.6f}"
    else:
        d["frames"].pop(str(f), None)
        t.pop(str(f), None)
    save(obj_dir, d)
    return load(obj_dir)


def set_base(obj_dir: Path, source: Optional[str], run: Optional[str] = None) -> Dict[str, Any]:
    if source is not None and source not in BASE_SOURCES:
        raise ValueError(f"source: {' | '.join(BASE_SOURCES)}")
    d = stored(obj_dir)
    d["base"] = {"source": source, "run": run if source == "version" else None}
    return save(obj_dir, d)


def set_nuke_mode(obj_dir: Path, mode: str) -> Dict[str, Any]:
    """How the object's corrections go to Nuke (NUKE_MODES); the alpha of the app never changes."""
    if mode not in NUKE_MODES:
        raise ValueError(f"nuke_mode: {' | '.join(NUKE_MODES)}")
    d = stored(obj_dir)
    d["nuke_mode"] = mode
    return save(obj_dir, d)


def clean_finish(fin: Dict[str, Any]) -> Dict[str, float]:
    """Validated finish values (unknown keys dropped, values clamped to FINISH_RANGE; flags -> bool; mb_shutter_deg
    None = the manifest's shutter)."""
    out: Dict[str, Any] = {}
    for k, (lo, hi) in FINISH_RANGE.items():
        if k in fin:
            if fin[k] is None:
                if k == "mb_shutter_deg":
                    out[k] = None
                continue
            try:
                out[k] = float(min(hi, max(lo, float(fin[k]))))
            except (TypeError, ValueError):
                raise ValueError(f"finish.{k}: liczba")
    for k in FINISH_FLAGS:
        if k in fin and fin[k] is not None:
            out[k] = bool(fin[k])
    return out


def set_finish(obj_dir: Path, fin: Dict[str, Any]) -> Dict[str, Any]:
    """Merge finish values into the object's Final Touch."""
    d = stored(obj_dir)
    d["finish"] = {**d["finish"], **clean_finish(fin)}
    return save(obj_dir, d)


def finish_active(fin: Dict[str, Any]) -> bool:
    f = {**FINISH_DEFAULT, **(fin or {})}
    return any(abs(float(f[k]) - FINISH_DEFAULT[k]) > 1e-9 for k in FINISH_RANGE if k != "mb_shutter_deg")


def finish_alpha(a: np.ndarray, fin: Dict[str, Any], f: Optional[int] = None,
                 ctx: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """Global finishing of an alpha (float32 0..1), in order: levels (<= black -> 0, >= white -> 1, linear between),
    gamma, erode (> 0, grey min filter) / dilate (< 0, max filter) by |erode_px|, motion blur (mb_strength > 0; needs
    the frame `f` and the plate context `ctx` – see set_context_provider – else skipped), Gaussian blur of blur_px.
    Defaults = `a` unchanged (same object)."""
    frame = int(f) if f is not None else None
    f = {**FINISH_DEFAULT, **(fin or {})}
    if not finish_active(f):
        return a
    out = np.clip(a, 0.0, 1.0).astype(np.float32)
    b, w = float(f["black"]), float(f["white"])
    if b > 0.0 or w < 1.0:
        out = np.clip((out - b) / (max(w, b + 1e-3) - b), 0.0, 1.0).astype(np.float32)
    g = float(f["gamma"])
    if abs(g - 1.0) > 1e-9:
        out = np.power(out, np.float32(1.0 / g)).astype(np.float32)
    e = float(f["erode_px"])
    if abs(e) >= 0.5:
        r = int(round(abs(e)))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        out = cv2.erode(out, k) if e > 0 else cv2.dilate(out, k)
    mbs = float(f["mb_strength"] or 0.0)
    if mbs > 0.0 and frame is not None:
        c = ctx if ctx is not None else context()
        if c and c.get("gray"):
            from engine.mb_map import MbCache
            from engine.motionblur import motion_blur_measured
            gray = c["gray"]
            sh = float(f["mb_shutter_deg"]) if f.get("mb_shutter_deg") is not None else float(c.get("shutter_deg") or 180.0)
            cache = c.get("cache")
            if cache is None and c.get("cache_dir"):
                cache = c["cache"] = MbCache(c["cache_dir"])
            gpu = c.get("gpu")
            try:
                gpu = gpu() if callable(gpu) else gpu
            except Exception:
                gpu = None
            kw = dict(measured=bool(f.get("mb_measured", True)), cache=cache, frame=frame)
            try:
                out, _st = motion_blur_measured(out, gray(frame), gray(frame - 1), gray(frame + 1), sh, mbs, gpu=gpu, **kw)
            except Exception as e:   # the GPU worker died / refused: the same blur on the CPU (align_gpu.GpuWorkerError)
                if gpu is None:
                    raise
                if c.get("on_gpu_error"):
                    c["on_gpu_error"](e)
                out, _st = motion_blur_measured(out, gray(frame), gray(frame - 1), gray(frame + 1), sh, mbs, gpu=None, **kw)
    bl = float(f["blur_px"])
    if bl > 0.0:
        kk = int(round(bl * 3)) * 2 + 1
        out = cv2.GaussianBlur(out, (kk, kk), bl)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def frames_of(d: Dict[str, Any]) -> List[int]:
    return sorted(int(f) for f, s in (d.get("frames") or {}).items() if s)


def corrections_sig(d: Dict[str, Any]) -> str:
    """Hash of the corrections (all frames' strokes + the finish) – the export records it with the base (plan §3);
    "" = nothing at all (the base alone)."""
    fr = {str(f): d["frames"][str(f)] for f in frames_of(d)}
    fin = d.get("finish") or {}
    if not fr and not finish_active(fin):
        return ""
    return hashlib.sha1(json.dumps({"frames": fr, "finish": {k: (round(float(v), 4) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)
                                                              for k, v in fin.items()}}, sort_keys=True).encode()).hexdigest()[:12]


def stroke_mask_roi(s: Dict[str, Any], w: int, h: int):
    """(x0, y0, m): the soft opacity of one stroke (float32, 0..1) inside its bounding box only; outside it is 0.
    The hard stroke (engine/keys.draw_variable_stroke, the same capsules the viewer draws) is faded inwards from its
    edge over (1 - hardness) of the radius. None when the box is empty."""
    from engine.keys import draw_variable_stroke
    r_def = float(s.get("radius_px") or 8)
    pts = s["p"]
    rmax = max([r_def] + [float(q[2]) for q in pts if len(q) >= 3])
    xs, ys = [float(q[0]) for q in pts], [float(q[1]) for q in pts]
    x0, y0 = max(0, int(np.floor(min(xs) - rmax - 2))), max(0, int(np.floor(min(ys) - rmax - 2)))
    x1, y1 = min(w, int(np.ceil(max(xs) + rmax + 3))), min(h, int(np.ceil(max(ys) + rmax + 3)))
    if x1 <= x0 or y1 <= y0:
        return None
    roi = np.zeros((y1 - y0, x1 - x0), np.uint8)
    draw_variable_stroke(roi, [[q[0] - x0, q[1] - y0] + ([q[2]] if len(q) >= 3 else []) for q in pts], r_def, 255)
    feather = rmax * (1.0 - float(s.get("hardness", HARDNESS_DEFAULT)))
    if feather < 0.5:
        m = (roi > 0).astype(np.float32)
    else:
        dist = cv2.distanceTransform((roi > 0).astype(np.uint8), cv2.DIST_L2, 5)
        t = np.clip(dist / feather, 0.0, 1.0)
        m = (t * t * (3.0 - 2.0 * t)).astype(np.float32)      # smoothstep: soft, no visible ring
    op = float(s.get("opacity", 1.0))
    if op < 1.0:   # opacity scales the whole stroke (one pass, no build-up along the path)
        m = m * np.float32(max(0.0, op))
    return x0, y0, m


def stroke_mask(s: Dict[str, Any], w: int, h: int) -> np.ndarray:
    """Soft opacity of one stroke as a full frame (float32 h x w, 0..1)."""
    out = np.zeros((h, w), np.float32)
    r = stroke_mask_roi(s, w, h)
    if r is not None:
        x0, y0, m = r
        out[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] = m
    return out


def layer_box(strokes: Sequence[Dict[str, Any]], w: int, h: int):
    """(C, box): the correction layer of `layer` and the union (x0, y0, x1, y1) of the strokes' boxes – C is exactly 0
    outside it (None = no stroke touched the frame)."""
    c = np.zeros((h, w), np.float32)
    box = None
    for s in strokes:
        r = stroke_mask_roi(s, w, h)
        if r is None:
            continue
        x0, y0, m = r
        x1, y1 = x0 + m.shape[1], y0 + m.shape[0]
        v = c[y0:y1, x0:x1]
        if s["mode"] == "add":
            v += m * (1.0 - v)
        elif s["mode"] == "remove":
            v -= m * (1.0 + v)
        else:
            v *= 1.0 - m
        box = (x0, y0, x1, y1) if box is None else (min(box[0], x0), min(box[1], y0), max(box[2], x1), max(box[3], y1))
    return c, box


def layer_roi(strokes: Sequence[Dict[str, Any]], w: int, h: int):
    """(box, C): the correction layer inside the union box (x0, y0, x1, y1) of the strokes only – the same values as
    layer_box's C[y0:y1, x0:x1] without a full-frame array (the live preview, NEXT_STEPS 7c). (None, None) = no stroke
    touched the frame."""
    rois = [(s, r) for s in strokes for r in [stroke_mask_roi(s, w, h)] if r is not None]
    if not rois:
        return None, None
    x0 = min(r[0] for _s, r in rois); y0 = min(r[1] for _s, r in rois)
    x1 = max(r[0] + r[2].shape[1] for _s, r in rois); y1 = max(r[1] + r[2].shape[0] for _s, r in rois)
    c = np.zeros((y1 - y0, x1 - x0), np.float32)
    for s, (sx, sy, m) in rois:
        v = c[sy - y0:sy - y0 + m.shape[0], sx - x0:sx - x0 + m.shape[1]]
        if s["mode"] == "add":
            v += m * (1.0 - v)
        elif s["mode"] == "remove":
            v -= m * (1.0 + v)
        else:
            v *= 1.0 - m
    return (x0, y0, x1, y1), c


def layer(strokes: Sequence[Dict[str, Any]], w: int, h: int) -> np.ndarray:
    """Correction layer C (float32, -1..1) of one frame's strokes, in order. Each stroke only touches its own box
    (outside it the stroke is 0, i.e. C stays) – same result as the full-frame arithmetic, far less work."""
    return layer_box(strokes, w, h)[0]


def compose(base: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Base alpha + correction layer (both h x w float)."""
    b = base.astype(np.float32)
    return np.clip(np.where(c >= 0, b + c * (1.0 - b), b * (1.0 + c)), 0.0, 1.0).astype(np.float32)


def apply(obj_dir: Path, f: int, base: np.ndarray, d: Optional[Dict[str, Any]] = None,
          ctx: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """Base alpha of frame f with the object's corrections of that frame, then the finish (the base itself when there
    are none)."""
    d = d if d is not None else load(obj_dir)
    strokes = (d.get("frames") or {}).get(str(int(f))) or []
    if strokes:
        h, w = base.shape[:2]
        base = compose(base, layer(strokes, w, h))
    g = next(((a, b) for a, b in d.get("held") or () if a <= int(f) <= b), None)
    if g and float((d.get("finish") or {}).get("mb_strength") or 0.0) > 0.0:
        # the motion blur of a held picture: against the pictures before and after the group, the same in every copy
        ctx = ctx if ctx is not None else context()
        if ctx and ctx.get("gray"):
            gray, (a, b) = ctx["gray"], g
            ctx = {**{k: v for k, v in ctx.items() if k != "cache"}, "gray": lambda x: gray(x if x <= a else x + b - a),
                   "cache_dir": Path(obj_dir) / "mb_cache" / f"held_{a}_{b}"}
            f = a
    if ctx is not None and not ctx.get("cache_dir"):
        ctx = {**ctx, "cache_dir": Path(obj_dir) / "mb_cache"}   # per-object cache of the motion blur's velocity / map
    return finish_alpha(base, d.get("finish") or {}, f, ctx)


def is_ft(run: Optional[str]) -> bool:
    return bool(run) and str(run).startswith(FT_PREFIX)


def base_run(run: str) -> str:
    """Version the token stands on ("ft:v012" -> "v012", anything else unchanged)."""
    return run[len(FT_PREFIX):] if is_ft(run) else run


def ft_loader(obj_dir: Path, base_loader: Callable[[int], np.ndarray]) -> Callable[[int], np.ndarray]:
    """Loader of base + corrections (the corrections file read once per export / preview)."""
    d = load(obj_dir)
    ctx = context() if float((d.get("finish") or {}).get("mb_strength") or 0.0) > 0.0 else None

    def load_f(f: int) -> np.ndarray:
        return apply(obj_dir, f, base_loader(f), d, ctx)
    return load_f


def partial_loader(obj_dir: Path, base_loader: Callable[[int], np.ndarray], strokes: bool) -> Callable[[int], np.ndarray]:
    """Loader of what the Nuke nodes start from (engine/ft_nuke): the base, with the strokes when `strokes` (mode
    grade), never the finish."""
    d = load(obj_dir)

    def load_f(f: int) -> np.ndarray:
        a = base_loader(f)
        st = (d.get("frames") or {}).get(str(int(f))) or [] if strokes else []
        if st:
            h, w = a.shape[:2]
            a = compose(a, layer(st, w, h))
        return a
    return load_f


# ---------------------------------------------------------------- MergeMatte settings (PLAN_FINAL_TOUCH.md §11)
# Comp settings of the object for Nuke: they never change the alpha (no signature, no ↻) – the Final Touch palette
# „MergeMatte” previews them on the Comp view and the Nuke export writes them into the MergeMatte group's knobs.
def merge_matte_settings(d: Dict[str, Any], project_curve: Optional[str] = None) -> Dict[str, Any]:
    """{"node", "on", "knobs", "log_curve_effective"} of a loaded final_touch.json – knobs = the node defaults + the
    stored values. `log_curve` stays as stored (`project` = the plate's colour profile, `none`, or a curve id; an old
    bool `log` reads as acescct / none); `log_curve_effective` = the id the port / the Nuke group get (`project`
    resolved to `project_curve`, ACEScct when none is known)."""
    from engine import log_curves as lc
    from engine.merge_matte_nk import KNOB_DEFAULTS, NODE_NAME, VERSION, knob_value
    mm = d.get("merge_matte") or {}
    stored = mm.get("knobs") or {}
    knobs = {**KNOB_DEFAULTS, **{k: knob_value(k, v) for k, v in stored.items() if k in KNOB_DEFAULTS}}
    if "log_curve" not in stored and "log" in stored:
        knobs["log_curve"] = lc.legacy_curve(stored["log"])
    eff = knobs["log_curve"]
    if eff == lc.PROJECT:
        eff = project_curve if project_curve in lc.CURVE_IDS else "acescct"
    return {"node": f"{NODE_NAME}_{VERSION}", "on": bool(mm.get("on", False)), "knobs": knobs, "log_curve_effective": eff}


def set_merge_matte(obj_dir: Path, on: Optional[bool] = None, knobs: Optional[Dict[str, Any]] = None,
                    reset: Optional[str] = None, project_curve: Optional[str] = None) -> Dict[str, Any]:
    """Store the object's MergeMatte settings. knobs = changed values (clamped to the node's ranges, unknown names /
    unknown curve ids → ValueError); reset = "default" | "sh010" replaces all knobs by a preset."""
    from engine import log_curves as lc
    from engine.merge_matte_nk import ENUM_KNOBS, KNOB_DEFAULTS, KNOB_FIELD_RANGES as KNOB_RANGES, PRESET_SH010   # typed values may pass the slider
    d = stored(obj_dir)
    cur = merge_matte_settings(d)
    k = dict(cur["knobs"])
    if reset:
        presets = {"default": KNOB_DEFAULTS, "sh010": PRESET_SH010}
        if reset not in presets:
            raise ValueError(f"nieznany preset {reset}")
        k = dict(presets[reset])
    for n, v in (knobs or {}).items():
        if n == "log" and "log_curve" not in (knobs or {}):   # an old client: the bool
            n, v = "log_curve", lc.legacy_curve(v)
        if n not in KNOB_DEFAULTS:
            raise ValueError(f"nieznany knob MergeMatte: {n}")
        if n in ENUM_KNOBS:
            v = str(v)
            if v not in ENUM_KNOBS[n] and v != lc.PROJECT:
                raise ValueError(f"nieznana krzywa log: {v}")
        else:
            v = float(v)
            if n in KNOB_RANGES:
                lo, hi = KNOB_RANGES[n]
                v = min(max(v, lo), hi)
        k[n] = v
    d["merge_matte"] = {"on": cur["on"] if on is None else bool(on),
                        "knobs": {n: v for n, v in k.items() if v != KNOB_DEFAULTS[n]}}   # only what differs from the node
    save(obj_dir, d)
    return merge_matte_settings(d, project_curve)


def merge_matte_export(work_dir: Path, names: Sequence[str], plate: str, colorspace: str,
                       project_curve: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """`merge` argument of engine/nuke_mattes.mattes_nk: the exported objects whose MergeMatte is on, with their knobs
    (`log_curve` resolved: `project` → `project_curve`, the plate's colour profile); None when no object has it on (the
    .nk then holds MASKI only, as before)."""
    objs = {}
    for n in names:
        mm = merge_matte_settings(load(Path(work_dir) / "objects" / n), project_curve)
        if mm["on"]:
            objs[n] = {**mm["knobs"], "log_curve": mm["log_curve_effective"]}
    return {"plate": plate, "colorspace": colorspace, "objects": objs} if objs and plate else None
