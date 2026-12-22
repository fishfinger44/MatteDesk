# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""engine/clearfix.py - „Popraw clear plate'em” (user decision 2026-12-14): the edge of a finished stage result compared
with the clear plate, the same step after every edge engine (3 MatAnyone2, 4 VideoMaMa, 5 ViTMatte, 7 LTX-2.5; none of
the models takes a clear plate). Off by default, a switch per stage (object field `clear_fix` = {stage key: true}).

Inside the stage's edge band, and ONLY where the object is clearly brighter than what is behind it:
  the pixel equals the clear plate      -> background, the matte goes down to 0;
  the pixel is clearly something else   -> the matte goes up to (B - C) / (F - C), F = the object's colour near by;
  the difference decides nothing        -> the model's value stays.
On a bright background nothing is touched: SH180 2026-12-14, frames 1 / 44 / 88 – a snow line tens of times brighter than
the creature widened the matte by 10-20 px and left a white fringe, on the dark set the same step brought back the soft
edges MatAnyone2 had cut off.

A result is never changed in place: the corrected one is a version of its own (`run.json` -> `clearfix.source` = the
model's version, its other files hard-linked), the stage points at it; the switch off = back to the source, no model run."""
from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from engine.jsonio import write_json

STAGES = ("matanyone", "videomama", "vitmatte", "ltx")
VERSION = 1                      # of the method: a change makes new versions instead of reusing the old ones
EPS = 2e-3                       # linear floor under the logs (a black set: 0.003-0.005)
LOW = 8                          # the slow maps (exposure offset, noise, object colour) are made at 1 / LOW size
RING_PX = 190                    # background ring outside the band: exposure offset and noise against the clear plate
SEP_EV = (0.8, 2.0)              # object brighter than the background by: below = untouched, above = full correction
BG_SIGMA = (2.2, 4.5)            # difference in noise sigmas: below = the clear plate, above = not the clear plate
FG_SIGMA = (6.0, 12.0)           # ... clearly something else
END_PX = (16.0, 5.0)             # fade of the correction towards the outer / inner end of the band


def _smooth(x: np.ndarray, a: float, b: float) -> np.ndarray:
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _lg(x: np.ndarray) -> np.ndarray:
    return np.log2(np.clip(x, 0.0, None) + EPS)


def _small(x: np.ndarray) -> np.ndarray:
    h, w = x.shape[:2]
    return cv2.resize(x, (max(1, w // LOW), max(1, h // LOW)), interpolation=cv2.INTER_AREA)


def _local_mean(v: np.ndarray, w: np.ndarray, sigma: float, default: float) -> np.ndarray:
    """Weighted local mean at 1 / LOW size (v: HxWx3 full size, w: HxW 0..1), far from any weight = `default`."""
    vs, ws = _small(v * w[..., None]), _small(w)
    s = max(0.5, sigma / LOW)
    num, den = cv2.GaussianBlur(vs, (0, 0), s), cv2.GaussianBlur(ws, (0, 0), s)[..., None]
    return (num + default * 1e-4) / (den + 1e-4)


def _up(x: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    return cv2.resize(x, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)


def correct(alpha: np.ndarray, core: np.ndarray, beauty: np.ndarray, clean: np.ndarray, out_px: Any, in_px: Any,
            valid: Optional[np.ndarray] = None) -> np.ndarray:
    """The corrected matte (float32, the size of `alpha`). `core` = the mask the band is measured from (bool / 0..1),
    `beauty` / `clean` = LINEAR BGR of the same crop, `out_px` / `in_px` = the band widths (numbers or per-pixel maps,
    engine/bandsys.band_widths), `valid` = where the clear plate has a picture (an aligned plate has a black border)."""
    from engine.ltx_alpha import sdf_px
    a = np.clip(alpha.astype(np.float32), 0.0, 1.0)
    k = np.asarray(core) > 0.5
    if not k.any() or k.all():
        return a
    reach = int(np.ceil(float(np.max(out_px)))) + RING_PX + 8
    ys, xs = np.flatnonzero(k.any(axis=1)), np.flatnonzero(k.any(axis=0))
    sl = np.s_[max(0, ys[0] - reach):ys[-1] + reach + 1, max(0, xs[0] - reach):xs[-1] + reach + 1]
    cut = lambda m: m[sl] if isinstance(m, np.ndarray) and m.ndim == 2 else m   # noqa: E731
    res = a.copy()
    res[sl] = _correct(a[sl], k[sl], beauty[sl], clean[sl], sdf_px(k[sl].astype(np.float32)), cut(out_px), cut(in_px), cut(valid))
    return res


def _correct(a, k, B, C, d, ow, iw, valid) -> np.ndarray:
    # d: signed distance to the core's edge, + inside (engine/ltx_alpha.sdf_px)
    shape = a.shape
    do, di = np.maximum(-d, 0.0), np.maximum(d, 0.0)
    B, C = np.nan_to_num(B.astype(np.float32)), np.nan_to_num(C.astype(np.float32))
    ok = np.ones(shape, bool) if valid is None else np.asarray(valid, bool)
    ring = ((do > ow) & (do < np.asarray(ow) + RING_PX) & ok).astype(np.float32)
    # the same set, another moment: slow exposure offset + noise, both from the background right outside the band
    diff = _lg(B) - _lg(C)
    far = float(np.median(diff[ring > 0])) if ring.any() else 0.0
    off = _up(_local_mean(diff, ring, 90.0, far), shape)
    dl = cv2.GaussianBlur(diff - off, (0, 0), 1.6)
    noise = np.sqrt(np.maximum(_up(_local_mean(dl ** 2, ring, 60.0, 0.06 ** 2), shape), 0.03 ** 2))
    z = np.sqrt(((dl / noise) ** 2).mean(axis=2))
    Cg = np.maximum((C + EPS) * np.exp2(off) - EPS, 0.0)
    # the object's colour next to the edge: from inside the core, past the soft part
    inner = ((di > np.asarray(iw) + 2) & (di < np.asarray(iw) + 56)).astype(np.float32)
    if not inner.any():
        inner = k.astype(np.float32)
    F = _up(_local_mean(B, inner, 18.0, float(np.median(B[k]))), shape)
    bright = _lg(F.mean(axis=2)) - _lg(cv2.GaussianBlur(Cg, (0, 0), 4.0).mean(axis=2))
    sep = _smooth(bright, *SEP_EV) * ok
    Bs, Cs = cv2.GaussianBlur(B, (0, 0), 1.0), cv2.GaussianBlur(Cg, (0, 0), 1.0)
    v = F - Cs
    ac = np.clip(((Bs - Cs) * v).sum(axis=2) / ((v ** 2).sum(axis=2) + 1e-8), 0.0, 1.0)
    down = a * (1.0 - (1.0 - _smooth(z, *BG_SIGMA)) * sep)
    down = np.where((a > 0.98) & k, a, down)                 # a dark crease inside the object is no hole
    up = np.maximum(down, ac * _smooth(z, *FG_SIGMA) * sep)
    # the model's edge and the raised part meet in a thin darker line: closed (4 px), never a real gap
    closed = cv2.morphologyEx(up, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    up = up + (closed - up) * _smooth(sep, 0.05, 0.4)
    # lowering fades out at the inner end of the band; raising does not (the band's blend into the core can leave the
    # model's soft step right there – faded, it stayed as a grey line between the core and the restored edge)
    inner_end = np.where(up > a, 1.0, np.clip((iw - di) / END_PX[1], 0.0, 1.0))
    w = np.clip((ow - do) / END_PX[0], 0.0, 1.0) * inner_end
    return np.clip(a + (up - a) * w, 0.0, 1.0).astype(np.float32)


def to_linear(img: np.ndarray, pattern: str) -> np.ndarray:
    """EXR = linear as read; 8 / 16-bit plates are display values -> sRGB curve off (light mixes linearly)."""
    if str(pattern).lower().endswith(".exr"):
        return img
    x = np.clip(img, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def enabled(obj: Optional[Dict[str, Any]], stage: str) -> bool:
    return bool(((obj or {}).get("clear_fix") or {}).get(stage))


# ----------------------------------------------------------------------------- the version of a stage
def source_run(obj_dir: Path, run: Optional[str]) -> Optional[str]:
    """The model's version a corrected one was made from; a version without the correction = itself."""
    rj = _run_json(obj_dir, run)
    return (rj.get("clearfix") or {}).get("source") or run


def _run_json(obj_dir: Path, run: Optional[str]) -> Dict[str, Any]:
    try:
        return json.loads((Path(obj_dir) / "runs" / str(run) / "run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _bands(pipe: Any, name: str, stage: str) -> List[Any]:
    """The edge bands of the stage (engine/objband.BandSettings): its own, for stage 5 one per whole-outline zone."""
    from engine.objband import band_for
    if stage != "vitmatte":
        if stage == "ltx":
            from engine.ltx_alpha import object_settings
            b = object_settings(pipe.store.get(name))["band"]
        else:
            b = band_for(pipe.store.get(name), stage)
        return [b] if b.active else []          # LTX-2.5 „surowy” has no band: the model decides
    from engine.zones import load_zones, region_mode
    out = []
    for z in load_zones(pipe.store.dir(name)):
        if z.enabled and z.criterion == "matte" and region_mode(z) == "outline":
            out.append(pipe.zone_band(name, z))
    return out


class Plates:
    """Linear beauty / clear plate of a frame; a clear plate that is one file for the whole shot is read once."""

    def __init__(self, pipe: Any):
        self.beauty, self.clean = pipe.loader.pattern, pipe.clean.pattern
        self.aligned = bool((pipe.aux_plates.get("cleanplate") or {}).get("aligned"))
        self._last: Tuple[Optional[str], Any] = (None, None)
        self._lock = threading.Lock()

    def _read(self, pattern: str, f: int) -> np.ndarray:
        from engine.plate_qa import frame_path, read_frame_linear
        p = frame_path(pattern, f)
        img = read_frame_linear(p) if p.exists() else None
        if img is None:
            raise FileNotFoundError(f"Brak klatki {f}: {p.name}")
        return to_linear(img, pattern)

    def at(self, f: int) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        from engine.plate_qa import frame_path
        key = str(frame_path(self.clean, f))
        with self._lock:
            if self._last[0] != key:
                c = self._read(self.clean, f)
                v = None
                if self.aligned:                 # the black border an alignment leaves is not a picture of the set
                    v = cv2.morphologyEx((c.max(axis=2) > 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
                    v = cv2.erode(v, np.ones((7, 7), np.uint8), borderValue=1).astype(bool)
                self._last = (key, (c, v))
            c, v = self._last[1]
        return self._read(self.beauty, f), c, v


def frame_fixer(pipe: Any, name: str, stage: str, frames: Sequence[int], preview: bool = False):
    """f, alpha, core, (x0, y0) -> the corrected alpha (arrays = the same box of the plate, its corner at x0, y0), or
    None when there is nothing to correct with: no (usable) clear plate, a stage without a band."""
    if pipe.clean is None:
        return None
    from engine.bandsys import band_widths
    bands = [(b, pipe.band_points_fn(name, b, list(frames), only=list(frames) if preview else None))
             for b in _bands(pipe, name, stage)]
    if not bands:
        return None
    plates = Plates(pipe)

    def fix(f: int, a: np.ndarray, core: np.ndarray, at: Tuple[int, int] = (0, 0)) -> np.ndarray:
        B, C, v = plates.at(f)
        x0, y0 = at
        sl = np.s_[y0:y0 + a.shape[0], x0:x0 + a.shape[1]]
        for b, pts_at in bands:
            pts = [(p[0] - x0, p[1] - y0, *p[2:]) for p in ((pts_at(f) if pts_at else None) or [])]
            ow, iw = band_widths(core, b.out_px, b.in_w, pts or None)
            a = correct(a, core, B[sl], C[sl], ow, iw, None if v is None else v[sl])
        return a
    return fix


def fix_run(pipe: Any, name: str, stage: str, run: str) -> Optional[str]:
    """The corrected version of `run` (a result of `stage`): alpha corrected frame by frame, everything else of the
    version linked, QA measured again where the source had one. A corrected version of the same source is written over
    unless something builds on it. None = nothing to correct with (see frame_fixer)."""
    from concurrent.futures import ThreadPoolExecutor
    from engine.comfy_io import job_progress, job_thumb
    from engine.crop import CropSegment, paste_crop
    from engine.pipeline import _link_or_copy
    from engine.qa import default_workers
    from engine.refine import next_run_dir, read_alpha, write_alpha_exr, write_run_json
    od = pipe.store.dir(name)
    src = source_run(od, run)
    sd = od / "runs" / str(src)
    rj = _run_json(od, src)
    if not rj:
        raise ValueError(f"{src}: brak wersji modelu – policz etap ponownie")
    segs = [CropSegment.from_dict(d) for d in rj["segments_def"]]
    items = [(s, int(p.stem[2:]), p) for s in segs for p in sorted((sd / "alpha" / s.seg_id).glob("a_*.exr"))]
    frames = sorted({f for _, f, _ in items})
    if pipe.loader.frames is None:
        pipe.loader.frames = list(frames)
    fix = frame_fixer(pipe, name, stage, frames)
    if fix is None or not items:
        return None
    old = next((p.parent for p in sorted((od / "runs").glob("v*/run.json"), reverse=True)
                if (_run_json(od, p.parent.name).get("clearfix") or {}).get("source") == src), None)
    rd = old if old is not None and not _built_on(pipe, name, old.name) else next_run_dir(od)
    job_progress("Popraw clear plate'em", 0, len(items))
    for p in sd.rglob("*"):
        rel = p.relative_to(sd)
        if p.is_file() and rel.parts[0] not in ("alpha", "edge") and rel.name not in ("run.json", "qa.json", "flicker_map.png"):
            # a version without zones has alpha_base = alpha: there the base of the next stage is the corrected one
            if rel.parts[0] == "alpha_base" and stage != "vitmatte":
                continue
            _link_or_copy(p, rd / rel)

    def one(it):
        s, f, p = it
        a = read_alpha(p)
        c = cv2.imread(str(sd / "core" / s.seg_id / f"c_{f:04d}.png"), cv2.IMREAD_GRAYSCALE)
        x, y, side, _ = s.crop
        x0, y0, x1, y1 = max(0, x), max(0, y), min(pipe.w, x + side), min(pipe.h, y + side)
        box = np.s_[y0 - y:y1 - y, x0 - x:x1 - x]        # the part of the crop inside the plate
        r = a.astype(np.float32).copy()
        n = 0
        if c is not None:
            r[box] = fix(f, r[box], c[box] > 127, (x0, y0))
            n = int((np.abs(r - a) > 0.1).sum())
        out = rd / "alpha" / s.seg_id / p.name
        out.unlink(missing_ok=True)
        write_alpha_exr(out, r)
        if stage != "vitmatte":
            _link_or_copy(out, rd / "alpha_base" / s.seg_id / p.name)
        job_thumb(f, r, s.crop)
        return n
    changed = 0
    with ThreadPoolExecutor(max_workers=max(1, min(6, default_workers()))) as ex:    # ~1 GB a frame at 4K
        for i, n in enumerate(ex.map(one, items)):
            changed += n
            job_progress("Popraw clear plate'em", i + 1, len(items))
    write_run_json(rd, {**rj, "run": rd.name, "created_at": datetime.now().isoformat(timespec="seconds"),
                        "aux_plates": {**(rj.get("aux_plates") or {}), "cleanplate": pipe.aux_plates.get("cleanplate")},
                        "clearfix": {"source": src, "version": VERSION, "changed_px": changed}})
    if (sd / "qa.json").exists():
        from engine.export import run_alpha_loader
        load = run_alpha_loader(od, rd.name, pipe.w, pipe.h)
        full = {f: load(f) for f in frames}
        soft = None
        if stage == "vitmatte":                          # the band of soft strands: gaps there are no defects
            soft = {}
            for f in frames:
                m = np.zeros((pipe.h, pipe.w), np.float32)
                for s in segs:
                    c = cv2.imread(str(sd / "core" / s.seg_id / f"c_{f:04d}.png"), cv2.IMREAD_GRAYSCALE) if s.first <= f <= s.last else None
                    if c is not None:
                        m = np.maximum(m, paste_crop((c > 127).astype(np.float32), s, pipe.w, pipe.h))
                r = 2 * int(max(float(b.out_px) for b in _bands(pipe, name, stage))) + 1
                soft[f] = cv2.dilate(m, np.ones((r, r), np.uint8)) > cv2.erode(m, np.ones((5, 5), np.uint8))
        qa = pipe.run_qa(name, frames, full, segs, rd, soft_areas=soft)
        try:                                             # the edge report was measured on the model's result
            qa.edge = {**json.loads((sd / "qa.json").read_text(encoding="utf-8")).get("edge", {}), "fix_available": False}
            write_json(rd / "qa.json", qa.to_dict(), indent=1, ensure_ascii=False)
        except (OSError, ValueError):
            pass
    return rd.name


def _built_on(pipe: Any, name: str, run: str) -> bool:
    """Something besides the stage pointers uses `run`: another version, Final Touch, the last export."""
    from engine.run_delete import run_refs
    if any(not r.startswith("object.json: tool.") for r in run_refs(pipe.store.dir(name), run)):
        return True
    try:
        out = json.loads((pipe.work / "outputs.json").read_text(encoding="utf-8"))
        return any(e.get("name") == name and e.get("version") == run for e in out.get("objects", []))
    except (OSError, ValueError):
        return False


def _stage_runs(pipe: Any, name: str) -> Dict[str, Any]:
    return dict((pipe.store.get(name).get("tool") or {}).get("stage_runs") or {})


def _point(pipe: Any, name: str, old: str, new: str) -> None:
    """The stages (and the active version) that showed `old` show `new`."""
    tool = pipe.store.get(name).get("tool") or {}
    upd: Dict[str, Any] = {"stage_runs": {k: new if r == old else r for k, r in (tool.get("stage_runs") or {}).items()}}
    if tool.get("active_run") == old:
        upd["active_run"] = new
    pipe.store.update(name, tool=upd)


def after_stage(pipe: Any, name: str, stage: str, run: str) -> str:
    """The end of a stage run: the correction, when its switch is on -> the version the stage shows."""
    if not enabled(pipe.store.get(name), stage):
        return run
    new = fix_run(pipe, name, stage, run)
    if new is None or new == run:
        return run
    _point(pipe, name, run, new)
    return new


def switch(pipe: Any, name: str, stage: str, on: bool) -> Dict[str, Any]:
    """The checkbox: the present result(s) of the stage corrected, or back to the model's versions (no model run).
    The switch is saved only after it worked."""
    if stage not in STAGES:
        raise ValueError("stage: " + " | ".join(STAGES))
    if on and pipe.clean is None:
        raise ValueError("brak clear plate'u" + (f": {pipe.plates_skipped['cleanplate']}" if pipe.plates_skipped.get("cleanplate") else ""))
    od = pipe.store.dir(name)
    runs = sorted({r for k, r in _stage_runs(pipe, name).items() if r and (k == stage or k.startswith(stage + "@"))})
    done = []
    for r in runs:
        src = source_run(od, r)
        if on:
            new = fix_run(pipe, name, stage, r) if _run_json(od, src) else None
        else:
            new = src if _run_json(od, src) else None
            if new is None:
                raise ValueError(f"{src} (wynik modelu) już nie istnieje – policz etap ponownie")
        if new and new != r:
            _point(pipe, name, r, new)
        done.append(new or r)
    pipe.store.update(name, clear_fix={**(pipe.store.get(name).get("clear_fix") or {}), stage: bool(on)})
    return {"on": bool(on), "runs": done}
