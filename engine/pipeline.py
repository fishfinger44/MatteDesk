# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""engine/pipeline.py - Per-object orchestration: core propagation (7.2) and "Przelicz finalnie" (7.3a).

Glues ObjectStore (keys, crops.json) + plate-to-mask crop loader + SAM 3.1 / MatAnyone2 runners + runs/v###.
Used by the API; tests drive it with the mock Comfy client.
"""

from __future__ import annotations

import json
import os
import threading
import zlib
from collections import OrderedDict
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
import logging
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from engine.comfy_io import job_progress, job_thumb

# zone previews (2026-10-16, „live” sliders): mask PNGs and group wholes read again and again for the same frames –
# cached by path + mtime (a rewritten file = a new entry), bounded
_MASK_CACHE: Dict[Any, np.ndarray] = {}
_MASK_CACHE_MAX = 600


def _cache_put(k, v):
    if len(_MASK_CACHE) >= _MASK_CACHE_MAX:
        for kk in list(_MASK_CACHE)[: _MASK_CACHE_MAX // 4]:
            _MASK_CACHE.pop(kk, None)
    _MASK_CACHE[k] = v
    return v


_CORE_LRU: "OrderedDict[Any, Any]" = OrderedDict()   # key -> (shape, bbox or None, bool crop or None)
_CORE_LRU_MAX = 400           # entries; the byte budget below is the real bound
_CORE_LRU_BYTES = 768 << 20   # crops of the masks' bboxes (2026-11-23: a 70-px object on a 6K plate held 12 full
#                               frames = 312 MB, and every zone preview re-read all 49 cores ~5.5 s)
_CORE_LRU_LOCK = threading.Lock()
_CORE_LRU_USED = [0]
_EDGE_CORE_MEMO: "OrderedDict[str, Any]" = OrderedDict()   # mask12_key -> (mask 1+2, source) – exact (work area)
_APPROX_MEMO: "OrderedDict[str, Any]" = OrderedDict()      # mask12_key -> (mask 1+2, source) – one-frame stand-in
_MASK12_WARM: Dict[str, threading.Thread] = {}             # "<object dir>|<sig>" -> the background batch (one per sig)
_MASK12_WARM_LOCK = threading.Lock()
_MASK12_WANT: Dict[str, Any] = {}        # "<object dir>" -> (sig, pipeline) asked for last; an older batch is superseded
_MASK12_RUN_LOCK = threading.Lock()      # one batch at a time (2026-12-21: three of one object = 18 cores, 30 GB, UI 1-7 s)
_WARM_TLS = threading.local()            # .check(object, corestab sig): set in the thread of a batch only


class _Mask12Superseded(Exception):
    """The background batch computes an input nobody asks for any more."""


def _read_core_png(fp: Path) -> Optional[np.ndarray]:
    """bool core mask (> 127) of a PNG as read (no resize), None = no file. The last few reads are kept by (path, mtime,
    size) – the band previews read the same key / current frame core several times a request (2026-10-23); always a
    copy, callers may write into it."""
    try:
        st = fp.stat()
    except OSError:
        return None
    k = (str(fp), st.st_mtime_ns, st.st_size)
    with _CORE_LRU_LOCK:
        e = _CORE_LRU.get(k)
        if e is not None:
            _CORE_LRU.move_to_end(k)
    if e is not None:
        return _uncrop_mask(e)
    g = cv2.imread(str(fp), cv2.IMREAD_GRAYSCALE)
    if g is None:
        return None
    m = g > 127
    e = _crop_mask(m)
    with _CORE_LRU_LOCK:
        if k not in _CORE_LRU:
            _CORE_LRU[k] = e
            _CORE_LRU_USED[0] += e[2].nbytes if e[2] is not None else 0
        while _CORE_LRU and (len(_CORE_LRU) > _CORE_LRU_MAX or _CORE_LRU_USED[0] > _CORE_LRU_BYTES):
            _, old = _CORE_LRU.popitem(last=False)
            _CORE_LRU_USED[0] -= old[2].nbytes if old[2] is not None else 0
    return m


def _crop_mask(m: np.ndarray):
    from engine.zones import nonzero_bbox
    b = nonzero_bbox(m)
    return (m.shape, b, None if b is None else m[b[1]:b[3], b[0]:b[2]].copy())


def _uncrop_mask(e) -> np.ndarray:
    shape, b, c = e
    out = np.zeros(shape, bool)
    if b is not None:
        out[b[1]:b[3], b[0]:b[2]] = c
    return out


def _read_mask_cached(fp: Path, w: int, h: int) -> Optional[np.ndarray]:
    """bool mask of a PNG at plate size (None = no file), cached by (path, mtime, size)."""
    try:
        st = fp.stat()
    except OSError:
        return None
    k = ("m", str(fp), st.st_mtime_ns, w, h)
    if k in _MASK_CACHE:
        return _MASK_CACHE[k]
    m = cv2.imread(str(fp), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    if m.shape != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    return _cache_put(k, m > 127)
from engine.bandmap import crop_points
from engine.crop import CropSegment, extract_crop, load_crops, pad_border, paste_crop
from engine.depth import frame_path
from engine.export import seam_px
from engine.jsonio import write_json
from engine.lru import LockedLRU
from engine.objects import ObjectStore
from engine.refine import Finalizer, _tick, contiguous_chunks, core_soft_start_on, next_run_dir, write_run_json
from engine.front_subtract import subtract_front
from engine.sam3 import Sam3Runner
from engine.segment import CorePropagator, CoreResult

if TYPE_CHECKING:
    from engine.objband import BandSettings


def default_display(lin: np.ndarray) -> np.ndarray:
    """Scene-linear -> display float 0..1 (PlateToDisplay). Display-referred sources are not transformed."""
    from engine.ingest import plate_to_display_float
    return plate_to_display_float(lin)


# Z30: a display function marked `elementwise` may be applied to a crop instead of the full frame (same pixels);
# `lut_white` = it is PlateToDisplay with that white -> half EXR data goes through the 65 536-entry LUT (bit-identical)
default_display.elementwise = True
default_display.lut_white = 1.0


def identity_display(x: np.ndarray) -> np.ndarray:
    """No transform (backlit X2 crops are used linear)."""
    return x


identity_display.elementwise = True


logger = logging.getLogger(__name__)
_AUX_SIZE: Dict[str, Optional[Tuple[int, int]]] = {}


def plate_size(pattern: str) -> Optional[Tuple[int, int]]:
    """(w, h) of the first existing frame of a #### / %04d sequence (cached per pattern); None = no frame readable."""
    if pattern in _AUX_SIZE:
        return _AUX_SIZE[pattern]
    import glob
    size = None
    files = sorted(glob.glob(pattern.replace("####", "[0-9]" * 4).replace("%04d", "[0-9]" * 4)))
    if files:
        img = cv2.imread(files[0], cv2.IMREAD_UNCHANGED)
        if img is not None:
            size = (int(img.shape[1]), int(img.shape[0]))
    _AUX_SIZE[pattern] = size
    return size


def aux_plate_mismatch(pattern: Optional[str], w: int, h: int) -> Optional[str]:
    """A backlit / clear plate whose resolution is not the beauty's (2026-10-17: SH010 4096x2731 plates were set in a
    1440x2560 project -> QA of every stage crashed on the shapes) -> the reason it is not used; None = usable."""
    if not pattern:
        return None
    size = plate_size(pattern)
    if size is None or size == (int(w), int(h)):
        return None
    return f"{size[0]}x{size[1]} ≠ beauty {int(w)}x{int(h)}"



class CoreChanged(ValueError):
    """The core a version was computed from differs from today's (apply_zone): „Przelicz finalnie”, or for the mask 1+2
    base a fresh base version (apply_zone retries)."""

class PlateCropLoader:
    """Model-input crops: full-resolution plate frame (x 4c gain maps) -> display -> square crop (mirror pad).
    With `mplate_dir` the crops come from the plate-to-mask cache (4b: + MC temporal denoise, gated)."""

    def __init__(self, plate_pattern: str, display: Callable[[np.ndarray], np.ndarray] = default_display,
                 gain_pattern: Optional[str] = None, mplate_dir: Optional[Path] = None,
                 frames: Optional[Sequence[int]] = None):
        self.pattern = plate_pattern
        self.display = display
        self.gain_pattern = gain_pattern
        self.mplate_dir = Path(mplate_dir) if mplate_dir else None
        self.frames = list(frames) if frames else None
        self._mp: Dict[str, Any] = {}
        self._cache: Dict[int, np.ndarray] = {}
        self._crops: Dict[Any, np.ndarray] = {}
        import threading
        self._lock = threading.Lock()

    def frame(self, f: int) -> np.ndarray:
        if f not in self._cache:
            if len(self._cache) > 4:
                self._cache.pop(next(iter(self._cache)))
            self._cache[f] = self.read(f)
        return self._cache[f]

    def _gain(self, f: int, w: int, h: int) -> Optional[np.ndarray]:
        if not self.gain_pattern:
            return None
        g = cv2.imread(str(frame_path(self.gain_pattern, f)), cv2.IMREAD_UNCHANGED)
        return None if g is None else cv2.resize(g[..., :3], (w, h), interpolation=cv2.INTER_CUBIC)

    def _rows(self, f: int, y0: Optional[int] = None, y1: Optional[int] = None,
              x0: Optional[int] = None, x1: Optional[int] = None) -> np.ndarray:
        """Display-referred float32 BGR of rows [y0, y1) x columns [x0, x1) of frame f (None = all) – the same
        pixels as `read(f)[y0:y1, x0:x1]` (Z30)."""
        out = self._fast_rows(f, y0, y1, x0, x1)
        return out if out is not None else self.read(f)[y0:y1, x0:x1]

    def _fast_rows(self, f: int, y0=None, y1=None, x0=None, x1=None) -> Optional[np.ndarray]:
        """The display formula is per pixel, so it runs on the region only; half EXR data goes through the
        PlateToDisplay LUT; only the needed scanlines are decompressed. None when not applicable (non-EXR, display
        not marked `elementwise`, layout the fast reader does not mirror) -> the reference path `read`."""
        p = frame_path(self.pattern, f)
        if p.suffix.lower() != ".exr" or not getattr(self.display, "elementwise", False):
            return None
        from engine.exr_io import display_half, read_half_rgb
        try:
            img = read_half_rgb(p, y0, y1)
        except Exception:
            return None
        if img is None:
            return None
        if self.gain_pattern:
            import OpenEXR
            fi = OpenEXR.InputFile(str(p))
            try:
                dw = fi.header()["dataWindow"]
                fw, fh = dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1
            finally:
                fi.close()
            gain = self._gain(f, fw, fh)
            if gain is not None:   # same deflicker as the comp (4c / 4b pkt 1): float32 product, then the formula
                return self.display(img[:, x0:x1].astype(np.float32) * gain[y0:y1, x0:x1])
        img = img[:, x0:x1]
        lut_white = getattr(self.display, "lut_white", None)
        if lut_white is not None and img.dtype == np.float16:
            return display_half(img, lut_white, getattr(self.display, "lut_gamma", 1.0))
        return self.display(img.astype(np.float32))

    def read(self, f: int) -> np.ndarray:
        """Uncached decode of the whole frame (thread-safe; the QA stage reads frames in parallel)."""
        fast = self._fast_rows(f)
        return fast if fast is not None else self.read_reference(f)

    def read_reference(self, f: int) -> np.ndarray:
        """The pre-Z30 decode (cv2.imread + full-frame formula) – kept for the bit-identity tests / benchmarks."""
        p = frame_path(self.pattern, f)
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(p)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        dt = img.dtype
        img = img[..., :3].astype(np.float32)
        if p.suffix.lower() != ".exr":   # display-referred (sRGB) source: its own values, no PlateToDisplay curve
            img /= {np.dtype(np.uint8): 255.0, np.dtype(np.uint16): 65535.0}.get(dt, 255.0 if img.max() > 1 else 1.0)
        if self.gain_pattern and p.suffix.lower() == ".exr":
            g = cv2.imread(str(frame_path(self.gain_pattern, f)), cv2.IMREAD_UNCHANGED)
            if g is not None:
                img = img * cv2.resize(g[..., :3], (img.shape[1], img.shape[0]), interpolation=cv2.INTER_CUBIC)
        return self.display(img) if p.suffix.lower() == ".exr" else img

    def read_crop(self, f: int, seg: CropSegment) -> np.ndarray:
        """= extract_crop(read(f), seg) without decoding / converting the whole frame: only the crop's scanlines
        are read, the colour formula runs on the crop, black padding as in extract_crop (of the in-plate patch)."""
        x, y, s, _ = seg.crop
        l, t, r, b = seg.pad
        patch = self._rows(f, y + t, y + s - b, x + l, x + s - r)
        if l or t or r or b:
            patch = pad_border(patch, t, b, l, r)
        return patch

    def _crop_cached(self, f: int, seg: CropSegment) -> np.ndarray:
        k = (f, tuple(int(v) for v in seg.crop), tuple(int(v) for v in seg.pad))
        with self._lock:
            c = self._crops.get(k)
        if c is None:
            c = self.read_crop(f, seg)
            with self._lock:
                if len(self._crops) > 8:
                    self._crops.pop(next(iter(self._crops)))
                self._crops[k] = c
        return c

    def raw_crop(self, f: int, seg: CropSegment) -> np.ndarray:
        return self._crop_cached(f, seg)

    @staticmethod
    def mp_key(seg: CropSegment) -> str:
        """Plate-to-mask cache key: segment id + crop geometry (ids repeat across objects)."""
        x0, y0, side = (int(v) for v in seg.crop[:3])
        return f"{seg.seg_id}_x{x0}_y{y0}_s{side}"

    def mask_plate(self, seg: CropSegment) -> Optional[Any]:
        """The MaskPlate used for `seg` (after a crop() call), else None."""
        return self._mp.get(self.mp_key(seg))

    def crop(self, f: int, seg: CropSegment, scale: float = 1.0) -> np.ndarray:
        if self.mplate_dir is not None and self.frames and not seg.seg_id.startswith("preview"):
            from engine.mplate import MaskPlate
            # cache key = segment id + crop geometry: every object numbers its segments s00, s01… (shared work/mplate/),
            # so the id alone handed object B the cached crops of object A (SH010: "suknia" tracked on Figure's crop)
            ck = self.mp_key(seg)
            mp = self._mp.get(ck)
            if mp is None or (mp.frames[0], mp.frames[-1]) != (seg.first, seg.last):
                sf = [x for x in self.frames if seg.first <= x <= seg.last]
                mp = self._mp[ck] = MaskPlate(self.mplate_dir, ck, sf, lambda x, s=seg: self.raw_crop(x, s))
            c = mp.crop(f) if f in mp.frames else self.raw_crop(f, seg)
            if c.shape[0] != seg.side or c.shape[1] != seg.side:   # stale / foreign cache: never feed a wrong crop
                c = self.raw_crop(f, seg)
        else:
            c = self._crop_cached(f, seg)
        if scale != 1.0:
            s = max(16, int(round(seg.side * scale)))
            c = cv2.resize(c, (s, s), interpolation=cv2.INTER_AREA)
        return c


class _ReleaseOnUse:
    """A point tracker that asks ComfyUI to free the GPU the first time it is really used (a cached propagation never
    touches it)."""

    def __init__(self, tracker, release):
        self._t, self._release, self._done = tracker, release, False

    def __getattr__(self, k):
        if not self._done:
            self._done = True
            self._release()
        return getattr(self._t, k)

    def __call__(self, *a, **kw):
        if not self._done:
            self._done = True
            self._release()
        return self._t(*a, **kw)


class ObjectPipeline:
    def __init__(self, work_dir: Path, plate_pattern: str, plate_w: int, plate_h: int, client: Any,
                 display: Callable[[np.ndarray], np.ndarray] = default_display, sam3_ckpt: Optional[str] = None,
                 backlit_pattern: Optional[str] = None, backlit_params: Optional[Dict[str, Any]] = None,
                 ltx_workflow: Optional[Dict[str, Any]] = None, use_mplate: bool = True,
                 gain_pattern: Optional[str] = None, frames: Optional[Sequence[int]] = None,
                 shutter_deg: float = 180.0, cleanplate_pattern: Optional[str] = None, io_mode: str = "exr",
                 backlit_display: Optional[Callable[[np.ndarray], np.ndarray]] = None):
        """io_mode: how images go to Comfy (engine/comfy_io.py) – "exr" (default, unchanged) or "png8" (8-bit sources)."""
        self.work = Path(work_dir)
        self.io_mode = io_mode
        # plate-to-mask denoise (4b) on/off – project.json mask_plate_denoise resolved by the caller; part of the
        # core cache hash and of core.json (stage "core" goes stale when the project setting changes)
        self.use_mplate = bool(use_mplate)
        self.work_frames: Optional[List[int]] = None   # the work area (app sets it): the mask 1+2 of the previews
        # held frames (stop motion, engine/held.py): SAM 3.1 and the core stabilisation work on the different pictures
        from engine.held import Pictures
        self.pictures = Pictures()
        self.last_mask12_approx = False                # the last preview mask was the one-frame stand-in
        self.store = ObjectStore(self.work)
        self.w, self.h = plate_w, plate_h
        self.client = client
        self.shutter = shutter_deg
        self.shutter_source = "manifest"   # from_project: measured | manifest | default (engine/shutter.resolve)
        # backlit / clear plate of another resolution than the beauty = a wrong plate: not used anywhere (QA of every
        # stage, auto edge mode, backlit edge, matte zones' clean plate), the reason in `plates_skipped` -> run.json / UI
        self.plates_skipped: Dict[str, str] = {}
        # (a plate that only LOOKS like another shot is used – a warning in the plates view, engine/plate_match.py)
        for kind, pat in (("cleanplate", cleanplate_pattern), ("backlit", backlit_pattern)):
            why = aux_plate_mismatch(pat, plate_w, plate_h)
            if why:
                self.plates_skipped[kind] = why
                logger.warning("%s %s not used: %s", kind, pat, why)
        if "cleanplate" in self.plates_skipped:
            cleanplate_pattern = None
        if "backlit" in self.plates_skipped:
            backlit_pattern = None
        self.clean = PlateCropLoader(cleanplate_pattern, display) if cleanplate_pattern else None
        self.point_tracker = None   # injectable (tests); default make_point_tracker() = CoTracker3 or LK fallback
        self.zone_tracker = None    # injectable (tests); default: CoTracker3 when installed, else core bbox shift
        # EV + gamma of the models' picture (engine/exposure.py): "" = neutral, else part of every cache key below
        self.exposure = str(getattr(display, "exposure_tag", ""))
        self.loader = PlateCropLoader(plate_pattern, display, gain_pattern,
                                      self.work / "mplate" / self.exposure if use_mplate else None, frames)
        self.runner = Sam3Runner(client, self.work / "comfy_io", sam3_ckpt, io_mode=io_mode)
        self.backlit = PlateCropLoader(backlit_pattern, identity_display) if backlit_pattern else None
        # the backlit as the models' PICTURE (engine/picture.py: „Rdzeń z” / „Krawędź z”) – display-referred with its own
        # EV + gamma, own plate-to-mask cache; `self.backlit` above stays scene-linear for the backlit edge mode
        from engine.picture import tag_of
        bd = backlit_display or default_display
        self.loader.tag = self.exposure
        self.backlit_picture: Optional[PlateCropLoader] = None
        if backlit_pattern:
            bt = tag_of("backlit", str(getattr(bd, "exposure_tag", "")))
            self.backlit_picture = PlateCropLoader(backlit_pattern, bd, None,
                                                   self.work / "mplate" / bt if use_mplate else None, frames)
            self.backlit_picture.tag = bt
        self.backlit_params = backlit_params or {}
        self.ltx_workflow = ltx_workflow
        # align_v2 step 4: which aux plates (aligned or raw, alignment signature) this pipeline reads -> run.json
        # `aux_plates` of stages 3 / 5 and the auto clean plate (engine/align_state.py); from_project fills it
        from engine.align_state import aux_plate_state
        self.aux_plates = aux_plate_state(self.work, {"backlit": backlit_pattern, "cleanplate": cleanplate_pattern})

    @classmethod
    def from_project(cls, proj: Any, client: Any, *, defaults: Optional[Dict[str, Any]] = None,
                     display: Callable[[np.ndarray], np.ndarray] = default_display,
                     ltx_workflow: Optional[Dict[str, Any]] = None, work_frames: Optional[Sequence[int]] = None,
                     sam3_ckpt: Optional[str] = None) -> "ObjectPipeline":
        """The ONE way to build the pipeline of an open shot (audit 2026-11-02 #1): the UI („Przelicz”, previews) and
        the night queue („Policz wszystko”) call this, so both compute with the same inputs – beauty (or the exported
        `beauty_clean`), gain maps when no clean beauty, backlit / clean plate (aligned versions first), shutter,
        plate-to-mask denoise from project.json, Comfy io mode from the source bit depth, the shot's frames.
        `proj` = engine.project.ShotProject; `defaults` = defaults.json (read when None); `work_frames` = the work
        area of the UI (None = whole shot: the queue)."""
        from engine.comfy_io import io_mode_for
        from engine.mplate import DENOISE_KEY, global_enabled, resolve_mask_plate_denoise
        from engine.project import load_defaults
        d = defaults if defaults is not None else load_defaults()
        m = proj.effective_manifest()
        w, h = proj.plate_size
        plates = m.get("plates", {})
        work = Path(proj.work_dir)
        plate = plates.get("beauty_clean") or plates["beauty"]   # exported _deflicker EXR, if chosen (4b pkt 1)
        gain_dir = work / "deflicker" / "gain_beauty"
        gain = str(gain_dir / "gain_%04d.exr") if (not plates.get("beauty_clean") and gain_dir.exists()) else None
        use_mplate = resolve_mask_plate_denoise(proj.data.get(DENOISE_KEY), m, global_enabled(d))["effective"]
        frames = list(range(int(m.get("first", 1)), int(m.get("last", 1)) + 1))
        from engine.shutter import resolve as resolve_shutter
        shutter, shutter_src = resolve_shutter(m, proj.data)   # plate measurement > manifest > 180 (2026-11-08)
        from engine.exposure import display_for, get as get_exposure
        pipe = cls(work, plate, w, h, client, display=display_for(get_exposure(m), display), sam3_ckpt=sam3_ckpt,
                   backlit_display=display_for(get_exposure(m, "backlit"), display),
                   backlit_pattern=plates.get("backlit_align") or plates.get("backlit") or None,
                   backlit_params=d.get("backlit", {}), ltx_workflow=ltx_workflow, use_mplate=use_mplate,
                   gain_pattern=gain, frames=frames, shutter_deg=float(shutter),
                   cleanplate_pattern=plates.get("cleanplate_align") or plates.get("cleanplate") or None,
                   io_mode=io_mode_for(m))
        pipe.shutter_source = shutter_src
        from engine.held import pictures
        pipe.pictures = pictures(proj.data, m)
        pipe.work_frames = list(work_frames) if work_frames is not None else None   # band previews = work-area batch
        from engine.align_state import aux_plate_state
        pipe.aux_plates = aux_plate_state(work, plates)
        return pipe

    def picture(self, name: str, phase: str) -> PlateCropLoader:
        """The plate the models of the object look at in this phase ("core" | "edge", engine/picture.py); `.tag` = what
        core.json / run.json `exposure` gets. Everything that tracks or measures keeps `self.loader` (the beauty)."""
        from engine.picture import BacklitMissing, source_of
        if source_of(self.store.get(name), phase) != "backlit":
            return self.loader
        if self.backlit_picture is None:
            why = self.plates_skipped.get("backlit")
            raise BacklitMissing(f"„{name}” ma ustawiony Backlit, ale " + (f"nie pasuje on do beauty ({why})" if why else
                                 "nie ma go w projekcie") + " – wczytaj backlit albo przełącz na Beauty")
        if self.backlit_picture.frames is None:
            self.backlit_picture.frames = self.loader.frames
        return self.backlit_picture

    def _finalizer(self, name: str) -> Finalizer:
        pic = self.picture(name, "edge")
        return Finalizer(self.client, self.work / "comfy_io", self.w, self.h,
                         lambda f, s, sc: pic.crop(f, s, sc),
                         load_backlit_crop=(lambda f, s: self.backlit.crop(f, s)) if self.backlit else None,
                         backlit_params=self.backlit_params, ltx_workflow=self.ltx_workflow,
                         io_mode=self.io_mode,
                         load_backlit_full=(lambda f: self.backlit.read(f)) if self.backlit else None)

    def auto_edge_mode(self, name: str, frames: Sequence[int]) -> Dict[str, Any]:
        """SPEC 5.5: metrics on ~10 sampled frames; borderline -> test batch in both modes, lower edge flicker wins."""
        from engine.edge_mode import backlit_cover, choose_edge_mode, edge_flicker, routing_metrics
        obj = self.store.get(name)
        core = self.load_core(name, frames)
        sample = list(frames)[:: max(1, len(frames) // 10)]
        segs = self._edge_segments(name)
        imgs, cores, bl = [], [], []
        for f in sample:
            cov = [s for s in segs if s.first <= f <= s.last]
            if not cov:
                continue
            imgs.append(self.loader.crop(f, cov[0]))
            cores.append(extract_crop(core[f].astype(np.float32), cov[0]) > 0.5)
            if self.backlit is not None:
                bl.append(self.backlit.crop(f, cov[0]))
        metrics = routing_metrics(cores, imgs)
        if self.backlit is not None:
            metrics["backlit_cover"] = backlit_cover(cores, bl)
        # LTX is a stage of its own since 2026-10-16 (engine/ltx_alpha.py) – Auto never picks it as an edge mode
        choice = choose_edge_mode(obj, metrics, self.backlit is not None, False)
        if choice.get("borderline") and segs:
            seg = segs[0]
            test = [f for f in frames if seg.first <= f <= seg.last][:9]
            fl = {}
            for mode in (choice["mode"], choice["alternative"]):
                tmp = next_run_dir(self.store.dir(name) / "auto_test")
                full, _ = self._finalizer(name).finalize(obj, [seg], test, core, self.keys(name), test[0], tmp, mode)
                fl[mode] = edge_flicker([full[f] for f in test], [core[f] for f in test])
            best = min(fl, key=fl.get)
            choice["reason"] += f" (graniczny: test migotania {', '.join(f'{k} {v:.4f}' for k, v in fl.items())} → {best})"
            choice["mode"] = best
        choice["metrics"] = {k: round(v, 4) for k, v in metrics.items()}
        self.store.update(name, edge_mode_auto=choice["mode"], tool={"edge_auto_reason": choice["reason"],
                                                                     "routing_metrics": choice["metrics"]})
        return choice

    def _is_group(self, name: str) -> bool:
        return self.store.get(name).get("kind") == "group"

    def _group_base(self, name: str) -> str:
        """The member whose crops a group entity computes in (grown by the others', _work_segments): the one whose
        segments cover the most frames. FileNotFoundError when no member has crops yet."""
        from engine.workarea import is_visible, object_life
        best, n = None, -1
        for m in self.group_members(name) or []:
            p = self.store.dir(m) / "crops.json"
            if p.exists():
                # unique frames inside the member's life (bug 2026-11-30: the sum of overlapping segment lengths made a
                # member with 34 short sliding segments of stale crops win over the one that really covers the object)
                life = object_life(self.store.get(m))
                fr = {f for sg in load_crops(p) for f in range(sg.first, sg.last + 1) if is_visible(f, life)}
                k = len(fr)
                if k > n:
                    best, n = m, k
        if best is None:
            raise FileNotFoundError("brak crops.json u członków grupy – najpierw etap 1 członków")
        return best

    def segments(self, name: str) -> List[CropSegment]:
        if self._is_group(name):    # a group entity has no crops of its own (PLAN_GROUP_COMPOSE step 4)
            name = self._group_base(name)
        p = self.store.dir(name) / "crops.json"
        if not p.exists():
            raise FileNotFoundError("brak crops.json – najpierw kadrowanie")
        return load_crops(p)

    def _segments_in(self, name: str, frames: Sequence[int]) -> List[CropSegment]:
        """Crop segments with at least one frame of `frames` (a work area skips the others) inside the life range of the
        object that owns the crops (a group: its base member) – bug 2026-11-30: a group (life of its own = none) ran
        VideoMaMa in all 34 stale segments of a member outside that member's life."""
        from engine.workarea import object_life, visible_frames
        owner = self._group_base(name) if self._is_group(name) else name
        vis = visible_frames(frames, object_life(self.store.get(owner)))
        frames = vis or list(frames)      # nothing visible: keep the request (the error below names its range)
        lo, hi = int(frames[0]), int(frames[-1])
        fs = sorted(int(f) for f in frames)
        import bisect
        # a segment with at least one of the frames (frames may have gaps: the object's life range)
        segs = [s for s in self._edge_segments(name)
                if not (s.last < lo or s.first > hi) and bisect.bisect_left(fs, s.first) < bisect.bisect_right(fs, s.last)]
        if not segs:
            raise ValueError(f"brak odcinka kadru w zakresie F{lo}–{hi}")
        P = self.core_pictures(name)
        return P.snap(segs, frames) if P else segs

    def keys(self, name: str) -> Dict[int, np.ndarray]:
        """Key masks; keys outside the object's life range are ignored (the object is not there)."""
        from engine.workarea import is_visible, object_life
        members = self.group_members(name)
        if members:   # a group entity: the key frames of every member (the whole replaces their masks in the stages)
            out: Dict[int, np.ndarray] = {}
            for m in members:
                for f, k in self.keys(m).items():
                    out[f] = (out[f] | k) if f in out else k
            return out
        obj = self.store.get(name)
        life = object_life(obj)
        from engine.invert import to_object      # the stages after the core get the object, not the selection
        return {f: to_object(obj, self.store.key_mask(name, f)) for f in self.store.keys(name) if is_visible(f, life)}

    def _selection_keys(self, name: str) -> Dict[int, np.ndarray]:
        """The keys as SAM 3.1 gets them (engine/invert.py: before „Odwróć”)."""
        from engine.invert import to_object
        obj = self.store.get(name)
        return {f: to_object(obj, m) for f, m in self.keys(name).items()}

    def _edge_segments(self, name: str) -> List[CropSegment]:
        """Crops of the stages after the core. An inverted object is the rest of the frame: its crops (made for the
        selection) grow to the whole plate."""
        from engine.invert import inverted
        segs = self.segments(name)
        owner = self._group_base(name) if self._is_group(name) else name
        if not segs or not inverted(self.store.get(owner)):
            return segs
        from engine.crop import group_segments, square_crop
        side = max(self.w, self.h)
        crop, pad = square_crop(self.w / 2, self.h / 2, side, self.w, self.h, 1.0, 0.0)
        whole = CropSegment("whole", min(s.first for s in segs), max(s.last for s in segs), 0, 0, crop, pad,
                            round(1008 / crop[2], 4))
        return group_segments(segs, [[whole]], self.w, self.h)

    def _life(self, name: str) -> Optional[List[List[int]]]:
        """Life range of an object or a group (union of its active members, user decision 2026-11-30)."""
        from engine.groups import life_of
        return life_of(self.store, name)

    def _visible(self, name: str, frames: Sequence[int]) -> List[int]:
        """`frames` inside the object's life range (all without one; a group: the union of its members' ranges);
        ValueError when none is visible."""
        from engine.workarea import visible_frames
        frames = list(frames)
        vis = visible_frames(frames, self._life(name))
        if not vis:
            raise ValueError(f"obiekt niewidoczny w klatkach F{frames[0]}–{frames[-1]} (zakres życia)")
        return vis

    def _core_params(self, pic: Optional[PlateCropLoader] = None) -> Dict[str, Any]:
        """Interval cache-hash params. The denoise flag is added only when OFF, so the hash of an ON run (= every core
        computed before the switch existed) is unchanged and existing caches stay valid; ON and OFF never collide."""
        pic = pic or self.loader            # the core's picture: beauty or backlit (engine/picture.py)
        p: Dict[str, Any] = {"engine": "sam3", "plate": pic.pattern}
        if not self.use_mplate:
            p["mplate"] = False
        if getattr(pic, "tag", ""):
            p["exposure"] = pic.tag
        return p

    def run_core(self, name: str, frames: Sequence[int], progress_cb=None) -> CoreResult:
        from engine.gpu_manager import before_stage
        from engine.stages import keys_signature
        pic = self.picture(name, "core")    # what SAM 3.1 sees; tracking below stays on the beauty
        before_stage("comfy", self.client, "SAM 3.1")
        keys_sig = keys_signature(self.store, name)   # inputs of this run (stage "core" goes stale when keys change)
        # held frames: everything up to the written files runs on picture numbers (P.of(frame); no groups = the frames
        # themselves), every frame of a group then gets the mask of its picture
        P = self.pictures
        from dataclasses import replace
        segs = [replace(s, first=P.of(s.first), last=P.of(s.last)) for s in self.segments(name)] if P else self.segments(name)
        engines = {P.interval(k): v for k, v in self.store.get(name)["tool"].get("interval_engines", {}).items()}
        pp = None
        if "points" in engines.values():
            from engine.segment import PointPropagator
            from engine.tracking import make_point_tracker
            pp = PointPropagator(self.point_tracker or make_point_tracker(), lambda i: self.loader.frame(P.first(i)),
                                 self.w, self.h)
        soft_ok = bool(getattr(self.runner, "soft_available", lambda: False)())   # PlateMatte SAM3_VideoTrackSoft in Comfy
        # Z21: previous core + delta masks of the correction keys + region tracker (CoTracker3, fallback LK) -> a
        # recomputed interval changes the core only in the tracked correction region (object option, default on)
        obj0 = self.store.get(name)
        from engine.invert import inverted, to_object
        inv = inverted(obj0)       # SAM 3.1 tracks the background, the core written below is the rest of the frame
        # the previous core on disk is the object, not the selection: no region mixing for an inverted one
        region_only = bool(obj0.get("correction_region_only", True)) and not inv
        # object life range (engine/workarea.py): only visible frames are computed, every visible piece on its own
        from engine.workarea import intervals_from_frames, is_visible, mask_stats, object_life, life_hints
        frames = list(frames)
        life = object_life(obj0)
        vis = [f for f in frames if is_visible(f, life)]
        if not vis:
            raise ValueError(f"obiekt niewidoczny w klatkach F{frames[0]}–{frames[-1]} (zakres życia)")
        infos = {f: k for f, k in self.store.keys(name).items() if is_visible(f, life)}
        key_at = P.keys(infos)                          # picture -> its key frame
        shown: Dict[int, List[int]] = {}                # picture -> the frames of this run that show it
        for f in vis:
            shown.setdefault(P.of(f), []).append(f)
        user = {i for i, f in key_at.items() if infos[f].get("author") == "user"}
        sel = self._selection_keys(name)
        keys_p = {i: sel[f] for i, f in key_at.items() if f in sel}
        old_core: Dict[int, np.ndarray] = {}
        deltas: Dict[int, np.ndarray] = {}
        region_fn = None
        if region_only:
            from engine.correct_region import load_deltas
            deltas = load_deltas(self.store.dir(name), self.store.keys(name))
            deltas = {i: deltas[f] for i, f in key_at.items() if f in deltas} if P else deltas
            if deltas:
                cdir0 = self.store.dir(name) / "core"
                for i, fs in shown.items():
                    f = key_at[i] if key_at.get(i) in fs else fs[0]
                    m = cv2.imread(str(cdir0 / f"c_{f:04d}.png"), cv2.IMREAD_GRAYSCALE)
                    if m is None:
                        old_core = {}
                        break
                    old_core[i] = m > 127
                if old_core:
                    track_f = self._region_tracker_fn()

                    def region_fn(k, span, region):
                        regs, info = track_f(P.first(k), [P.first(i) for i in span], region)
                        return {P.of(f): r for f, r in regs.items()}, info
        load = lambda i, s: pic.crop(P.first(i), s)
        prop = CorePropagator(self.runner, segs, self.w, self.h, load, cache_dir=self.store.dir(name) / "cache",
                              params={**self._core_params(pic), **({"held": P.repeats} if P else {})}, frame_of=P.first,
                              point_propagator=pp, interval_engines=engines, soft=soft_ok,
                              old_core=old_core, deltas=deltas, region_fn=region_fn, region_only=region_only)
        if life is None:
            res = prop.propagate(P.numbers(frames), keys_p, progress_cb)
            pieces = [[P.of(frames[0]), P.of(frames[-1])]]
        else:
            # no propagation across invisible frames (the tracker would jump onto another object); keys outside the
            # life are ignored
            pieces = intervals_from_frames(P.numbers(vis))
            res = CoreResult(core={})
            for a, b in pieces:
                part = prop.propagate(list(range(a, b + 1)), keys_p, progress_cb)
                res.core.update(part.core)
                res.soft.update(part.soft)
                res.fwd_bwd_iou.update(part.fwd_bwd_iou)
                res.recomputed_intervals += part.recomputed_intervals
                res.cached_intervals += part.cached_intervals
            from engine.segment import IOU_UNCERTAIN, suggest_keys
            res.uncertain = sorted(f for f, v in res.fwd_bwd_iou.items() if v < IOU_UNCERTAIN)
            res.suggested_keys = suggest_keys(res.uncertain)
        res.region_stats = dict(prop.region_stats)
        if self.loader.frames is None:
            self.loader.frames = list(frames)
        # lupa on thin parts (5.2 pkt 5b) – part of step (1) of the pipeline
        obj = self.store.get(name)
        lupa_mode = obj.get("thin_lens", "auto")
        start = obj["tool"].get("start_frame")
        start = P.of(start) if start else min(res.core)
        if start not in res.core:      # start frame outside the object's life
            start = min(res.core)
        from engine.lupa import THIN_SCORE_THR, run_lupa, thin_score
        if lupa_mode == "box" or (lupa_mode == "auto" and thin_score(res.core[start]) > THIN_SCORE_THR):
            box = obj["tool"].get("lupa_box") if lupa_mode == "box" else None
            merged, lsegs = {}, []
            for a, b in pieces:            # one piece = the whole run without a life range
                m_, l_ = run_lupa(self.runner, res.core, list(range(a, b + 1)), self.w, self.h,
                                  load, manual_box=box)
                merged.update(m_)
                lsegs += l_
            res.core.update({f: m for f, m in merged.items() if f not in user})  # auto keys may be refined
            write_json(self.store.dir(name) / "lupa.json", [s.to_dict() for s in lsegs], indent=1)
        if inv:
            res.core = {f: to_object(obj0, np.asarray(m) > 0.5) for f, m in res.core.items()}
            res.soft = {f: to_object(obj0, p) for f, p in res.soft.items()}
        # objects in front (smaller depth_order): their cores are subtracted (MatteSubtractFront on the core,
        # 5.2 pkt 6); a jump of the tracker onto a front object (IoU > 0.3) is flagged
        res.front_flags = {}
        # front objects without a core in some frames: nothing is subtracted there -> warning for the UI (2026-10-23)
        res.front_missing = []
        me = self.store.get(name)
        for o in self.store.list():
            if inv or o["name"] == name or o.get("depth_order", 0) >= me.get("depth_order", 0):   # inverted: engine/invert.py
                continue
            fdir = self.store.dir(o["name"]) / "core"
            missing = []
            for f in list(res.core):                       # f = picture number
                fm = cv2.imread(str(fdir / f"c_{shown[f][0]:04d}.png"), cv2.IMREAD_GRAYSCALE)
                if fm is None:
                    missing += shown[f]
                    continue
                # engine/front_subtract.py: the front object's interior out of this core (user keys stay)
                core_f, soft_f, flag = subtract_front(res.core[f], fm > 127, res.soft.get(f),
                                                      user_key=f in user,
                                                      front_name=o["name"])
                res.core[f] = core_f
                if f in res.soft:
                    res.soft[f] = soft_f
                if flag:
                    res.front_flags[f] = flag
            if missing:
                missing.sort()
                n = len(missing)
                where = "w żadnej klatce" if n == len(vis) else f"w {n} kl. (F{missing[0]}–{missing[-1]})"
                res.front_missing.append({
                    "object": o["name"], "frames": n, "first": missing[0], "last": missing[-1],
                    "message": f"Obiekt z przodu „{o['name']}” nie ma policzonego rdzenia {where} – nie został odjęty, "
                               f"maska może go objąć. Policz najpierw „{o['name']}”, potem przelicz ten obiekt."})
        if P:                              # from picture numbers back to the frames that show them
            each = lambda d: {f: d[i] for i, fs in shown.items() if i in d for f in fs}
            span = lambda ab: (shown[ab[0]][0], shown[ab[1]][-1])
            res.core, res.soft, res.fwd_bwd_iou, res.front_flags = (each(d) for d in (res.core, res.soft, res.fwd_bwd_iou,
                                                                                      res.front_flags))
            res.uncertain = [f for i in res.uncertain for f in shown[i]]
            res.suggested_keys = [shown[i][0] for i in res.suggested_keys]
            res.recomputed_intervals = [span(x) for x in res.recomputed_intervals]
            res.cached_intervals = [span(x) for x in res.cached_intervals]
            pieces = intervals_from_frames(vis)
        # hint: the core gets empty right after touching the frame border (object leaves / enters) -> life range
        st = {f: mask_stats(m) for f, m in res.core.items()}
        res.life_hints = [] if inv else life_hints({f: v[0] for f, v in st.items()}, {f: v[1] for f, v in st.items()}, life)
        cdir = self.store.dir(name) / "core"
        # work area (engine/workarea.py): the core covers the frames of this run, plus the frames of the previous core
        # when it was computed from the same inputs (keys, crops, denoise) – otherwise only this run's frames
        from engine.workarea import core_coverage, union
        coverage = [list(p) for p in pieces]
        cj0 = cdir / "core.json"
        if cj0.exists():
            try:
                old = json.loads(cj0.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                old = {}
            crops_p = self.store.dir(name) / "crops.json"
            same = (old.get("keys_sig") == keys_sig and bool(old.get("mask_plate_denoise", True)) == bool(self.use_mplate)
                    and (not crops_p.exists() or crops_p.stat().st_mtime <= cj0.stat().st_mtime)
                    and old.get("life") == life and (old.get("exposure") or "") == pic.tag
                    and bool(old.get("invert")) == inv and (old.get("held") or []) == P.repeats)
            if same:
                coverage = union(coverage, core_coverage(self.store.dir(name), legacy_whole=False))
        cdir.mkdir(parents=True, exist_ok=True)
        for f, m in res.core.items():
            cv2.imwrite(str(cdir / f"c_{f:04d}.png"), (m > 0.5).astype(np.uint8) * 255)
            job_thumb(f, m > 0.5)
        hidden = [f for f in frames if f not in res.core]       # outside the life: empty core, nothing computed
        if hidden:
            zero = np.zeros((self.h, self.w), np.uint8)
            for f in hidden:
                cv2.imwrite(str(cdir / f"c_{f:04d}.png"), zero)
        # SAM3 soft probabilities (8-bit) next to the binary core – read by stabilized_core (probability mode); a run
        # without the soft node removes stale maps so the stabilisation never mixes old probabilities with a new core
        sdir = self.store.dir(name) / "core_soft"
        if sdir.exists():
            # a run on a work area keeps the maps of the other frames when they stay covered and this run has maps too
            keep_other = bool(res.soft) and coverage != [list(p) for p in pieces]
            fset = set(int(f) for f in frames)
            for p in sdir.glob("p_*.png"):
                if not keep_other or int(p.stem[2:]) in fset:
                    p.unlink()
        if res.soft:
            sdir.mkdir(parents=True, exist_ok=True)
            for f, p in res.soft.items():
                cv2.imwrite(str(sdir / f"p_{f:04d}.png"), p)
        write_json(cdir / "core.json", {
            "fwd_bwd_iou": {str(k): round(v, 4) for k, v in res.fwd_bwd_iou.items()},
            "uncertain": res.uncertain, "suggested_keys": res.suggested_keys,
            "recomputed": res.recomputed_intervals, "cached": res.cached_intervals, "keys_sig": keys_sig,
            "mask_plate_denoise": self.use_mplate, "exposure": pic.tag, "soft_frames": len(res.soft),
            "correction_regions": getattr(res, "region_stats", {}), "coverage": coverage,
            "frames": [int(frames[0]), int(frames[-1])], "life": life, "life_hints": res.life_hints,
            "front_missing": res.front_missing, "held": P.repeats, **({"invert": True} if inv else {})}, indent=1)
        self.store.update(name, tool={"status": "rdzeń gotowy", "final_valid": False})
        return res

    def core_pictures(self, name: str):
        """The held pictures when the core on disk was computed with them, else every frame its own (an older core has
        another mask in each copy)."""
        from engine.held import Pictures
        if not self.pictures:
            return self.pictures
        from engine.stages import _core_json
        used = [_core_json(self.store.dir(n)).get("held") == self.pictures.repeats for n in self.group_members(name) or [name]]
        return self.pictures if all(used) else Pictures()

    def _spread(self, run_dir: Path, segs: Sequence[CropSegment], frames: Sequence[int], P: Any) -> None:
        """A version computed on the different pictures only: the files of each picture copied to its other frames
        (copies, not links: a version may be rewritten in place), run.json covers every frame and names the groups."""
        import shutil
        groups = P.within(frames)
        if not groups:
            return
        for seg in segs:
            for sub in ("alpha", "alpha_base", "vmm_raw", "ltx_raw", "core"):
                d = run_dir / sub / seg.seg_id
                for a, b in groups if d.is_dir() else ():
                    for src in d.glob(f"?_{a:04d}.*"):
                        for f in range(a + 1, b + 1):
                            dst = d / src.name.replace(f"_{a:04d}.", f"_{f:04d}.")
                            alpha = run_dir / "alpha" / seg.seg_id / src.name
                            if sub == "alpha_base" and alpha.exists() and os.path.samefile(src, alpha):
                                _link_or_copy(alpha.with_name(dst.name), dst)      # one file, as in the first frame
                            else:
                                shutil.copyfile(src, dst)
        rj = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        rj.update(frames=[int(frames[0]), int(frames[-1])], held=groups)
        write_json(run_dir / "run.json", rj, indent=2, ensure_ascii=False)

    def load_core(self, name: str, frames: Sequence[int]) -> Dict[int, np.ndarray]:
        cdir = self.store.dir(name) / "core"
        out = {}
        for f in frames:
            m = _read_core_png(cdir / f"c_{f:04d}.png")
            if m is None:
                raise FileNotFoundError(f"brak rdzenia klatki {f} – najpierw policz ujęcie")
            out[f] = m
        return out

    def _region_tracker_fn(self):
        """Z21: `region_fn(key_frame, frames, region) -> ({frame: region}, info)` on CoTracker3 (fallback LK) over the
        display frames downscaled to <= 1024 px; Comfy's models are released first (the tracker runs in this process)."""
        from engine.correct_region import track_region
        tracker = self._zone_tracker()
        if tracker is None:
            try:
                from engine.tracking import LKTracker
                tracker = LKTracker()
            except Exception:
                tracker = None
        s = min(1.0, 1024.0 / max(self.w, self.h))
        released = {"done": False}

        def fn(key_frame: int, frames: Sequence[int], region: np.ndarray):
            if not released["done"]:
                self.release_comfy_gpu("rejon korekty: śledzenie CoTracker3")
                released["done"] = True
            small = [cv2.resize(self.loader.frame(f), None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1.0
                     else self.loader.frame(f) for f in frames]
            return track_region(tracker, small, s, list(frames), key_frame, region)
        return fn

    def release_comfy_gpu(self, reason: str = "") -> bool:
        """Before GPU work outside Comfy (CoTracker3 tracking, ViTMatte): ask ComfyUI to unload its models
        (`POST /free`) – only when its queue is idle (never under someone's running job). Comfy reloads the models on
        the next prompt (~10-30 s). Returns True when a release was requested; silent no-op without a client.
        = engine/gpu_manager.before_stage("local") – the one release of every stage."""
        from engine.gpu_manager import before_stage
        return before_stage("local", getattr(self, "client", None), reason)["comfy"]

    def load_core_soft(self, name: str, frames: Sequence[int], core: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
        """SAM 3.1 soft probabilities written by run_core (`core_soft/p_####.png`, uint8) of the frames that have them."""
        sdir = self.store.dir(name) / "core_soft"
        probs: Dict[int, np.ndarray] = {}
        if sdir.exists():
            for f in frames:
                p = cv2.imread(str(sdir / f"p_{f:04d}.png"), cv2.IMREAD_GRAYSCALE)
                if p is not None and p.shape == core[f].shape:
                    probs[f] = p
        return probs

    def stabilized_core(self, name: str, frames: Sequence[int], core: Dict[int, np.ndarray], keys: Dict[int, np.ndarray],
                        radius: int = 2, band_px: int = 8, probs_out: Optional[Dict[int, np.ndarray]] = None,
                        only: Optional[Sequence[int]] = None):
        """engine/corestab.stabilize_core on the display gray (user keys untouched); deterministic for the same inputs.
        `probs_out`: filled with the stabilised probability maps (soft start of the band). `only`: previews – just
        these frames stabilised (corestab `only`)."""
        from engine.corestab import stabilize_core
        gcache = self.__dict__.setdefault("_stab_gray", LockedLRU(17))   # one plate read per frame for every group member (preview)

        def gray(f):
            g = gcache.get(f)
            if g is None:
                g = cv2.cvtColor((np.clip(self.loader.read(f), 0, 1) * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
                gcache.put(f, g)
            return g
        user_keys = [f for f, k in keys.items()] if keys else []
        me = self.store.get(name)
        fronts = [o["name"] for o in self.store.list()
                  if o["name"] != name and o.get("depth_order", 0) < me.get("depth_order", 0)]
        # whole runs (no `only`): the result is on disk once per signature (stage 1 writes it, stages 3 / 4 / 5 / 7 read
        # it – 2026-10-25: ~2.5 min per run on sh060 were recomputed bit for bit)
        sig = self._corestab_sig(name, frames, keys, fronts, radius, band_px) if only is None else None
        if sig is not None:
            hit = self._corestab_load(name, sig, frames)
            if hit is not None:
                stab, stats, po = hit
                if probs_out is not None:
                    probs_out.update(po)
                return stab, stats
        po: Dict[int, np.ndarray] = {}
        check = getattr(_WARM_TLS, "check", None)     # the background batch: stops when superseded, leaves the job window alone

        def tick(d, t):
            if check is not None:
                check(name, sig)
            else:
                job_progress("Stabilizacja rdzenia", d, t)
        # SAM3 soft probabilities (run_core with the PlateMatte soft node) -> probability mode; missing frames = binary
        probs = self.load_core_soft(name, frames, core)
        # held frames: the vote runs over the different pictures, every frame of a group gets the same result
        P = self.core_pictures(name)
        shown = {}
        for f in frames:
            shown.setdefault(P.of(f), []).append(f)
        emit = job_thumb if only is None and check is None else None
        po_p: Dict[int, np.ndarray] = {}
        stab, stats = stabilize_core({i: core[fs[0]] for i, fs in shown.items()}, lambda i: gray(shown[i][0]),
                                     radius=radius, band_px=band_px, keys=[P.of(f) for f in user_keys],
                                     probs={i: probs[fs[0]] for i, fs in shown.items() if fs[0] in probs} or None,
                                     progress=tick, probs_out=po_p, only=None if only is None else [P.of(f) for f in only],
                                     emit=(lambda i, *a: emit(shown[i][0], *a)) if emit else None,
                                     # in the background: fewer threads (same bits), the UI stays responsive
                                     workers=min(4, max(1, (os.cpu_count() or 2) // 4)) if check is not None else None)
        stab = {f: stab[i] if f == fs[0] else stab[i].copy() for i, fs in shown.items() if i in stab for f in fs}
        po.update({f: po_p[i] if f == fs[0] else po_p[i].copy() for i, fs in shown.items() if i in po_p for f in fs})
        # the edge against an object in front is the run_core front subtraction, not SAM jitter: it must follow the
        # front object in every frame – the temporal vote dragged it after the moving front object and opened seams
        # in the export union (E6 synthetic: 5 -> 14 px). Within band_px of a front core the frame keeps its own value
        # (core and, for the soft start, its own probability map consistent with it).
        if fronts:
            from engine.corestab import consistent_soft
            k = np.ones((2 * band_px + 1, 2 * band_px + 1), np.uint8)
            for f in stab:
                near = None
                for o in fronts:
                    fm = cv2.imread(str(self.store.dir(o) / "core" / f"c_{f:04d}.png"), cv2.IMREAD_GRAYSCALE)
                    if fm is None or fm.shape != core[f].shape:
                        continue
                    d = cv2.dilate((fm > 127).astype(np.uint8), k).astype(bool)
                    near = d if near is None else (near | d)
                if near is not None:
                    stab[f] = np.where(near, core[f], stab[f])
                    if f in po and f in probs:
                        po[f] = np.where(near, consistent_soft(probs[f], core[f]), po[f]).astype(np.uint8)
        if sig is not None:
            self._corestab_save(name, sig, frames, stab, stats, po)
        if probs_out is not None:
            probs_out.update(po)
        return stab, stats

    # ---- the stabilised core of a whole run on disk (2026-10-25): <obj>/cache/corestab/<sig>/
    _CORESTAB_V = 1          # bump when stabilized_core changes what it returns (corestab.py is hashed on its own)
    _CORESTAB_KEEP = 2       # signatures kept per object besides the pinned longest run (stage 1's frame list)

    def _corestab_sig(self, name: str, frames: Sequence[int], keys: Dict[int, np.ndarray], fronts: Sequence[str],
                      radius: int, band_px: int) -> Optional[str]:
        """Everything stabilized_core reads: the exact frame list (crop box and window ends depend on it), the core and
        soft-map files of the object (stat), the key masks (content), the front objects' cores (stat), the plate the
        flow is measured on (pattern, gain maps, display, frame files) and the code. None = not cacheable."""
        import hashlib
        h = hashlib.sha1()
        try:
            src = (Path(__file__).resolve().parent / "corestab.py").read_bytes()
        except OSError:
            return None
        disp = self.loader.display
        h.update(json.dumps([self._CORESTAB_V, hashlib.sha1(src).hexdigest(), name, [int(f) for f in frames],
                             int(radius), int(band_px), list(fronts), str(self.loader.pattern),
                             str(self.loader.gain_pattern), getattr(disp, "__name__", repr(disp)),
                             getattr(disp, "lut_white", None)]).encode())
        P = self.core_pictures(name)
        if P:
            h.update(json.dumps(["held", P.repeats]).encode())

        def st(p: Path):
            try:
                s = p.stat()
                return [s.st_mtime_ns, s.st_size]
            except OSError:
                return None
        od = self.store.dir(name)
        for f in frames:
            row = [st(od / "core" / f"c_{f:04d}.png"), st(od / "core_soft" / f"p_{f:04d}.png"),
                   st(frame_path(self.loader.pattern, f))]
            if self.loader.gain_pattern:
                row.append(st(frame_path(self.loader.gain_pattern, f)))
            row += [st(self.store.dir(o) / "core" / f"c_{f:04d}.png") for o in fronts]
            h.update(json.dumps(row).encode())
        for f in sorted(keys or {}):
            m = np.ascontiguousarray(keys[f])
            h.update(f"k{int(f)}{m.dtype}{m.shape}".encode())
            h.update(m.tobytes())
        return h.hexdigest()[:20]

    def _corestab_dir(self, name: str) -> Path:
        return self.store.dir(name) / "cache" / "corestab"

    def _corestab_load(self, name: str, sig: str, frames: Sequence[int]):
        """(stab, stats, soft) from disk when the signature matches and every frame is there, else None."""
        d = self._corestab_dir(name) / sig
        try:
            j = json.loads((d / "corestab.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if j.get("sig") != sig or j.get("frames") != [int(f) for f in frames]:
            return None
        stab: Dict[int, np.ndarray] = {}
        soft: Dict[int, np.ndarray] = {}
        for f in frames:
            m = _read_core_png(d / f"c_{f:04d}.png")     # the bbox-crop memory: previews read it again and again
            if m is None or m.shape != (self.h, self.w):
                return None
            stab[f] = m
        for f in j.get("soft_frames") or []:
            p = cv2.imread(str(d / f"p_{f:04d}.png"), cv2.IMREAD_GRAYSCALE)
            if p is None:
                return None
            soft[int(f)] = p
        try:
            os.utime(d)          # most recently used = kept
        except OSError:
            pass
        job_progress("Stabilizacja rdzenia (z dysku)", len(frames), len(frames))
        return stab, j.get("stats") or {}, soft

    def _corestab_save(self, name: str, sig: str, frames: Sequence[int], stab: Dict[int, np.ndarray],
                       stats: Dict[str, Any], soft: Dict[int, np.ndarray]) -> None:
        """Write the cache (json last = complete); older signatures beyond _CORESTAB_KEEP are removed. Never fails
        the run."""
        import shutil
        root = self._corestab_dir(name)
        d = root / sig
        try:
            d.mkdir(parents=True, exist_ok=True)
            (d / "corestab.json").unlink(missing_ok=True)
            png = [cv2.IMWRITE_PNG_COMPRESSION, 1]
            for f in frames:
                cv2.imwrite(str(d / f"c_{f:04d}.png"), stab[f].astype(np.uint8) * 255, png)
            for f, p in soft.items():
                cv2.imwrite(str(d / f"p_{f:04d}.png"), np.asarray(p, np.uint8), png)
            write_json(d / "corestab.json", {"sig": sig, "frames": [int(f) for f in frames],
                                            "soft_frames": sorted(int(f) for f in soft),
                                            "stats": stats}, default=float)
            os.utime(d)
            # the longest run (stage 1's whole frame list) is pinned: short zone previews (5 / 13 frames) used to push
            # it out and every "Apply zone" recomputed ~150 frames (SH160_020, 2026-11-20). Ties -> the newest.
            def n_frames(p: Path) -> int:
                try:
                    return len(json.loads((p / "corestab.json").read_text(encoding="utf-8")).get("frames") or [])
                except (OSError, ValueError):
                    return -1
            dirs = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True)
            sizes = {p.name: n_frames(p) for p in dirs}
            pinned = max(dirs, key=lambda p: sizes[p.name]).name if dirs else None
            old = [p for p in dirs if p.name not in (sig, pinned)]
            for p in old[self._CORESTAB_KEEP - 1:]:
                shutil.rmtree(p, ignore_errors=True)
        except OSError as e:
            logging.getLogger("matte_desk").warning("core stabilisation cache (%s): %s", name, e)

    def core_with_soft(self, name: str, frames: Sequence[int], keys: Dict[int, np.ndarray], stabilize: bool,
                       only: Optional[Sequence[int]] = None):
        """(core, soft): the SAM 3.1 core (stabilised when `stabilize`) and the probability maps of the frames that have one
        and are not keys (stabilised the same way, threshold-consistent with the core; keys stay hard). Soft start of
        the edge band (user decision 2026-10-14): MatAnyone2 CoreCombine core_mode=soft, ViTMatte zone trimap."""
        from engine.corestab import consistent_soft
        core = self.load_core(name, frames)
        soft: Dict[int, np.ndarray] = {}
        if stabilize:
            core, self._corestab_stats = self.stabilized_core(name, frames, core, keys, probs_out=soft, only=only)
        else:
            soft = {f: consistent_soft(p, core[f]) for f, p in self.load_core_soft(name, frames, core).items()}
        P = self.core_pictures(name)          # a key is hard in every frame of its picture
        kset = {P.of(f) for f in keys or {}}
        return core, {f: p for f, p in soft.items() if P.of(f) not in kset}

    def _final_core(self, name: str, frames: Sequence[int], obj: Dict[str, Any], keys: Dict[int, np.ndarray],
                    kinds: Optional[Sequence[str]] = None, only: Optional[Sequence[int]] = None):
        """Core fed to the edge mode: zones (2) + shrink / grow slider (3). Deterministic – recomputed by the edge fix.
        `kinds`: zone kinds applied (stage 3 MatAnyone2: only the brush corrections; None = all)."""
        # (1b) temporal stabilisation of the SAM3 core (engine/corestab.py; object option core_stabilize) + the SAM3
        # probabilities stabilised alongside (soft start of the band; consistent with the core, keys hard)
        core, soft = self.core_with_soft(name, frames, keys, core_stabilize_on(obj), only=only)
        self._final_soft = soft
        # (2) zones on the core, before the edge mode (7.7 pkt 5)
        zres = self.apply_zones(name, frames, core, keys, probs=soft, kinds=kinds)
        self._band_ref = (name, zres.core if zres else core)
        return self._shifted_core(zres.core if zres else core, obj, keys, zres), zres

    def _keys_with_brush(self, name: str, keys: Dict[int, np.ndarray], core2: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
        """Key masks handed to the edge pass. With stage-2 brush corrections the key frames carry the mask 1+2 (the
        corrected core there), else MatAnyone2 is anchored on the raw SAM 3.1 key and erases thin added parts (antennae:
        alpha 0.05 on the added pixels, synthetic test 2026-10-15). Without brush zones: the keys as they are (bitwise)."""
        from engine.stages import zone_dicts
        if not zone_dicts(self.store.dir(name), ("brush",)):
            return keys
        return {f: (core2[f] if f in core2 else m) for f, m in keys.items()}

    @staticmethod
    def _shifted_core(core: Dict[int, np.ndarray], obj: Dict[str, Any], keys, zres) -> Dict[int, np.ndarray]:
        """(3) shrink / grow slider: SDF shift of the core (keys stay hard); pixels removed by zones never come back."""
        from engine.edge import apply_shift, band_px_limits
        core2 = dict(core)
        shift = 0.0 if band_px_limits(obj) else float(obj.get("shift_px", 0.0) or 0.0)   # px mode: the mask is not shifted
        if abs(shift) > 1e-3:
            core2 = {f: (m if f in keys else apply_shift(m, np.full(m.shape, shift, np.float32))) for f, m in core2.items()}
            if zres:
                core2 = {f: core2[f] & ~zres.removed[f] for f in core2}
        return core2

    def group_members(self, name: str) -> Optional[List[str]]:
        """Members of the group entity `name` (a whole recompute, PLAN_GROUP_COMPOSE step 4), else None. An object –
        a group member included – computes on its own (user decision 2026-10-29: `part_of` no longer redirects)."""
        from engine.stages import group_members
        return group_members(self.store, name)

    def _mask12(self, name: str, frames: Sequence[int], only: Optional[Sequence[int]] = None) -> Dict[int, np.ndarray]:
        """Mask 1+2 of one object (stabilised SAM 3.1 core + its brush corrections) on `frames`; frames outside its life
        range = empty. ValueError when it has no core there."""
        obj = self.store.get(name)
        keys = self.keys(name)
        fr = self._visible(name, frames)
        empty = np.zeros((self.h, self.w), bool)
        if not fr:
            return {f: empty for f in frames}
        try:
            core, soft = self.core_with_soft(name, fr, keys, core_stabilize_on(obj), only=only)
        except FileNotFoundError as e:
            raise ValueError(f"„{name}” (część grupy): {e} – policz jej rdzeń (etap 1)")
        zres = self.apply_zones(name, fr, core, keys, probs=soft, kinds=("brush",))
        m = zres.core if zres else core
        return {f: m.get(f, empty) for f in frames}

    def _mask12_disk(self, name: str, f: int) -> Optional[np.ndarray]:
        """The mask 1+2 of frame f from core_fix/ (written by stage 1 / „Zastosuj poprawki”) when it is current for
        `name` and every member of its group (a group: joined with the seam as group_core); None = compute it.
        A group whose parent has its own brush zones is recomputed (group_core applies them once more on the whole)."""
        from engine.stages import core_fix_state, zone_dicts
        if self._is_group(name):   # the composition is read from disk anyway (members' results)
            try:
                return self.group_core(name, [f])[f]
            except (OSError, ValueError):
                return None
        members = self.group_members(name)
        if members and zone_dicts(self.store.dir(name), ("brush",)):
            return None
        cs = []
        for m in members or [name]:
            try:
                if not core_fix_state(self.store, m)[1]:
                    return None
            except (OSError, ValueError):
                return None
            im = cv2.imread(str(self.store.dir(m) / "core_fix" / f"c_{f:04d}.png"), cv2.IMREAD_GRAYSCALE)
            if im is None or im.shape != (self.h, self.w):
                return None
            cs.append(im > 127)
        if not members:
            return cs[0]
        from engine.export import seam_px, seamless_union
        return seamless_union([c.astype(np.float32) for c in cs], cs, gap_px=seam_px(self.store.get(name))) > 0.5

    def write_mask12(self, name: str, frames: Sequence[int], progress_cb=None) -> Optional[Dict[str, Any]]:
        """After the SAM 3.1 core (stage 1, 2026-10-22): the mask 1+2 (stabilised core) written to core_fix/ when the
        object has no brush corrections – with corrections that is „▶▶ Zastosuj poprawki” (stage 2) as before, and
        only the stabilised core goes to its cache (stabilized_core, read by stages 2 / 3 / 4 / 5 / 7)."""
        from engine.stages import zone_dicts
        if zone_dicts(self.store.dir(name), ("brush",)):
            obj = self.store.get(name)
            if core_stabilize_on(obj):
                fr = self._visible(name, frames)
                if self.loader.frames is None:
                    self.loader.frames = list(fr)
                self.core_with_soft(name, fr, self.keys(name), True)
            return None
        return self.build_core_fix(name, frames, progress_cb)

    def group_core(self, name: str, frames: Sequence[int], only: Optional[Sequence[int]] = None) -> Dict[int, np.ndarray]:
        """The whole of a group (user decision 2026-10-15): masks 1+2 of the parent and its parts joined with the contact
        seam filled (the group's seam_px, engine/export.seamless_union – the same rule as `<parent>_full`)."""
        from engine.export import seam_px, seamless_union
        if self._is_group(name):
            # the group entity's input = its composition (the members' „Do grupy z:” alphas with the seams, engine/groups)
            # thresholded – the mask the whole is recomputed from (PLAN_GROUP_COMPOSE step 4)
            from engine.groups import group_alpha_loader
            load = group_alpha_loader(self.store, name, self.w, self.h)
            fr = list(frames)
            if len(fr) < 2:
                return {f: load(f) > 0.5 for f in fr}
            # frames side by side (2026-11-30: the members' EXR reads + the seam union of a 6K group took ~1.2 s a frame
            # on one core); the loader keeps its own per-frame cache (engine/groups._CACHE, locked)
            from concurrent.futures import ThreadPoolExecutor
            from engine.qa import default_workers
            with ThreadPoolExecutor(max_workers=max(1, min(8, len(fr), default_workers()))) as ex:
                return dict(zip(fr, ex.map(lambda f: load(f) > 0.5, fr)))
        members = self.group_members(name) or [name]
        if only is not None and len(members) > 1:   # a preview: the members side by side (cv2 releases the GIL)
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=len(members)) as ex:
                masks = list(ex.map(lambda m: self._mask12(m, frames, only), members))
        else:
            masks = [self._mask12(m, frames, only) for m in members]
        gap = seam_px(self.store.get(name))
        out = {}
        for f in frames:
            cs = [mk[f] for mk in masks]
            out[f] = seamless_union([c.astype(np.float32) for c in cs], cs, gap_px=gap) > 0.5
        return out

    def _stage_core(self, name: str, frames: Sequence[int], obj: Dict[str, Any], keys: Dict[int, np.ndarray]):
        """(core, soft, members) the stages 3 / 4 start from: a group -> its whole (soft maps off: they belong to the
        parent alone); else the (stabilised) SAM 3.1 core of the object. The brush corrections are applied by the caller
        (apply_zones, idempotent on the whole)."""
        members = self.group_members(name)
        if members:
            return self.group_core(name, frames), {}, members
        core, soft = self.core_with_soft(name, frames, keys, core_stabilize_on(obj))
        return core, soft, None

    def _work_segments(self, name: str, frames: Sequence[int]) -> List[CropSegment]:
        """Crop segments stages 3 / 4 compute in: the object's own, for a group grown to cover its parts' crops too
        (engine.crop.group_segments)."""
        segs = self._segments_in(name, frames)
        members = self.group_members(name)
        if not members:
            return segs
        from engine.crop import group_segments
        base = self._group_base(name) if self._is_group(name) else name
        others = []
        for n in [m for m in members if m != base]:
            try:
                others.append(self._edge_segments(n))
            except FileNotFoundError:
                pass
        return group_segments(segs, others, self.w, self.h)

    def _crop_outside(self, segs, frames: Sequence[int], core: Dict[int, np.ndarray]) -> int:
        """Pixels of `core` outside every crop segment covering the frame (a part of a group reaching out of the
        parent's crops is cut there – reported, the crops come from the parent's keys)."""
        n = 0
        for f in frames:
            cover = np.zeros((self.h, self.w), bool)
            for s in segs:
                if s.first <= f <= s.last:
                    x, y, side, _ = s.crop
                    cover[max(0, y):y + side, max(0, x):x + side] = True
            n += int((core[f] & ~cover).sum())
        return n

    def core_base_run(self, name: str, frames: Sequence[int], progress_cb=None, force: bool = False) -> str:
        """The mask 1+2 (+ the shrink / grow slider, exactly the core the edge pass would get) written as a version
        runs/v### (stage "core": alpha = alpha_base = the hard mask, crops of the object's segments) – the base of
        ViTMatte on 1+2 (vitmatte_base = core). Reused while current (tool.stage_runs.core_base); not made active."""
        from engine.refine import write_alpha_exr
        from engine.stages import mask_sig, settings_sig, stage_run
        from engine.workarea import intervals_from_frames
        cur, ok, _ = stage_run(self.store, name, "core_base")
        if cur and ok and not force:
            return cur
        obj = self.store.get(name)
        frames = self._visible(name, frames)
        keys = self.keys(name)
        if self.loader.frames is None:
            self.loader.frames = list(frames)
        core, soft, members = self._stage_core(name, frames, obj, keys)
        zres = self.apply_zones(name, frames, core, keys, probs=soft, kinds=("brush",))
        core2 = self._shifted_core(zres.core if zres else core, obj, keys, zres)
        segs = self._work_segments(name, frames) if members else self._segments_in(name, frames)
        run_dir = next_run_dir(self.store.dir(name))
        n = 0
        for seg in segs:
            sf = [f for f in frames if seg.first <= f <= seg.last]
            for f in sf:
                n += 1
                job_progress("Rdzeń + poprawki jako wersja", n, len(frames))
                c = (extract_crop(core2[f].astype(np.float32), seg) > 0.5).astype(np.float32)
                write_alpha_exr(run_dir / "alpha" / seg.seg_id / f"a_{f:04d}.exr", c)
                job_thumb(f, c, seg.crop)
                write_alpha_exr(run_dir / "alpha_base" / seg.seg_id / f"a_{f:04d}.exr", c)
                cd = run_dir / "core" / seg.seg_id
                cd.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(cd / f"c_{f:04d}.png"), (c > 0.5).astype(np.uint8) * 255)
        rj = {"schema": "matte_desk/run@1.0", "run": run_dir.name, "edge_mode": "core_fix", "stage": "core",
              "frames": [int(frames[0]), int(frames[-1])], "segments_def": [s.to_dict() for s in segs],
              "core_stabilize": core_stabilize_on(obj), "core_fix_sig": mask_sig(self.store, name),
              **({"plates_skipped": self.plates_skipped} if self.plates_skipped else {}),
              "settings_sig": settings_sig(obj), "created_at": datetime.now().isoformat(timespec="seconds")}
        if members:
            rj.update(group=members, group_seam_px=seam_px(self.store.get(name)),
                      group_outside_crop_px=self._crop_outside(segs, frames, core2))
        if self._life(name) is not None:
            rj["coverage"] = intervals_from_frames(frames)
        held = self.core_pictures(name).within(frames)
        if held:
            rj["held"] = held
        write_run_json(run_dir, rj)
        self.store.update(name, tool={"stage_runs": {**(self.store.get(name)["tool"].get("stage_runs") or {}),
                                                     "core_base": run_dir.name}})
        if progress_cb:
            progress_cb("Rdzeń + poprawki jako wersja", len(frames), len(frames))
        return run_dir.name

    def ltx_guides(self, name: str, seg: CropSegment, frames: Sequence[int], core2: Dict[int, np.ndarray],
                   others: Dict[int, np.ndarray], guide: str) -> List[np.ndarray]:
        """Guide crops of stage LTX-2.5 (engine/ltx_alpha.py): the plate-to-mask crop as it is ("plain"), with the other
        objects painted out ("isolate") or also the surroundings defocused ("steer")."""
        return [self.ltx_guide(f, seg, core2, others, guide) for f in frames]

    def ltx_guide(self, f: int, seg: CropSegment, core2: Dict[int, np.ndarray], others: Dict[int, np.ndarray],
                  guide: str) -> np.ndarray:
        """One frame of ltx_guides (thread-safe: the loader locks its cache)."""
        from engine.ltx_alpha import isolate_guide
        img = self.loader.crop(f, seg, 1.0)
        if guide != "plain":
            sel = extract_crop(core2[f].astype(np.float32), seg)
            oth = extract_crop(others[f].astype(np.float32), seg) if f in others else None
            img = isolate_guide(img, sel, oth, steer=guide == "steer")
        return img

    def ltx_mask(self, name: str, frames: Sequence[int], s: Dict[str, Any], core12: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
        """The mask that limits / guides LTX-2.5 (user request 2026-10-16, setting mask_source): the mask 1+2 (`core12`,
        a group = its whole) or the result of stage 3 / 4 (alpha > 0.5; must exist)."""
        src = s.get("mask_source", "core")
        if src == "core":
            return core12
        from engine.export import run_alpha_loader
        from engine.stages import stage_run
        import re
        if re.fullmatch(r"v\d{3,}", src):   # a version of stage Eksperymenty (later stages may use it; LTX never feeds stage 5 back)
            rjp = self.store.dir(name) / "runs" / src / "run.json"
            if not rjp.exists():
                raise ValueError(f"Maska LTX-2.5 = wersja {src} – nie ma jej (usunięta?); wybierz inną maskę")
            if json.loads(rjp.read_text(encoding="utf-8")).get("stage") != "experiment":
                raise ValueError(f"Maska LTX-2.5 = wersja {src}: tylko wersje z Eksperymentów (wyniki etapów 3 / 4 wybierz po nazwie etapu)")
            run = src
        else:
            run, _, _ = stage_run(self.store, name, src)
        if not run:
            raise ValueError(f"Maska LTX-2.5 = wynik {'MatAnyone2' if src == 'matanyone' else 'ViTMatte'} – brak tego wyniku; "
                             "policz etap albo wybierz rdzeń + poprawki")
        ld = run_alpha_loader(self.store.dir(name), run, self.w, self.h)
        return {f: ld(f) > 0.5 for f in frames}

    def ltx_others(self, name: str, frames: Sequence[int], members: Sequence[str]) -> Dict[int, np.ndarray]:
        """Union of the masks 1+2 of every other object of the project (painted out of the LTX-2.5 guide); objects without
        a core are skipped."""
        acc: Dict[int, np.ndarray] = {}
        for o in self.store.list():
            if o["name"] in members:
                continue
            try:
                m = self._mask12(o["name"], frames)
            except (ValueError, FileNotFoundError, KeyError):
                continue
            for f in frames:
                acc[f] = (acc[f] | m[f]) if f in acc else m[f].copy()
        return acc

    def ltx_run(self, name: str, frames: Sequence[int], settings: Optional[Dict[str, Any]] = None,
                progress_cb=None, models: Optional[Dict[str, str]] = None, cond_path: Optional[str] = None) -> str:
        """Stage „LTX-2.5 Alpha-Gen” (user decision 2026-10-16, a stage of its own before the export): LTX-2.5 IC-LoRA
        Alpha-Gen on every crop segment of the object, guided by the plate-to-mask crop (other objects painted out),
        limited to the object by its mask 1+2 -> a version runs/v### (stage "ltx", alpha = alpha_base) ->
        tool.stage_runs.ltx. A group (parent + parts) is computed as a whole, as in stages 3 / 4."""
        import time
        from engine.ltx_alpha import AlphaGen, finish, object_settings, settings_sig as ltx_sig
        from engine.refine import write_alpha_exr
        from engine.stages import mask_sig, settings_sig
        from engine.workarea import intervals_from_frames
        t0 = time.time()
        obj = self.store.get(name)
        s = settings or object_settings(obj)
        frames = self._visible(name, frames)
        keys = self.keys(name)
        if self.loader.frames is None:
            self.loader.frames = list(frames)
        core, soft, members = self._stage_core(name, frames, obj, keys)
        zres = self.apply_zones(name, frames, core, keys, probs=soft, kinds=("brush",))
        # the mask 1+2 as it is (2026-10-16: no MatAnyone shrink / grow slider here – LTX has its own region sliders),
        # or the result of stage 3 / 4 (mask_source); a group = its whole, in the members' crops
        core2 = self.ltx_mask(name, frames, s, zres.core if zres else core)
        others = self.ltx_others(name, frames, members or [name]) if s["guide"] != "plain" else {}
        segs = self._work_segments(name, frames) if members else self._segments_in(name, frames)
        pts_at = self.band_points_fn(name, s["band"], frames)   # CoTracker3 tracking awaited before the release
        # the 22B model needs ~22.5 GB of a 24 GB card: what Comfy (SAM 3.1, MatAnyone2…) and our workers (Sapiens2,
        # CoTracker3) still held pushed 10.1 GB into shared RAM (Woman_01 2026-10-26)
        from engine.gpu_manager import before_stage
        before_stage("comfy", self.client, "LTX-2.5 Alpha-Gen")
        gen = AlphaGen(self.client, self.work / "comfy_io", s, models=models,
                       progress=lambda t, d, n: job_progress(t, d, n), cond_path=cond_path)
        crop_pts = lambda f, seg: crop_points(pts_at, f, seg)   # noqa: E731
        run_dir = next_run_dir(self.store.dir(name))
        # 2026-11-30: the guides of the next segment are made and the results of the previous one written while
        # ComfyUI computes (engine/comfy_io.pipelined); the frames of a segment are written side by side – the same
        # calls per frame -> the same files
        from concurrent.futures import ThreadPoolExecutor
        from engine.comfy_io import pipelined
        from engine.qa import default_workers
        # held frames: the model still gets EVERY frame – on the different ones only its matte was worse (SH180_010,
        # 2026-12-26, docs/FUTURE_MODULES.md 7); one matte per picture afterwards (_spread)
        items = [(seg, chunk) for seg in segs
                 for chunk in contiguous_chunks([f for f in frames if seg.first <= f <= seg.last]) if chunk]

        def prepare(it):
            seg, chunk = it
            return gen.prepare([lambda f=f: self.ltx_guide(f, seg, core2, others, s["guide"]) for f in chunk],
                               size=(seg.side, seg.side))

        def run(it, prep):
            seg, chunk = it
            k = items.index(it)
            job_progress(f"LTX-2.5: kadr {seg.seg_id} ({k + 1}/{len(items)})", k, len(items))
            return gen.run_prepared(f"{name}_{seg.seg_id}_{chunk[0]}", prep)

        def frame(seg, f, ent):
            m = gen.assemble(ent, (seg.side, seg.side))
            cc = extract_crop(core2[f].astype(np.float32), seg)
            a = finish(m, cc, s, crop_pts(f, seg))
            write_alpha_exr(run_dir / "alpha" / seg.seg_id / f"a_{f:04d}.exr", a)
            job_thumb(f, a, seg.crop)
            write_alpha_exr(run_dir / "alpha_base" / seg.seg_id / f"a_{f:04d}.exr", a)
            write_alpha_exr(run_dir / "ltx_raw" / seg.seg_id / f"a_{f:04d}.exr", m)
            cd = run_dir / "core" / seg.seg_id
            cd.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(cd / f"c_{f:04d}.png"), (cc > 0.5).astype(np.uint8) * 255)

        def finish_seg(it, ents):
            seg, chunk = it
            list(pool.map(lambda a: frame(seg, a[0], a[1]), list(zip(chunk, ents))))
        with ThreadPoolExecutor(max_workers=max(1, min(8, default_workers()))) as pool:
            pipelined(items, prepare, run, finish_seg)
        rj = {"schema": "matte_desk/run@1.0", "run": run_dir.name, "edge_mode": "ltx", "stage": "ltx",
              "frames": [int(frames[0]), int(frames[-1])], "segments_def": [sg.to_dict() for sg in segs],
              "core_stabilize": core_stabilize_on(obj), "core_fix_sig": mask_sig(self.store, name),
              **({"plates_skipped": self.plates_skipped} if self.plates_skipped else {}),
              "settings_sig": settings_sig(obj), "ltx": s, "ltx_sig": ltx_sig(s), "ltx_batches": gen.log, "exposure": self.exposure,
              "seconds": round(time.time() - t0, 1), "created_at": datetime.now().isoformat(timespec="seconds")}
        if members:
            rj.update(group=members, group_seam_px=seam_px(obj),
                      group_outside_crop_px=self._crop_outside(segs, frames, core2))
        if self._life(name) is not None:
            rj["coverage"] = intervals_from_frames(frames)
        write_run_json(run_dir, rj)
        self._spread(run_dir, segs, frames, self.core_pictures(name))
        self.store.update(name, tool={"stage_runs": {**(self.store.get(name)["tool"].get("stage_runs") or {}),
                                                     "ltx": run_dir.name}})
        if progress_cb:
            progress_cb("LTX-2.5 Alpha-Gen", len(frames), len(frames))
        from engine.clearfix import after_stage   # „Popraw clear plate'em” (2026-12-14)
        return after_stage(self, name, "ltx", run_dir.name)

    def run_referenced(self, name: str, run: str) -> bool:
        """Something builds on this version: the active run, another version (applied_from / base_run / refinished_from /
        LTX-2.5 mask), a stage result other than the one being redone, or the object's last export (outputs.json)."""
        obj = self.store.get(name)
        tool = obj.get("tool") or {}
        if tool.get("active_run") == run:
            return True
        od = self.store.dir(name)
        for rj_p in (od / "runs").glob("v*/run.json"):
            if rj_p.parent.name == run:
                continue
            try:
                rj = json.loads(rj_p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if run in (rj.get("applied_from"), rj.get("base_run"), rj.get("refinished_from"),
                       (rj.get("ltx") or {}).get("mask_source")):
                return True
        try:
            out = json.loads((self.work / "outputs.json").read_text(encoding="utf-8"))
            if any(e.get("name") == name and e.get("version") == run for e in out.get("objects", [])):
                return True
        except (OSError, ValueError):
            pass
        return False

    def _refinish_dir(self, name: str, src: str, srj: Dict[str, Any], auto: bool) -> Tuple[Path, str]:
        """(run_dir, refinished_from) for „sliders on the result”. `auto` (sliders applied by themselves, user decision
        2026-10-17): the previous automatic sliders version is overwritten in place – one version per model run, not one
        per slider move – unless something builds on it (then a new version, the old one untouched). The raw model
        matte is copied into the version, so overwriting never loses it."""
        od = self.store.dir(name)
        if auto and srj.get("auto_refinish") and srj.get("refinished_from") and not self.run_referenced(name, src):
            return od / "runs" / src, srj["refinished_from"]
        return next_run_dir(od), src

    def ltx_refinish(self, name: str, frames: Sequence[int], settings: Optional[Dict[str, Any]] = None,
                     progress_cb=None, auto: bool = False) -> str:
        """„Zastosuj suwaki na wynik” of stage LTX-2.5 (2026-10-16): the RAW LTX-2.5 mattes of the current LTX-2.5 version
        (runs/<v>/ltx_raw) limited again with the current region / mask settings -> a new version, no model run."""
        import time
        from engine.export import run_alpha_loader
        from engine.ltx_alpha import finish, object_settings, settings_sig as ltx_sig
        from engine.refine import write_alpha_exr
        from engine.stages import mask_sig, settings_sig
        from engine.workarea import intervals_from_frames
        t0 = time.time()
        obj = self.store.get(name)
        s = settings or object_settings(obj)
        src = (obj.get("tool") or {}).get("stage_runs", {}).get("ltx")
        od = self.store.dir(name)
        from engine.clearfix import source_run
        src = source_run(od, src)          # the model's version, never its clear plate correction
        if not src or not (od / "runs" / src / "ltx_raw").exists():
            raise ValueError("brak wyniku LTX-2.5 z surową alfą – najpierw „▶ Policz LTX-2.5”")
        srj = json.loads((od / "runs" / src / "run.json").read_text(encoding="utf-8"))
        segs = [CropSegment.from_dict(d) for d in srj["segments_def"]]
        lo, hi = srj["frames"]
        frames = [f for f in self._visible(name, frames) if lo <= f <= hi]
        keys = self.keys(name)
        if self.loader.frames is None:
            self.loader.frames = list(frames)
        core, soft, members = self._stage_core(name, frames, obj, keys)
        zres = self.apply_zones(name, frames, core, keys, probs=soft, kinds=("brush",))
        mask = self.ltx_mask(name, frames, s, zres.core if zres else core)
        raw = run_alpha_loader(od, src, self.w, self.h, sub="ltx_raw")
        pts_at = self.band_points_fn(name, s["band"], frames)
        run_dir, from_run = self._refinish_dir(name, src, srj, auto)
        n = 0
        for seg in segs:
            for f in [x for x in frames if seg.first <= x <= seg.last]:
                n += 1
                job_progress("LTX-2.5: suwaki na wynik", n, len(frames))
                m = extract_crop(raw(f).astype(np.float32), seg)
                cc = extract_crop(mask[f].astype(np.float32), seg)
                a = finish(m, cc, s, crop_points(pts_at, f, seg))
                write_alpha_exr(run_dir / "alpha" / seg.seg_id / f"a_{f:04d}.exr", a)
                job_thumb(f, a, seg.crop)
                write_alpha_exr(run_dir / "alpha_base" / seg.seg_id / f"a_{f:04d}.exr", a)
                write_alpha_exr(run_dir / "ltx_raw" / seg.seg_id / f"a_{f:04d}.exr", m)
                cd = run_dir / "core" / seg.seg_id
                cd.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(cd / f"c_{f:04d}.png"), (cc > 0.5).astype(np.uint8) * 255)
        rj = {"schema": "matte_desk/run@1.0", "run": run_dir.name, "edge_mode": "ltx", "stage": "ltx",
              "frames": [int(frames[0]), int(frames[-1])], "segments_def": srj["segments_def"],
              "core_stabilize": core_stabilize_on(obj), "core_fix_sig": mask_sig(self.store, name),
              **({"plates_skipped": self.plates_skipped} if self.plates_skipped else {}),
              "settings_sig": settings_sig(obj), "ltx": s, "ltx_sig": ltx_sig(s), "ltx_batches": srj.get("ltx_batches"),
              "exposure": srj.get("exposure") or "",      # the raw alpha was computed from that picture
              "refinished_from": from_run, "auto_refinish": bool(auto), "seconds": round(time.time() - t0, 1),
              "created_at": datetime.now().isoformat(timespec="seconds")}
        for k in ("group", "group_seam_px", "group_outside_crop_px", "coverage", "held"):
            if k in srj:
                rj[k] = srj[k]
        if "coverage" not in rj and self._life(name) is not None:
            rj["coverage"] = intervals_from_frames(frames)
        write_run_json(run_dir, rj)
        self.store.update(name, tool={"stage_runs": {**(self.store.get(name)["tool"].get("stage_runs") or {}),
                                                     "ltx": run_dir.name}})
        if progress_cb:
            progress_cb("LTX-2.5: suwaki na wynik", len(frames), len(frames))
        from engine.clearfix import after_stage   # „Popraw clear plate'em” (2026-12-14)
        return after_stage(self, name, "ltx", run_dir.name)

    def ltx_frame_preview(self, name: str, f: int, s: Dict[str, Any],
                          span: Optional[Sequence[int]] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """LTX-2.5 palette, live (2026-10-16): (band u8 – 128 kept region / 255 forced 1, the LTX-2.5 alpha of the current LTX-2.5
        version re-limited with `s` or None without one). Mask 1+2 = the members' masks + seam (fast, as the zone
        previews), or the stage 3 / 4 result (mask_source). `span` = the frames the band points are tracked over (the
        run's span: the points as the run places them, 2026-11-24); None = this frame only (no tracking)."""
        from engine.export import run_alpha_loader
        from engine.ltx_alpha import band_u8, finish
        mask = self.ltx_mask(name, [f], s, self.preview_core(name, [f]))[f]
        pf = self.band_points_fn(name, s["band"], list(span) if span else [f], only=[f])
        pts = pf(f) if pf else None
        alpha = None
        src = (self.store.get(name).get("tool") or {}).get("stage_runs", {}).get("ltx")
        od = self.store.dir(name)
        if src and (od / "runs" / src / "ltx_raw").exists():
            try:
                raw = run_alpha_loader(od, src, self.w, self.h, sub="ltx_raw")(f)
                alpha = finish(raw, mask.astype(np.float32), s, pts)
            except (OSError, KeyError, ValueError):
                alpha = None
        return band_u8(mask, s, pts), alpha

    # ------------------------------------------------------------------ stage „VideoMaMa” (engine/videomama.py)
    def vmm_base(self, name: str, frames: Sequence[int], s: Dict[str, Any],
                 core12: Dict[int, np.ndarray]) -> Tuple[Dict[int, np.ndarray], Optional[str]]:
        """Base of stage VideoMaMa (setting `base`): ({frame: full-frame alpha 0..1}, stage-3 run or None). "core" = the
        mask 1+2 (`core12`, a group = its whole); "matanyone" = the current stage-3 version (must be valid).
        The mapping makes each frame when it is asked for (plan docs/PLAN_EDGE_SPEED.md section 11: a dict of every
        frame as float32 was 33 MB x frames on a 4K shot); the same values as before."""
        if s["base"] == "core":
            return _FrameMap(frames, lambda f: core12[f].astype(np.float32)), None
        from engine.export import run_alpha_loader
        from engine.stages import stage_run
        run, ok, why = stage_run(self.store, name, "matanyone")
        if not run or not ok:
            raise ValueError("Baza VideoMaMa = wynik MatAnyone2 (etap 3) – " + (why or "brak tego wyniku") +
                             "; przelicz MatAnyone2 albo wybierz bazę „rdzeń + poprawki”")
        ld = run_alpha_loader(self.store.dir(name), run, self.w, self.h)
        return _FrameMap(frames, lambda f: ld(f).astype(np.float32)), run

    def _vmm_frame(self, run_dir: Path, seg: CropSegment, f: int, raw, base, guide, s: Dict[str, Any],
                   pts_at=None) -> Dict[str, float]:
        """One frame of stage 4 in a pool thread: `raw` / `base` / `guide` give the raw matte crop, the full-frame base
        and the guide crop on demand (read in the thread); composed + written by _vmm_write -> its step timings."""
        import time
        st: Dict[str, float] = {}
        t = time.perf_counter()
        r = raw()
        t = _tick(st, "read_vmm_raw", t)
        bc, gc = extract_crop(base(), seg), guide()
        _tick(st, "base_crop", t)
        self._vmm_write(run_dir, seg, f, r, bc, gc, s, pts_at, timings=st)
        return st

    def _vmm_write(self, run_dir: Path, seg: CropSegment, f: int, raw: np.ndarray, base_c: np.ndarray,
                   guide_c: np.ndarray, s: Dict[str, Any], pts_at=None,
                   timings: Optional[Dict[str, float]] = None) -> None:
        import time
        from engine.refine import write_alpha_exr
        from engine.videomama import compose, inset_w
        tm = timings if timings is not None else {}
        t = time.perf_counter()
        pts = crop_points(pts_at, f, seg)
        a = compose(base_c, raw, s["reach_px"], inset_w(s), s.get("feather_px", 0.0), s.get("outer_feather_px", 0.0), pts,
                    in_unit=s["inset_px"])
        t = _tick(tm, "compose", t)            # band geometry + feathers (videomama.compose -> bandsys.compose)
        write_alpha_exr(run_dir / "alpha" / seg.seg_id / f"a_{f:04d}.exr", a)
        job_thumb(f, a, seg.crop)
        t = _tick(tm, "write_alpha", t)
        # alpha_base = the same alpha (a VideoMaMa version has no zones): a hard link of the file instead of encoding
        # it a second time, as stage 3 does (plan docs/PLAN_EDGE_SPEED.md section 11); a copy where links fail
        _link_or_copy(run_dir / "alpha" / seg.seg_id / f"a_{f:04d}.exr", run_dir / "alpha_base" / seg.seg_id / f"a_{f:04d}.exr")
        t = _tick(tm, "write_alpha_base", t)
        write_alpha_exr(run_dir / "vmm_raw" / seg.seg_id / f"a_{f:04d}.exr", raw)
        t = _tick(tm, "write_vmm_raw", t)
        cd = run_dir / "core" / seg.seg_id
        cd.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(cd / f"c_{f:04d}.png"), (guide_c > 0.5).astype(np.uint8) * 255)
        _tick(tm, "write_core_png", t)

    def _vmm_run_json(self, run_dir: Path, name: str, obj: Dict[str, Any], frames: Sequence[int], segs: Sequence[CropSegment],
                      s: Dict[str, Any], base_run: Optional[str], log: Any, t0: float, members: Any,
                      core2: Optional[Dict[int, np.ndarray]] = None, extra: Optional[Dict[str, Any]] = None) -> None:
        import time
        from engine.stages import mask_sig, settings_sig
        from engine.videomama import model_sig, settings_sig as vmm_sig
        from engine.workarea import intervals_from_frames
        rj = {"schema": "matte_desk/run@1.0", "run": run_dir.name, "edge_mode": "videomama", "stage": "videomama",
              "frames": [int(frames[0]), int(frames[-1])], "segments_def": [sg.to_dict() for sg in segs],
              "core_stabilize": core_stabilize_on(obj), "core_fix_sig": mask_sig(self.store, name),
              **({"plates_skipped": self.plates_skipped} if self.plates_skipped else {}),
              "settings_sig": settings_sig(obj), "videomama": {k: v for k, v in s.items()},
              "vmm_sig": vmm_sig(s), "vmm_model_sig": model_sig(s), "base": s["base"], "applied_from": base_run,
              "vmm_batches": log, "exposure": self.picture(name, "edge").tag, "seconds": round(time.time() - t0, 1),
              "created_at": datetime.now().isoformat(timespec="seconds"), **(extra or {})}
        if members:
            rj.update(group=members, group_seam_px=seam_px(obj))
            if core2 is not None:
                rj["group_outside_crop_px"] = self._crop_outside(segs, frames, core2)
        if self._life(name) is not None and "coverage" not in rj:
            rj["coverage"] = intervals_from_frames(frames)
        write_run_json(run_dir, rj)
        self.store.update(name, tool={"stage_runs": {**(self.store.get(name)["tool"].get("stage_runs") or {}),
                                                     "videomama": run_dir.name}})

    def vmm_run(self, name: str, frames: Sequence[int], models_dir: Optional[Path], settings: Optional[Dict[str, Any]] = None,
                progress_cb=None) -> str:
        """Stage „VideoMaMa” (user decision 2026-10-16, between MatAnyone2 and ViTMatte): VideoMaMa on every crop segment,
        guided by the mask 1+2, put over the base (mask 1+2 or the stage-3 result) -> runs/v### (stage "videomama",
        raw matte in vmm_raw/) -> tool.stage_runs.videomama. A group (parent + parts) is computed as a whole."""
        import time
        from concurrent.futures import ThreadPoolExecutor
        from engine.qa import default_workers
        from engine.videomama import VideoMaMa, object_settings
        t0 = time.time()
        # plan docs/PLAN_EDGE_SPEED.md A6b for stage 4 (2026-10-29): wall seconds per phase -> run.json "timings"
        tm: Dict[str, float] = {}
        t_all = tq = time.perf_counter()
        obj = self.store.get(name)
        s = settings or object_settings(obj)
        frames = self._visible(name, frames)
        keys = self.keys(name)
        if self.loader.frames is None:
            self.loader.frames = list(frames)
        pic = self.picture(name, "edge")
        core, soft, members = self._stage_core(name, frames, obj, keys)
        tq = _tick(tm, "prep_core", tq)
        zres = self.apply_zones(name, frames, core, keys, probs=soft, kinds=("brush",))
        core2 = zres.core if zres else core
        tq = _tick(tm, "prep_brush", tq)       # mask 1+2 = core + brush corrections
        base, base_run = self.vmm_base(name, frames, s, core2)
        tq = _tick(tm, "prep_base", tq)
        segs = self._work_segments(name, frames) if members else self._segments_in(name, frames)
        pts_at = self.band_points_fn(name, s["band"], frames)   # CoTracker3 tracking awaited before the release
        tq = _tick(tm, "prep_band_points", tq)
        # the VideoMaMa pipeline lives outside Comfy's model management: free what Comfy and our workers hold
        from engine.gpu_manager import before_stage
        before_stage("comfy", self.client, "VideoMaMa")
        tq = _tick(tm, "gpu_free", tq)
        gen = VideoMaMa(self.client, self.work / "comfy_io", s, models_dir, progress=lambda t, d, n: job_progress(t, d, n))
        run_dir = next_run_dir(self.store.dir(name))
        steps: Dict[str, float] = {}
        from engine.comfy_io import pipelined
        from engine.videomama import assemble
        # held frames: the model and the writes on the different pictures only, the copies get the same files (_spread)
        P = self.core_pictures(name)
        items = [(seg, chunk) for seg in segs
                 for chunk in contiguous_chunks([f for f in P.reps(frames) if seg.first <= f <= seg.last], P.of) if chunk]
        guide = lambda f, sg: extract_crop(core2[f].astype(np.uint8), sg)   # > 0.5 = the mask (no float32 copy)

        def prepare(it):        # helper thread, one segment ahead: plate crops + guides at the model's size
            seg, chunk = it
            t = time.perf_counter()
            p = gen.prepare([lambda f=f: pic.crop(f, seg, 1.0) for f in chunk],
                            [lambda f=f: guide(f, seg) for f in chunk], size=(seg.side, seg.side))
            _tick(tm, "model_inputs_threads", t)
            return p

        def run(it, prep):      # this thread: the ComfyUI prompt(s) of the segment
            seg, chunk = it
            k = items.index(it)
            job_progress(f"VideoMaMa: kadr {seg.seg_id} ({k + 1}/{len(items)})", k, len(items))
            t = time.perf_counter()
            r = gen.run_prepared(f"{name}_{seg.seg_id}_{chunk[0]}", prep)
            _tick(tm, "model", t)
            return r

        def finish(it, ent):    # helper thread, while the next prompt computes: the frames of the segment are independent
            seg, chunk = it     # -> matte at the crop size, band, writes in a thread pool (plan PLAN_EDGE_SPEED.md 11)
            t = time.perf_counter()
            for st in pool.map(lambda a: self._vmm_frame(run_dir, seg, a[0], lambda: assemble(a[1], seg.side, seg.side),
                                                         lambda: base[a[0]], lambda: guide(a[0], seg), s, pts_at),
                               list(zip(chunk, ent))):
                _merge_times(steps, st)
            _tick(tm, "write_frames_threads", t)
        # at most 8 frames composed at once: a 6832 px crop holds ~1.3 GB of arrays per frame, and one segment can have
        # 59 frames (SH160_170 stworek, 2026-12-01: ComfyUI ran out of RAM next to MatteDesk, Nuke)
        with ThreadPoolExecutor(max_workers=max(1, min(8, default_workers()))) as pool:
            pipelined(items, prepare, run, finish, timings=tm)
        tq = time.perf_counter()
        self._vmm_run_json(run_dir, name, obj, frames, segs, s, base_run, gen.log, t0, members, core2)
        self._spread(run_dir, segs, frames, P)
        _tick(tm, "run_json_state", tq)
        self._write_timings(run_dir, tm, t_all, len(frames), frame_steps=steps)
        if progress_cb:
            progress_cb("VideoMaMa", len(frames), len(frames))
        from engine.clearfix import after_stage   # „Popraw clear plate'em” (2026-12-14)
        return after_stage(self, name, "videomama", run_dir.name)

    def vmm_refinish(self, name: str, frames: Sequence[int], settings: Optional[Dict[str, Any]] = None,
                     progress_cb=None, auto: bool = False) -> str:
        """„Suwaki na wynik” of stage VideoMaMa: the RAW mattes of the current VideoMaMa version (vmm_raw/) put over the
        base again with the current base and band sliders -> a new version, no model run."""
        import time
        from concurrent.futures import ThreadPoolExecutor
        from engine.export import run_alpha_loader
        from engine.qa import default_workers
        from engine.videomama import model_sig, object_settings, sig_matches
        t0 = time.time()
        tm: Dict[str, float] = {}             # plan A6b (2026-10-29): run.json "timings"
        t_all = time.perf_counter()
        obj = self.store.get(name)
        s = settings or object_settings(obj)
        src = (obj.get("tool") or {}).get("stage_runs", {}).get("videomama")
        od = self.store.dir(name)
        from engine.clearfix import source_run
        src = source_run(od, src)          # the model's version, never its clear plate correction
        if not src or not (od / "runs" / src / "vmm_raw").exists():
            raise ValueError("brak wyniku VideoMaMa z surową alfą – najpierw „▶ Policz VideoMaMa”")
        srj = json.loads((od / "runs" / src / "run.json").read_text(encoding="utf-8"))
        if not sig_matches(model_sig, s, srj.get("vmm_model_sig")):
            raise ValueError("zmienione ustawienia modelu (rozdzielczość / paczki / zakładka) – trzeba „▶ Policz VideoMaMa”")
        segs = [CropSegment.from_dict(d) for d in srj["segments_def"]]
        lo, hi = srj["frames"]
        frames = [f for f in self._visible(name, frames) if lo <= f <= hi]
        keys = self.keys(name)
        if self.loader.frames is None:
            self.loader.frames = list(frames)
        tq = time.perf_counter()
        core, soft, members = self._stage_core(name, frames, obj, keys)
        tq = _tick(tm, "prep_core", tq)
        zres = self.apply_zones(name, frames, core, keys, probs=soft, kinds=("brush",))
        core2 = zres.core if zres else core
        tq = _tick(tm, "prep_brush", tq)
        base, base_run = self.vmm_base(name, frames, s, core2)
        tq = _tick(tm, "prep_base", tq)
        raw = run_alpha_loader(od, src, self.w, self.h, sub="vmm_raw")
        pts_at = self.band_points_fn(name, s["band"], frames)
        tq = _tick(tm, "prep_band_points", tq)
        run_dir, from_run = self._refinish_dir(name, src, srj, auto)
        n = 0
        steps: Dict[str, float] = {}
        tq = time.perf_counter()
        # frames independent: read the raw matte, compose, write – in a thread pool (plan section 11); the raw file of
        # a frame is read before that frame's own writes (an automatic version is rewritten in place)
        with ThreadPoolExecutor(max_workers=default_workers()) as pool:
            for seg in segs:
                sf = [x for x in frames if seg.first <= x <= seg.last]
                for st in pool.map(lambda f, sg=seg: self._vmm_frame(
                        run_dir, sg, f, lambda: extract_crop(raw(f).astype(np.float32), sg), lambda: base[f],
                        lambda: extract_crop(core2[f].astype(np.float32), sg), s, pts_at), sf):
                    n += 1
                    job_progress("VideoMaMa: suwaki na wynik", n, len(frames))
                    _merge_times(steps, st)
        tq = _tick(tm, "write_frames", tq)
        extra = {k: srj[k] for k in ("coverage", "held") if k in srj}
        extra["refinished_from"] = from_run
        extra["auto_refinish"] = bool(auto)
        tq = time.perf_counter()
        self._vmm_run_json(run_dir, name, obj, frames, segs, s, base_run, srj.get("vmm_batches"), t0,
                           srj.get("group"), None, {"exposure": srj.get("exposure") or "", **(extra or {})})   # the raw alpha's picture
        _tick(tm, "run_json_state", tq)
        self._write_timings(run_dir, tm, t_all, len(frames), frame_steps=steps)
        if progress_cb:
            progress_cb("VideoMaMa: suwaki na wynik", len(frames), len(frames))
        from engine.clearfix import after_stage   # „Popraw clear plate'em” (2026-12-14)
        return after_stage(self, name, "videomama", run_dir.name)

    def vmm_frame_preview(self, name: str, f: int, s: Dict[str, Any],
                          span: Optional[Sequence[int]] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """VideoMaMa palette, live: (band u8 – 128 = the band, 255 = the base deeper inside, the current VideoMaMa version's
        raw matte put over the base with `s`, or None without one). `span` = the frames the band points are tracked
        over (as ltx_frame_preview)."""
        from engine.export import run_alpha_loader
        from engine.videomama import band_u8, compose, inset_w
        core = self.preview_core(name, [f])
        base = self.vmm_base(name, [f], s, core)[0][f]
        pf = self.band_points_fn(name, s["band"], list(span) if span else [f], only=[f])
        pts = pf(f) if pf else None
        alpha = None
        src = (self.store.get(name).get("tool") or {}).get("stage_runs", {}).get("videomama")
        od = self.store.dir(name)
        if src and (od / "runs" / src / "vmm_raw").exists():
            try:
                raw = run_alpha_loader(od, src, self.w, self.h, sub="vmm_raw")(f)
                alpha = compose(base, raw, s["reach_px"], inset_w(s), s.get("feather_px", 0.0),
                                s.get("outer_feather_px", 0.0), pts, in_unit=s["inset_px"])
            except (OSError, KeyError, ValueError):
                alpha = None
        return band_u8(base, s, pts), alpha

    def build_core_fix(self, name: str, frames: Sequence[int], progress_cb=None) -> Dict[str, Any]:
        """Stage 2 „▶▶ Zastosuj poprawki” (user decision 2026-10-15): the mask 1+2 = SAM 3.1 core (stabilised as for the
        edge pass) + the brush corrections (zones params.source = brush, propagated by CoTracker3) on the shot ->
        <obj>/core_fix/c_####.png (full frames, 0 / 255) + core_fix.json {sig}. Exactly the core stage 3 (MatAnyone2)
        starts from (before the shrink / grow slider); the export source "rdzeń + poprawki"."""
        from engine.stages import core_fix_sig, zone_dicts
        from engine.workarea import intervals_from_frames
        obj = self.store.get(name)
        frames = self._visible(name, frames)
        keys = self.keys(name)
        if self.loader.frames is None:
            self.loader.frames = list(frames)
        core, soft = self.core_with_soft(name, frames, keys, core_stabilize_on(obj))
        zres = self.apply_zones(name, frames, core, keys, probs=soft, kinds=("brush",))
        fixed = zres.core if zres else core
        d = self.store.dir(name) / "core_fix"
        d.mkdir(parents=True, exist_ok=True)
        changed = 0
        for i, f in enumerate(frames):
            job_progress("Zapis rdzenia + poprawek", i + 1, len(frames))
            cv2.imwrite(str(d / f"c_{f:04d}.png"), fixed[f].astype(np.uint8) * 255)
            job_thumb(f, fixed[f])
            changed += int((fixed[f] != core[f]).sum())
        info = {"schema": "matte_desk/core_fix@1.0", "sig": core_fix_sig(self.store, name),
                "coverage": intervals_from_frames(frames), "changed_px": changed,
                "zones": [z["zone_id"] for z in zone_dicts(self.store.dir(name), ("brush",))],
                "created_at": datetime.now().isoformat(timespec="seconds")}
        write_json(d / "core_fix.json", info, indent=1)
        if progress_cb:
            progress_cb("Zastosuj poprawki", len(frames), len(frames))
        return info

    def finalize(self, name: str, frames: Sequence[int], edge_mode: Optional[str] = None, progress_cb=None,
                 stage: Optional[str] = None, preview_dir: Optional[Path] = None):
        """'Przelicz finalnie': one pass + the edge position report (qa.json -> edge). The edge correction is NOT
        applied automatically (Z27 pkt 1, user decision) – stage 4 shows the pieces and `apply_edge_fix` makes it
        a new version on demand.
        `stage="matanyone"` (stage 3 of the 2026-10-15 layout): edge mode MatAnyone2 on the mask 1+2 (SAM 3.1 core + brush
        corrections), WITHOUT the matte (ViTMatte) and threshold zones -> the base version stage 4 applies its zones on
        (alpha_base for every frame, tool.stage_runs.matanyone).
        `preview_dir` (stage preview, engine/stage_preview.py): the same edge pass written into that scratch folder –
        no version, no QA, nothing in the object state; returns {frame: full-frame alpha}."""
        import time
        from engine.gpu_manager import before_stage
        from engine.stages import mask_sig, settings_sig
        # plan docs/PLAN_EDGE_SPEED.md A6b for stage 3 (2026-10-29): wall seconds per phase -> run.json "timings"
        tm: Dict[str, float] = {}
        t_all = tq = time.perf_counter()
        pic = self.picture(name, "edge")
        before_stage("comfy", self.client, "MatAnyone2")
        tq = _tick(tm, "gpu_free", tq)
        obj = self.store.get(name)
        frames = self._visible(name, frames)      # object life range: only the visible frames are computed
        mode = "matanyone" if stage == "matanyone" else (edge_mode or obj.get("edge_mode", "auto"))
        if mode == "auto":
            mode = self.auto_edge_mode(name, frames)["mode"]
            obj = self.store.get(name)
            tq = _tick(tm, "auto_mode", tq)
        members = self.group_members(name) if stage == "matanyone" else None
        segs = self._work_segments(name, frames) if members else self._segments_in(name, frames)
        keys = self.keys(name)
        start = obj["tool"].get("start_frame") or min(keys)
        if self.loader.frames is None:
            self.loader.frames = list(frames)
        self._anchor_names = members or [name]
        if members:
            # a group (parent + parts, user decision 2026-10-15): MatAnyone on the whole – the masks 1+2 of every member
            # joined with the seam filled; the key frames carry the whole too
            gcore = self.group_core(name, frames)
            self._final_soft = {}
            zres = self.apply_zones(name, frames, gcore, keys, kinds=("brush",))
            self._band_ref = (name, zres.core if zres else gcore)
            core2 = self._shifted_core(zres.core if zres else gcore, obj, keys, zres)
            keys = {f: core2[f] for f in keys if f in core2}
        else:
            core2, zres = self._final_core(name, frames, obj, keys, kinds=("brush",) if stage == "matanyone" else None)
            keys = self._keys_with_brush(name, keys, core2)   # stage-2 corrections reach the key frames of the edge pass
        tq = _tick(tm, "prep_core", tq)        # mask 1+2: core (stabilised) + brush corrections, key frames
        attempts0 = int(obj["tool"].get("auto_attempts", 0))
        if preview_dir is not None:
            full, _, _, _ = self._finalize_once(name, obj, segs, frames, core2, keys, start, mode, progress_cb, zres,
                                                run_dir=preview_dir, with_qa=False)
            return full
        full, rep, run_dir, qa = self._finalize_once(name, obj, segs, frames, core2, keys, start, mode, progress_cb, zres,
                                                     timings=tm)
        tq = time.perf_counter()
        if stage == "matanyone":
            import shutil
            # every frame of the base version keeps its alpha_base (frames without a soft override: = alpha), so
            # stage 4 „Zastosuj na ujęcie” can lay the ViTMatte zones on it
            for seg in segs:
                for f in frames:
                    a, b = run_dir / "alpha" / seg.seg_id / f"a_{f:04d}.exr", run_dir / "alpha_base" / seg.seg_id / f"a_{f:04d}.exr"
                    if a.exists() and not b.exists():
                        b.parent.mkdir(parents=True, exist_ok=True)
                        try:
                            os.link(a, b)
                        except OSError:
                            shutil.copyfile(a, b)
            rj = run_dir / "run.json"
            d = json.loads(rj.read_text(encoding="utf-8"))
            d.update(stage="matanyone", core_fix_sig=mask_sig(self.store, name), settings_sig=settings_sig(obj),
                     aux_plates=self.aux_plates, exposure=pic.tag)
            if members:
                d.update(group=members, group_seam_px=seam_px(obj),
                         group_outside_crop_px=self._crop_outside(segs, frames, core2))
            write_json(rj, d, indent=2, ensure_ascii=False)
        tq = _tick(tm, "alpha_base_link", tq)
        # 7.8 pkt 1: edge position vs the plate -> report + saved measurements; backlit mode is never corrected
        job_progress("Raport krawędzi", 0, len(frames))
        edge_t: Dict[str, float] = {}
        edge = self.edge_report(segs, frames, full, core2, save_dir=run_dir / "edge", timings=edge_t)
        tq = _tick(tm, "edge_report", tq)
        fixable = bool(edge["n_fix"]) and mode != "backlit"
        qa.edge = {**qa.edge, "before": edge["median_abs"], "pieces_to_fix": edge["n_fix"], "corrected": False,
                   "fix_available": fixable, "pieces": edge["pieces"]}
        write_json(run_dir / "edge" / "edge.json",
            {"schema": "matte_desk/edge_fix@1.0", "mode": mode, "fix": [p["id"] for p in edge["pieces"]],
             "attempts": attempts0}, indent=1)
        write_json(run_dir / "qa.json", qa.to_dict(), indent=1, ensure_ascii=False)
        attempts = attempts0 + (0 if qa.gate_ok else 1)
        extra = {}
        if stage == "matanyone":
            extra["stage_runs"] = {**(self.store.get(name)["tool"].get("stage_runs") or {}), "matanyone": run_dir.name}
        self.store.update(name, ma_scale=rep.ma_scale, tool={"active_run": run_dir.name, "final_valid": True,
                                                             "status": "QA OK" if qa.gate_ok else "QA: flagi",
                                                             "auto_attempts": attempts, "stale_from": None, **extra})
        _tick(tm, "write_state", tq)
        self._write_timings(run_dir, tm, t_all, len(frames), qa_steps=tm.pop("_qa_steps", None), edge_steps=edge_t)
        if stage == "matanyone":
            from engine.clearfix import after_stage   # „Popraw clear plate'em” (2026-12-14)
            run_dir = run_dir.parent / after_stage(self, name, stage, run_dir.name)
        return full, rep, run_dir

    # parts of another phase ("model") and thread sums: not summed into "other"
    TIMING_PARTS = ("model_comfy", "band_geometry_threads")

    @classmethod
    def _write_timings(cls, run_dir: Path, tm: Dict[str, float], t_all: float, n_frames: int, **steps) -> None:
        """run.json "timings" of stages 3 / 4 (plan A6b): total, frames, the phases, "other" = the rest, and the step
        sums given in `steps` (dicts, None skipped)."""
        import time
        total = time.perf_counter() - t_all
        tm["other"] = max(0.0, total - sum(v for k, v in tm.items()
                                           if k not in cls.TIMING_PARTS and not k.endswith("_threads")))
        out = {"total": round(total, 1), "frames": n_frames, **{k: round(v, 2) for k, v in tm.items()}}
        for k, v in steps.items():
            if v:
                out[k] = {a: round(b, 2) for a, b in v.items()}
        rj = run_dir / "run.json"
        d = json.loads(rj.read_text(encoding="utf-8"))
        d["timings"] = out
        write_json(rj, d, indent=2, ensure_ascii=False)

    def apply_edge_fix(self, name: str, frames: Sequence[int], base_run: Optional[str] = None,
                       skip: Sequence[str] = (), progress_cb=None):
        """'Zastosuj poprawkę krawędzi' (Z27 pkt 1): the former automatic second round, as a new runs/v###.
        Uses the measurements saved by `finalize` in `<base_run>/edge/`; `skip` = piece ids the user unticked
        (never shifted). Thin parts are not position-corrected (a 1-3 px shift would erase them)."""
        from engine.edge import apply_shift
        from engine.lupa import thin_parts
        obj = self.store.get(name)
        self._anchor_names = [name]
        run = base_run or obj["tool"].get("active_run")
        if not run:
            raise ValueError("brak wersji – najpierw „Przelicz finalnie”")
        rdir = self.store.dir(name) / "runs" / run
        try:
            if json.loads((rdir / "run.json").read_text(encoding="utf-8")).get("group"):
                raise ValueError(f"{run} to wersja grupy (rodzic + części) – poprawka krawędzi działa na wersjach pojedynczego obiektu")
        except OSError:
            pass
        ej = rdir / "edge" / "edge.json"
        if not ej.exists():
            raise ValueError(f"{run}: brak pomiaru krawędzi – policz „Przelicz finalnie” ponownie")
        info = json.loads(ej.read_text(encoding="utf-8"))
        if info.get("mode") == "backlit":
            raise ValueError("tryb backlit: poprawka krawędzi nie jest stosowana")
        skip = {str(x) for x in skip}
        fix = [p for p in info.get("fix", []) if p not in skip]
        if not fix:
            raise ValueError("brak odcinków do poprawy (wszystkie odznaczone albo brak)")
        from engine.workarea import run_frames
        frames = [f for f in frames if f in set(run_frames(self.store.dir(name), run) or frames)]  # work area of the base
        segs = self._segments_in(name, frames)
        keys = self.keys(name)
        start = obj["tool"].get("start_frame") or min(keys)
        if self.loader.frames is None:
            self.loader.frames = list(frames)
        core2, zres = self._final_core(name, frames, obj, keys)
        keys = self._keys_with_brush(name, keys, core2)
        disp = self.edge_disp(rdir / "edge", segs, frames, core2, set(fix))
        core3 = {f: (core2[f] if f in keys or f not in disp
                     else apply_shift(core2[f], disp[f]) | thin_parts(core2[f])) for f in frames}
        if zres:  # pixels removed by zones never come back (7.7 pkt 4)
            core3 = {f: core3[f] & ~zres.removed[f] for f in frames}
        full, rep, run_dir, qa = self._finalize_once(name, obj, segs, frames, core3, keys, start, info["mode"],
                                                     progress_cb, zres, attempts=int(info.get("attempts", 0)))
        after = self.edge_report(segs, frames, full, core3, save_dir=run_dir / "edge")
        base_qa = rdir / "qa.json"
        before = json.loads(base_qa.read_text(encoding="utf-8")).get("edge", {}).get("before") if base_qa.exists() else None
        qa.edge = {**qa.edge, "before": before, "pieces_to_fix": len(fix), "corrected": True, "after": after["median_abs"],
                   "base_run": run, "skipped": sorted(skip), "fix_available": False, "pieces": after["pieces"]}
        write_json(run_dir / "qa.json", qa.to_dict(), indent=1, ensure_ascii=False)
        write_json(run_dir / "edge" / "edge.json",
            {"schema": "matte_desk/edge_fix@1.0", "mode": info["mode"], "fix": [], "attempts": int(info.get("attempts", 0)),
             "applied_from": run, "skipped": sorted(skip)}, indent=1)
        attempts = int(obj["tool"].get("auto_attempts", 0)) + (0 if qa.gate_ok else 1)
        self.store.update(name, ma_scale=rep.ma_scale, tool={"active_run": run_dir.name, "final_valid": True,
                                                             "status": "QA OK" if qa.gate_ok else "QA: flagi",
                                                             "auto_attempts": attempts, "stale_from": None})
        return full, rep, run_dir

    # ------------------------------------------------------------------ plate context of the Final Touch motion blur
    # (the stage-version „Motion blur alfy” was removed 2026-10-24: the only motion blur is the Final Touch one)
    def _mb_gray(self, shot: Sequence[int]):
        """Gray (uint8) of plate frame f for the flow, None outside the shot; a few frames cached (frames go in order)."""
        from engine.motionblur import to_gray_u8
        inside, cache = set(shot), {}

        def gray(f: int):
            if f not in inside:
                return None
            if f not in cache:
                if len(cache) >= 4:
                    cache.pop(next(iter(cache)))
                cache[f] = to_gray_u8(self.loader.read(f))
            return cache[f]
        return gray

    def _mb_shutter(self, shutter_deg: Optional[float]) -> float:
        from engine.motionblur import clamp_shutter
        return float(self.shutter) if shutter_deg is None else clamp_shutter(shutter_deg)

    def _brush_anchors(self, name: str, frames: Sequence[int], core: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
        """Key frames of the enabled stage-2 brush corrections that carry a drawing (an empty key only ends a correction)
        -> the core passed to the edge mode there (the mask 1+2): extra MatAnyone2 anchors, so its memory keeps what the
        brush added / removed between the SAM 3.1 keys."""
        from engine.stages import zone_kind
        from engine.zones import load_zones, zone_keys
        fs = set(frames)
        out: Dict[int, np.ndarray] = {}
        names = getattr(self, "_anchor_names", None) or [name]   # a group: the brush keys of every member
        zones = [z for n in names for z in load_zones(self.store.dir(n))]
        for z in zones:
            if not z.enabled or zone_kind(z) != "brush":
                continue
            for f, k in zone_keys(z).items():
                drawn = len(k.get("polygon") or []) >= 3 or any(not s.get("erase") for s in (k.get("strokes") or []))
                if drawn and f in fs and f in core:
                    out[int(f)] = core[f]
        return out

    def _finalize_once(self, name, obj, segs, frames, core, keys, start, mode, progress_cb, zres, attempts=None,
                       run_dir: Optional[Path] = None, with_qa: bool = True,
                       timings: Optional[Dict[str, float]] = None):
        """`timings` (plan A6b): filled with wall seconds per phase (prep_*, the Finalizer's phases, qa + "_qa_steps")."""
        import time
        tm = timings if timings is not None else {}
        tq = time.perf_counter()
        run_dir = run_dir if run_dir is not None else next_run_dir(self.store.dir(name))
        fin = self._finalizer(name)
        fin.extra_anchors = self._brush_anchors(name, frames, core) if mode == "matanyone" else {}
        # held frames: the engine gets the different pictures only (a key / anchor moves to its picture's first frame),
        # their copies get the same files (_spread)
        P = self.core_pictures(name)
        todo, fs = P.reps(frames), set(frames)
        if P:
            fin.number = P.of
            at = lambda f: P.source(f, fs)
            fin.extra_anchors = {at(f): core[at(f)] for f in fin.extra_anchors}
            info = self.store.keys(name)
            newest = set(P.keys({f: info.get(f) or {} for f in keys}).values())
            keys, start = {at(f): m for f, m in keys.items() if f in newest}, at(start)
        keep = None
        if zres:
            keep = {f: zres.removed[f] for f in frames}
        core_soft = None
        if core_soft_start_on(obj) and getattr(self, "_final_soft", None):
            # the maps follow the core actually passed (zones, shrink / grow, edge fix win with a hard 0 / 1)
            from engine.corestab import consistent_soft
            core_soft = {f: consistent_soft(p, core[f]) for f, p in self._final_soft.items() if f in core and f not in keys}
        tq = _tick(tm, "prep_anchors_soft", tq)
        band_fn = self._band_fn(obj, frames)     # band points: CoTracker3 tracking awaited here
        tq = _tick(tm, "prep_band_points", tq)
        from engine.refine import ZONE_FEATHER_PX
        full, rep = fin.finalize(obj, segs, todo, core, keys, start, run_dir, mode, progress_cb,
                                 exclude=zres.removed if zres else None, soft_override=zres.soft if zres else None,
                                 band_fn=band_fn, keep_holes=keep, core_soft=core_soft,
                                 soft_feather=(zres.feather_px if zres and zres.feather_px else ZONE_FEATHER_PX),
                                 soft_weights=zres.weights if zres else None, timings=tm)
        tq = time.perf_counter()
        if P:
            full = {f: full[at(f)] for f in frames}
            if with_qa:
                self._spread(run_dir, segs, frames, P)
        if not with_qa:   # stage preview: the alpha only
            return full, rep, run_dir, None
        qa_t: Dict[str, float] = {}
        qa = self.run_qa(name, frames, full, segs, run_dir, removed=zres.removed if zres else None, attempts=attempts,
                         soft_areas={f: a for f, (_, a) in zres.soft.items()} if zres and zres.soft else None,
                         timings=qa_t)
        tq = _tick(tm, "qa", tq)
        if timings is not None:
            timings["_qa_steps"] = qa_t
        qa.hygiene = rep.hygiene
        from engine.workarea import intervals_from_frames
        life = self._life(name)
        if life is not None:      # life range: the version computed only the visible pieces (run_coverage reads it)
            rj = run_dir / "run.json"
            d = json.loads(rj.read_text(encoding="utf-8"))
            d["coverage"], d["life"] = intervals_from_frames(frames), life
            write_json(rj, d, indent=2, ensure_ascii=False)
        if (zres and (zres.stats or zres.flags)) or core_stabilize_on(obj):
            rj = run_dir / "run.json"
            d = json.loads(rj.read_text(encoding="utf-8"))
            if zres and (zres.stats or zres.flags):
                d["zones"] = zres.stats
            if core_stabilize_on(obj):
                d["core_stabilize"] = True
                d["core_stabilize_stats"] = getattr(self, "_corestab_stats", None)
            write_json(rj, d, indent=2, ensure_ascii=False)
            for f, fl in (zres.flags.items() if zres else ()):   # zone hints as yellow QA flags (e.g. engines disagree, no holdout)
                if f in qa.flags:
                    qa.flags[f].extend(("yellow", x) for x in fl)
                    if qa.colours.get(f) == "green":
                        qa.colours[f] = "yellow"
        return full, rep, run_dir, qa

    def edge_preview(self, name: str, f: int, band_scale: Optional[float] = None,
                     shift_px: Optional[float] = None, band_out_px: Optional[float] = None,
                     band_in_px: Optional[float] = None, core_key: Optional[str] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Preview of the MatAnyone2 edge before computing (stage 3 palette): full-frame uint8, 255 = the mask 1+2,
        128 = the band where MatAnyone2 decides (the same `_band_fn` as „Przelicz MatAnyone2”, with the slider values
        not yet saved), 0 = background. The mask = mask12_preview (as every stage, 2026-10-24); `band_scale` / `shift_px`
        / `core_key` are accepted for old callers and ignored (the adaptive band and the contour shift are gone)."""
        from engine.crop import paste_crop
        from engine.edge import band_px_limits, clamp_band_px
        obj = dict(self.store.get(name))
        lim = band_px_limits(obj)
        if band_out_px is not None or band_in_px is not None:   # the palette sliders, not saved yet (the band mode stays)
            lim = (clamp_band_px(band_out_px if band_out_px is not None else lim[0]),
                   clamp_band_px(band_in_px if band_in_px is not None else lim[1]))
        try:
            core, src = self.mask12_preview(name, f)
        except FileNotFoundError:
            raise ValueError(f"Brak rdzenia w klatce {f} – „▶▶ Przelicz nieaktualne” (etap 1)")
        seg = [s for s in self._work_segments(name, [f]) if s.first <= f <= s.last][0]
        c = extract_crop(core.astype(np.float32), seg) > 0.5
        band = self._band_fn(obj, lim=lim)(f, seg, c, None)
        out = np.zeros((self.h, self.w), np.uint8)
        out[core] = 255
        out[paste_crop(band.astype(np.float32), seg, self.w, self.h) > 0.5] = 128
        return out, {"source": src, "band_px_mode": lim,
                     "band_px": int((out == 128).sum()), "crop": list(seg.crop),
                     "outside_crop_px": self._crop_outside([seg], [f], {f: core}), "core": core, "seg": seg}

    def _edge_preview_core(self, name: str, f: int, win: List[int], obj: Dict[str, Any]) -> Tuple[np.ndarray, str]:
        """The shifted mask 1+2 of edge_preview (sets self._band_ref = the edge before the shift)."""
        keys = self.keys(name)
        members = self.group_members(name)
        disk = self._mask12_disk(name, f)
        if disk is not None:   # the mask 1+2 on disk is current: read, not recomputed (2026-10-22, ~0.1 s)
            self._band_ref = (name, {f: disk})
            core = self._shifted_core({f: disk}, obj, keys, None)[f]
            src = "mask12 (core_fix)" + ("+group" if members else "")
        elif members:   # a group: the whole (members' masks 1+2 joined with the seam), as stage 3 computes it
            gcore = self.group_core(name, win, only=[f])   # one frame shown: only it is stabilised
            zres = self.apply_zones(name, win, gcore, keys, kinds=("brush",))
            self._band_ref = (name, zres.core if zres else gcore)
            core = self._shifted_core(zres.core if zres else gcore, obj, keys, zres)[f]
            src = "mask12+group"
        else:
            core = self._final_core(name, win, obj, keys, kinds=("brush",), only=[f])[0][f]
            src = "mask12"
        return core, src

    def _band_fn(self, obj, frames: Optional[Sequence[int]] = None, lim: Optional[Tuple[float, float]] = None):
        """The stage-3 band = the one band of every stage (user decision 2026-10-24, „jak w ViTMatte”): `band_out_px` outside
        / `band_in_px` inside the mask 1+2 edge (engine/edge.band_px_limits – unset = the stage-5 zone defaults), shaped by
        the band points of the object band (CoTracker3 / Sapiens2; the sliders size them), engine/bandsys.band_area.
        The former adaptive band from focus / motion blur (3–24 px, „0 / 0 = automat”) is gone: the automat is a floor of
        the Sapiens2 point proposal (engine/bandseed.py). `frames` = the run's frames (tracking awaited), None = a preview."""
        from engine.bandsys import band_area, band_widths
        from engine.edge import edge_settings
        from engine.segment import sdf
        s = edge_settings(obj, {"out_px": lim[0], "in_px": lim[1]} if lim else None)
        lim = (s["band"].out_px, s["band"].in_w)   # in_w: inf with „cały rdzeń” (the band covers the whole core)
        pts_of = self.band_points_fn(obj["name"], s["band"], frames)

        def fn(f, seg, core_crop, _bw):
            o, i = lim
            if pts_of:
                o, i = band_widths(core_crop, lim[0], lim[1], crop_points(pts_of, f, seg))
            return band_area(sdf(core_crop), o, i)

        def feather(f, seg, core_crop):
            """„Cały rdzeń”: the inset feather of frame f shaped by the points' inner whiskers (None = the slider's)."""
            if not (s["band"].whole_core and pts_of):
                return None
            from engine.bandsys import whole_feather
            return whole_feather(core_crop, s["band"].inset_feather_px, crop_points(pts_of, f, seg), s["band"].in_px)
        fn.feather = feather
        return fn

    def edge_report(self, segs, frames, full, core, save_dir: Optional[Path] = None,
                    timings: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """Edge offsets per frame (crop of the first covering segment) -> pieces needing correction (report).
        `save_dir`: per-frame measurements (`e_####.npz`) for `edge_disp` / the stage-4 overlay. `timings` (plan A6b):
        wall seconds of its steps ("edge_<step>")."""
        import time
        from engine.edge import measure_edge, needs_correction
        from concurrent.futures import ThreadPoolExecutor
        from engine.qa import default_workers
        per, meas_by_f, vals = [], {}, []
        tm = timings if timings is not None else {}
        t0 = time.perf_counter()
        cov_of = {f: next((s for s in segs if s.first <= f <= s.last), None) for f in frames}
        # only contour samples inside the plate count (the mirror-padded part of a crop has no real edge)
        def one(f):
            s = cov_of[f]
            return measure_edge(extract_crop(full[f].astype(np.float32), s), self.loader.crop(f, s).mean(axis=2),
                                valid=crop_plate_mask(s))
        todo = [f for f, s in cov_of.items() if s is not None]
        # the first frame of each segment in this thread (the plate-to-mask cache of a segment may be built on first
        # use), then read + measure of the other frames in parallel (plan A6b 2026-10-28: the sequential plate-crop
        # reads were 0.18 s/frame on sh060); the same calls per frame -> the same measurements
        res, seen = {}, set()
        for f in todo:
            if cov_of[f].seg_id not in seen:
                seen.add(cov_of[f].seg_id)
                res[f] = one(f)
        t0 = _tick(tm, "edge_inputs", t0)
        rest = [f for f in todo if f not in res]
        with ThreadPoolExecutor(max_workers=default_workers()) as pool:
            res.update(zip(rest, pool.map(one, rest)))
        t0 = _tick(tm, "edge_measure", t0)
        for f in frames:
            s = cov_of[f]
            if s is None:
                per.append({})
                continue
            m = res[f]
            meas_by_f[f] = (s, m)
            per.append(m.piece_median)
            vals += [abs(v) for v in m.piece_median.values()]
        fix = needs_correction(per)
        if save_dir is not None:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            for f, (s, m) in meas_by_f.items():
                save_edge_measure(save_dir / f"e_{f:04d}.npz", s, m)
        t0 = _tick(tm, "edge_save", t0)
        return {"median_abs": round(float(np.median(vals)) if vals else 0.0, 3),
                "n_fix": int(sum(fix.values())), "pieces": edge_pieces(meas_by_f, fix)}

    # ------------------------------------------------------------------ stage Eksperymenty: analysis of a chosen base
    def edge_recount(self, rdir: Path, thr_px: float = 0.5, min_frames: int = 5) -> Dict[str, Any]:
        """Edge-correction proposals of a version from its SAVED measurements (edge/e_####.npz) with these thresholds:
        |median| > thr_px for >= min_frames frames (fast – no measuring, the palette sliders)."""
        from engine.edge import needs_correction
        rj = json.loads((rdir / "run.json").read_text(encoding="utf-8"))
        segs = {d["seg_id"]: CropSegment.from_dict(d) for d in rj.get("segments_def", [])}
        meas_by_f, per, vals = {}, [], []
        for p in sorted((rdir / "edge").glob("e_*.npz")):
            f = int(p.stem[2:])
            sid, m = load_edge_measure(p)
            if sid not in segs:
                continue
            meas_by_f[f] = (segs[sid], m)
            per.append(m.piece_median)
            vals += [abs(v) for v in m.piece_median.values()]
        fix = needs_correction(per, thr=float(thr_px), run=int(min_frames)) if per else {}
        return {"median_abs": round(float(np.median(vals)) if vals else 0.0, 3), "n_fix": int(sum(fix.values())),
                "pieces": edge_pieces(meas_by_f, fix), "measured_frames": len(meas_by_f)}

    def analyze_run(self, name: str, run: str, thr_px: float = 0.5, min_frames: int = 5, progress_cb=None) -> Dict[str, Any]:
        """Stage Eksperymenty (user request 2026-10-16): QA and edge-correction proposals of the CHOSEN base version
        (MatAnyone2 / ViTMatte / LTX-2.5 / mask 1+2 / any version): measured once into the version's own folder (qa.json,
        flicker_map.png, edge/e_####.npz) when missing, then the proposals counted with the thresholds -> qa.json
        `edge` + edge/edge.json (what „Zastosuj poprawkę krawędzi” reads)."""
        from engine.export import run_alpha_loader
        od = self.store.dir(name)
        rdir = od / "runs" / run
        rj = json.loads((rdir / "run.json").read_text(encoding="utf-8"))
        segs = [CropSegment.from_dict(d) for d in rj.get("segments_def", [])]
        lo, hi = rj["frames"]
        from engine.workarea import run_frames
        cov = run_frames(od, run)
        frames = [f for f in range(int(lo), int(hi) + 1) if not cov or f in set(cov)]
        if self.loader.frames is None:
            self.loader.frames = list(frames)
        ld = run_alpha_loader(od, run, self.w, self.h)

        class _Lazy(dict):   # full-frame alphas read on demand (a long 4K shot does not fit in RAM at once)
            def __missing__(self, f):
                return ld(f)
        full = _Lazy()
        if not (rdir / "qa.json").exists():
            job_progress("QA wersji", 0, len(frames))
            self.run_qa(name, frames, full, segs, rdir)
        if not any((rdir / "edge").glob("e_*.npz")):
            job_progress("Pomiar krawędzi", 0, len(frames))
            self.edge_report(segs, frames, full, None, save_dir=rdir / "edge")
        rc = self.edge_recount(rdir, thr_px, min_frames)
        qa = json.loads((rdir / "qa.json").read_text(encoding="utf-8"))
        prev = qa.get("edge") or {}
        if not prev.get("corrected"):
            qa["edge"] = {**prev, "before": rc["median_abs"], "pieces_to_fix": rc["n_fix"], "corrected": False,
                          "fix_available": bool(rc["n_fix"]), "fix_why": "", "pieces": rc["pieces"],
                          "thr_px": float(thr_px), "min_frames": int(min_frames)}
            write_json(rdir / "qa.json", qa, indent=1, ensure_ascii=False)
            ej = rdir / "edge" / "edge.json"
            old = json.loads(ej.read_text(encoding="utf-8")) if ej.exists() else {}
            (rdir / "edge").mkdir(parents=True, exist_ok=True)
            write_json(ej, {"schema": "matte_desk/edge_fix@1.0", "mode": old.get("mode", rj.get("edge_mode")),
                            "fix": [p["id"] for p in rc["pieces"]], "attempts": old.get("attempts", 0),
                            "thr_px": float(thr_px), "min_frames": int(min_frames)}, indent=1)
        if progress_cb:
            progress_cb("Analiza wersji", len(frames), len(frames))
        return {"run": run, "frames": [frames[0], frames[-1]], "edge": qa.get("edge"), "fix_why": "",
                "flicker_median": qa.get("flicker_median"), "gate_ok": qa.get("gate_ok")}

    EXPERIMENT_MODES = ("matanyone", "backlit", "core")

    def experiment_from_base(self, name: str, base_run: str, mode: str = "matanyone", fix: Optional[Sequence[str]] = None,
                             progress_cb=None) -> str:
        """Stage Eksperymenty, „Przelicz z tej bazy” (user decision 2026-10-16, replaces „Przelicz finalnie”): the mask of
        the chosen BASE version (alpha > 0.5 – MatAnyone2 / ViTMatte / LTX-2.5 / mask 1+2 / any version; a group version =
        the whole) -> the threshold zones of the object -> optionally the edge correction of the pieces `fix` (measured
        on the base by analyze_run: the BASE's edge is shifted) -> edge mode `mode` -> a new version with QA + edge
        report; run.json records where it came from (`base_run`, `base_stage`). Versions are never rewritten, so the
        origin stays valid; the UI tells when the base is no longer its stage's current result."""
        from engine.edge import apply_shift
        from engine.export import run_alpha_loader
        from engine.lupa import thin_parts
        if mode not in self.EXPERIMENT_MODES:
            raise ValueError(f"silnik krawędzi: {' | '.join(self.EXPERIMENT_MODES)}")
        od = self.store.dir(name)
        rdir = od / "runs" / base_run
        brj = json.loads((rdir / "run.json").read_text(encoding="utf-8"))
        segs = [CropSegment.from_dict(d) for d in brj.get("segments_def", [])]
        from engine.workarea import run_frames
        cov = run_frames(od, base_run)
        lo, hi = brj["frames"]
        frames = [f for f in self._visible(name, list(range(int(lo), int(hi) + 1))) if not cov or f in set(cov)]
        if not frames:
            raise ValueError(f"{base_run}: brak klatek do policzenia")
        obj = self.store.get(name)
        keys = self.keys(name)
        if self.loader.frames is None:
            self.loader.frames = list(frames)
        ld = run_alpha_loader(od, base_run, self.w, self.h)
        core = {f: ld(f) > 0.5 for f in frames}
        self._final_soft = {}          # the base is a hard mask: no SAM3 soft start
        self._band_ref = (name, core)  # the band widths measured on the base's own edge
        members = brj.get("group")
        self._anchor_names = members or [name]
        zres = self.apply_zones(name, frames, core, keys, kinds=("threshold",))
        core2 = zres.core if zres else core
        fix = [str(x) for x in (fix or [])]
        if fix:
            if not any((rdir / "edge").glob("e_*.npz")):
                raise ValueError(f"{base_run}: brak pomiaru krawędzi – „▶ Analizuj” na tej bazie")
            disp = self.edge_disp(rdir / "edge", segs, frames, core2, set(fix))
            core2 = {f: (core2[f] if f not in disp else apply_shift(core2[f], disp[f]) | thin_parts(core2[f])) for f in frames}
            if zres:
                core2 = {f: core2[f] & ~zres.removed[f] for f in frames}
        keys2 = {f: core2[f] for f in keys if f in core2}   # MatAnyone anchored on the BASE at the key frames
        start = obj["tool"].get("start_frame") or (min(keys) if keys else frames[0])
        if start not in core2:
            start = frames[0]
        full, rep, run_dir, qa = self._finalize_once(name, obj, segs, frames, core2, keys2, start, mode, progress_cb, zres)
        edge = self.edge_report(segs, frames, full, core2, save_dir=run_dir / "edge")
        qa.edge = {**qa.edge, "before": edge["median_abs"], "pieces_to_fix": edge["n_fix"], "corrected": bool(fix),
                   "fix_available": bool(edge["n_fix"]) and mode != "backlit" and not members,
                   "fix_why": "" if not members else "wersja grupy – poprawkę licz „z tej bazy” na nowej wersji",
                   "pieces": edge["pieces"], **({"base_run": base_run} if fix else {})}
        write_json(run_dir / "qa.json", qa.to_dict(), indent=1, ensure_ascii=False)
        write_json(run_dir / "edge" / "edge.json",
            {"schema": "matte_desk/edge_fix@1.0", "mode": mode, "fix": [p["id"] for p in edge["pieces"]], "attempts": 0},
            indent=1)
        rj = run_dir / "run.json"
        d = json.loads(rj.read_text(encoding="utf-8"))
        d.update(stage="experiment", base_run=base_run, base_stage=brj.get("stage") or "final",
                 base_edge_fix=fix, **({"group": members, "group_seam_px": brj.get("group_seam_px")} if members else {}))
        write_json(rj, d, indent=2, ensure_ascii=False)
        self.store.update(name, ma_scale=rep.ma_scale, tool={"active_run": run_dir.name, "final_valid": True,
                                                             "status": "QA OK" if qa.gate_ok else "QA: flagi",
                                                             "stale_from": None})
        return run_dir.name

    def edge_disp(self, edge_dir: Path, segs, frames, core, fix_ids: set) -> Dict[int, np.ndarray]:
        """Full-frame SDF displacement maps of the pieces `fix_ids` from saved measurements (= the former
        in-memory second round: same medians, same correction_map)."""
        from engine.edge import correction_map
        by_id = {s.seg_id: s for s in segs}
        disp = {}
        for f in frames:
            p = Path(edge_dir) / f"e_{f:04d}.npz"
            if not p.exists():
                continue
            seg_id, m = load_edge_measure(p)
            s = by_id.get(seg_id)
            if s is None:
                continue
            m.piece_median = {k: v for k, v in m.piece_median.items() if piece_id(k) in fix_ids}
            c = extract_crop(core[f].astype(np.float32), s) > 0.5
            disp[f] = paste_crop(correction_map(c, m), s, self.w, self.h)
        return disp

    def front_holdout(self, name: str, frames: Sequence[int], need: bool = True):
        """Masks of the objects in front of `name` (smaller depth_order; members of its group too) for `matte`
        zones: 1) final alpha (> 0.5) of the active version, 2) the core; none -> MissingFront (plan section 6; never a
        silent run without holdout). Returns (holdout(f) -> mask | None, [names used]); `need=False` -> no raise."""
        from engine.export import run_alpha_loader
        from engine.zones import MissingFront
        me = self.store.get(name)
        # a group member computes on its own: the other members in front ARE its holdouts (PLAN_GROUP_COMPOSE); a
        # group entity stands at its front-most member and never holds out its own members
        mine = set(me.get("members") or []) if me.get("kind") == "group" else set()
        depth = min((self.store.get(m).get("depth_order", 0) for m in mine), default=0) if mine else me.get("depth_order", 0)
        fronts = [o for o in self.store.list()
                  if o["name"] != name and o["name"] not in mine and o.get("depth_order", 0) < depth]
        if not fronts:
            return (lambda f: None), []
        loaders, missing, queue = {}, [], []
        for o in fronts:
            od = self.store.dir(o["name"])
            run = o["tool"].get("active_run")
            if run and (od / "runs" / run / "run.json").exists():
                ld = run_alpha_loader(od, run, self.w, self.h)
                loaders[o["name"]] = lambda f, ld=ld: ld(f) > 0.5
            elif (od / "core").exists() and all((od / "core" / f"c_{f:04d}.png").exists() for f in frames):
                cd = od / "core"
                loaders[o["name"]] = lambda f, cd=cd: (cv2.imread(str(cd / f"c_{f:04d}.png"), cv2.IMREAD_GRAYSCALE) > 127)
                queue.append({"object": o["name"], "action": "finalize"})
            else:
                missing.append(o["name"])
                queue.append({"object": o["name"], "action": "run"})
                queue.append({"object": o["name"], "action": "finalize"})
        if missing and need:
            raise MissingFront(missing, queue)

        def holdout(f: int):
            if not loaders:
                return None
            m = np.zeros((self.h, self.w), bool)
            for ld in loaders.values():
                m |= ld(f)
            return m
        return holdout, sorted(loaders)

    def clean_source(self):
        """Clean plate for `matte` zones (docs/PLAN_CLEANPLATE.md): (loader f -> (img, conf) | None, label).
        1) the project's clean plate (cleanplate_align / cleanplate, confidence 1), 2) the auto clean plate built from the
        shot (`cleanplate_auto/`), 3) none."""
        if self.clean is not None:
            return (lambda f: (self.clean.frame(f), None)), "projekt"
        from engine.cleanplate_auto import load_cleanplate
        cp = load_cleanplate(self.work / "cleanplate_auto")
        if cp is not None:
            img, conf, _ = cp
            return (lambda f: (img, conf)), "auto"
        return None, "brak"

    def build_auto_cleanplate(self, frames: Sequence[int], grow_px: int = 40, max_samples: int = 60,
                              progress_cb=None) -> Dict[str, Any]:
        """„Policz z ujęcia (auto)” (plan 4b): temporal median of the pixels not covered by ANY object's core (+grow_px),
        holes never uncovered -> LaMa through Comfy (comfyui-inpaint-nodes) or OpenCV; written to <work>/cleanplate_auto/.
        Objects without a core -> error listing them (never a silent clean plate with an object baked in)."""
        from engine.cleanplate_auto import build_cleanplate, lama_available, lama_inpaint_comfy, write_cleanplate
        from engine.zones import MissingFront
        frames = list(frames)
        objs = self.store.list()
        missing = [o["name"] for o in objs
                   if not all((self.store.dir(o["name"]) / "core" / f"c_{f:04d}.png").exists() for f in frames)]
        if missing:
            raise MissingFront(missing, [{"object": n, "action": "run"} for n in missing])
        cores = {o["name"]: self.store.dir(o["name"]) / "core" for o in objs}

        def covered(f: int) -> np.ndarray:
            m = np.zeros((self.h, self.w), bool)
            for cd in cores.values():
                c = cv2.imread(str(cd / f"c_{f:04d}.png"), cv2.IMREAD_GRAYSCALE)
                if c is not None:
                    m |= c > 127
            return m
        inpaint = None
        if self.client is not None and lama_available(self.client):
            inpaint = lambda img, mask: lama_inpaint_comfy(self.client, self.work / "comfy_io", img, mask)
        clean, conf, stats = build_cleanplate(frames, self.loader.frame, covered, grow_px=grow_px, max_samples=max_samples,
                                              progress=job_progress, inpaint=inpaint)
        stats["objects"] = sorted(cores)
        pattern = write_cleanplate(self.work / "cleanplate_auto", clean, conf, frames, stats)
        return {**stats, "pattern": pattern}

    # ------------------------------------------------------------------ zones (step 4: keys, propagation, cache, apply)
    def _zone_tracker(self):
        tracker = self.zone_tracker
        if tracker is None:
            try:
                from engine.tracking import make_point_tracker
                t = make_point_tracker()
                tracker = t if t.engine == "cotracker3" else None   # spec: CoTracker3, fallback = core bbox shift
            except Exception:
                tracker = None
        return tracker

    def _tracker_frames_for(self):
        """Tracker frames of the zone / brush propagation (CoTracker3 at 1024 px): the beauty proxies like the band
        points (2026-11-20, SH160_020: the 6K EXR + display conversion cost 0.70 s a frame, ~100 s for 148 frames
        before the GPU started; a proxy JPEG 0.012 s), the plate where a proxy is missing."""
        return self._band_tracker_frames(None)

    BAND_TRACK_SIDE = 640         # longer side of the object-stabilised crop the band points are tracked on (px)

    def _band_tracker_frames(self, name: Optional[str] = None):
        """Tracker frames for the band points (engine/bandtrack.py). With `name`: a crop that FOLLOWS the object – the
        core's centroid, smoothed over ±2 frames, a fixed window = the largest bbox + margin, longer side
        BAND_TRACK_SIDE – so the object nearly stands still in it (user idea 2026-10-21: stabilise on the core; the
        beach pan moved ~190 px a frame) and CoTracker3 gets ~3x fewer pixels; returns (imgs, scale, crop origins).
        Images from the beauty proxies (JPEG ~7 ms a frame vs ~70 ms a 4K PNG) when they exist. Without `name` or
        cores: the whole frame at 1024 px, as _tracker_frames_for."""
        proxy = self.store.root.parent / "proxy" / "beauty"
        W, H = self.w, self.h

        def read(f):
            im = cv2.imread(str(proxy / f"p_{f:04d}.jpg"), cv2.IMREAD_COLOR) if proxy.is_dir() else None
            return (im, im.shape[1] / float(W)) if im is not None else (self.loader.frame(f), 1.0)

        def whole(sub):
            s = min(1.0, 1024.0 / max(W, H))
            return [cv2.resize(read(f)[0], (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA) for f in sub], s

        def follow(sub):
            core_at = self.band_core_at(name)
            boxes = {}
            for f in sub:
                c = core_at(f)
                if c is not None and c.any():
                    ys, xs = np.nonzero(c)
                    boxes[f] = (xs.min(), ys.min(), xs.max(), ys.max(), xs.mean(), ys.mean())
            if not boxes:
                return whole(sub)
            bw = max(b[2] - b[0] for b in boxes.values()) + 1
            bh = max(b[3] - b[1] for b in boxes.values()) + 1
            m = 0.08 * max(bw, bh)
            cw, ch = int(min(W, bw + 2 * m)), int(min(H, bh + 2 * m))
            known = sorted(boxes)
            cen = np.array([boxes[min(known, key=lambda k: abs(k - f))][4:6] for f in sub], np.float64)
            r = 2                                    # smooth the centre: legs / hair move the centroid frame to frame
            sm = np.array([cen[max(0, i - r):i + r + 1].mean(0) for i in range(len(sub))])
            ox = np.clip(sm[:, 0] - cw / 2.0, 0, W - cw)
            oy = np.clip(sm[:, 1] - ch / 2.0, 0, H - ch)
            s = min(1.0, self.BAND_TRACK_SIDE / float(max(cw, ch)))
            tw, th = max(16, round(cw * s)), max(16, round(ch * s))
            imgs = []
            for i, f in enumerate(sub):
                im, p = read(f)
                x0, y0 = int(round(ox[i] * p)), int(round(oy[i] * p))
                crop = im[y0:y0 + int(round(ch * p)), x0:x0 + int(round(cw * p))]
                imgs.append(cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA))
            return imgs, s, np.stack([ox, oy], axis=1)

        load = follow if name else whole
        load.variant = f"objcrop{self.BAND_TRACK_SIDE}" if name else ""
        return load

    def plate_sig(self, f: int, pic: Optional[PlateCropLoader] = None) -> Any:
        """Signature of a plate frame for the zone cache: path + size + mtime (+ the exposure when one is set)."""
        pic = pic or self.loader
        try:
            p = frame_path(pic.pattern, f)
            st = p.stat()
            return [str(p), st.st_size, int(st.st_mtime)] + ([pic.tag] if pic.tag else [])
        except OSError:
            return [str(pic.pattern), f]

    def _lazy_core(self, name: str, core: Dict[int, np.ndarray]) -> "_LazyCore":
        """`core` + the core of any other shot frame loaded on first use (zone drawing frames outside the asked frames:
        a preview window, a work area – only the zone's bbox / tracking points are read from them)."""
        members = self.group_members(name)
        return _LazyCore(core, lambda f: (self.group_core(name, [f]) if members else self.load_core(name, [f]))[f])

    def zone_regions(self, name: str, z, frames: Sequence[int], core: Dict[int, np.ndarray],
                     only: Optional[Sequence[int]] = None, band_core: Optional[Dict[int, np.ndarray]] = None,
                     timings: Optional[Dict[str, float]] = None, band_span: Optional[Sequence[int]] = None):
        """Regions + forced-BG masks of a zone in every frame from its keys (zones.propagate_regions); the propagation
        transforms are cached per (keys, core signature) in zones_cache/<zone>/transforms_<hash>.npz.
        `timings` (plan docs/PLAN_EDGE_SPEED.md A6b): filled with wall seconds per step ("region_<step>")."""
        import time
        tm = timings if timings is not None else {}
        t0 = time.perf_counter()
        from engine.zonecache import ZoneCache, _sha
        from engine.stages import zone_kind
        from engine.zones import (LocalWarp, outline_without_drawing, propagate_regions, track_mode,
                                  zone_keys)
        shape = core[frames[0]].shape
        cache = ZoneCache(self.store.dir(name), z.zone_id)
        matte = z.criterion == "matte"
        brush = zone_kind(z) == "brush"        # stage 2 brush correction (add / remove on the core, 2026-10-15)
        local = (matte or brush) and track_mode(z) == "local"
        # objects the zone works around (2026-10-15): parts of this object (one matte with it, e.g. a hand on the head)
        # and objects in front – never CoTracker points on them; parts are also cut out of a matte region (sure foreground)
        fg_fn, fg_names = self.zone_fg(name, z, frames) if matte else (None, [])
        if brush:
            try:                                # a part without a mask yet: its points are simply not excluded
                fg_fn, fg_names = self.zone_fg(name, z, frames)
            except ValueError:
                fg_fn, fg_names = None, []
        front_fn, front_names = (self.front_holdout(name, frames, need=False) if (matte or brush)
                                 else ((lambda f: None), []))
        excl_names = sorted(set(fg_names) | set(front_names))
        tm["region_fg_front"] = tm.get("region_fg_front", 0.0) + time.perf_counter() - t0
        t0 = time.perf_counter()
        sig = {"keys": zone_keys(z), "static": z.static, "frames": [frames[0], frames[-1]],
               "cores": [int(core[f].sum()) for f in frames[::max(1, len(frames) // 16)]]}
        if local or excl_names:            # absent = the old signature (old caches stay valid)
            sig.update(track="local" if local else "rigid", point_exclude=excl_names)
        if brush:                          # 2026-12-23: points on the painted thing (zones._stroke_points)
            sig["points"] = "stroke1"
        tr_sig = _sha(sig)[:16]
        tcache: Dict[str, Dict[int, Any]] = {}
        if outline_without_drawing(z):
            # „whole outline” with nothing painted (user report 2026-10-17): no exclusion to follow, the area is the core
            # outline ± the band in every frame – no CoTracker, nothing to propagate
            regions = {f: np.zeros(shape, bool) for f in frames}
            bgs = {f: np.zeros(shape, bool) for f in frames}
            tm["region_propagate"] = tm.get("region_propagate", 0.0) + time.perf_counter() - t0
            return self._zone_regions_finish(name, z, frames, {**core, **(band_core or {})}, only, regions, bgs,
                                             {"keys": sorted(zone_keys(z)), "tracked": False}, fg_fn, fg_names, matte, tm,
                                             band_span=band_span)
        tracker = self._zone_tracker()
        if tracker is not None:
            tracker = _ReleaseOnUse(tracker, lambda: self.release_comfy_gpu("obszar strefy: śledzenie CoTracker3"))
        if local:
            for k, d in (cache.get_tracks(tr_sig) or {}).items():
                tcache[str(k)] = {f: LocalWarp(pts=d["pts"], dst=d["dst"][i], vis=d["vis"][i], fallback=d["fallback"][i])
                                  for i, f in enumerate(frames) if i < len(d["dst"])}
        else:
            raw = cache.get_transforms(tr_sig)
            if raw:
                for k, arr in raw.items():       # k = key frame, arr = (N, 2, 3) over `frames`
                    tcache[str(k)] = {f: arr[i] for i, f in enumerate(frames) if i < len(arr)}

        def point_exclude(k: int):
            ms = [m for m in ((fg_fn(k) if fg_fn else None), front_fn(k)) if m is not None]
            return np.logical_or.reduce(ms) if ms else None
        regions, bgs, tr, info = propagate_regions(z, frames, self._lazy_core(name, core), shape, self._tracker_frames_for() if tracker else None,
                                                   tracker, transforms_cache=tcache or None,
                                                   point_exclude=point_exclude if excl_names else None, only=only)
        if info.get("tracked"):
            eye = np.eye(2, 3, dtype=np.float32)
            if local:
                cache.put_tracks(tr_sig, {int(k): v for k, v in tr.items()}, frames)
            else:
                cache.put_transforms(tr_sig, {int(k): np.stack([np.asarray(v.get(f, eye), np.float32) for f in frames])
                                              for k, v in tr.items()})
        if excl_names:
            info = {**info, "point_exclude": excl_names}
        tm["region_propagate"] = tm.get("region_propagate", 0.0) + time.perf_counter() - t0
        return self._zone_regions_finish(name, z, frames, {**core, **(band_core or {})}, only, regions, bgs, info, fg_fn,
                                         fg_names, matte, tm, band_span=band_span)

    def _zone_regions_finish(self, name: str, z, frames, core, only, regions, bgs, info, fg_fn, fg_names, matte, tm=None,
                             band_span=None):
        """The outline band and the part subtraction on top of the (propagated or empty) drawing."""
        import time
        from engine.zones import outline_regions, region_mode
        tm = tm if tm is not None else {}

        def timed(key, fn):              # a callable whose calls add up to tm[key]
            if fn is None:
                return None

            def call(*a):
                t = time.perf_counter()
                try:
                    return fn(*a)
                finally:
                    tm[key] = tm.get(key, 0.0) + time.perf_counter() - t
            return call
        # `only` (zone previews, 2026-10-16): the propagation needs every frame, the outline band and the part
        # subtraction only the frames shown – the other frames keep the propagated drawing (not used by the caller)
        out_frames = [f for f in frames if f in set(only)] if only is not None else list(frames)
        if z.criterion == "matte" and region_mode(z) == "outline":
            # outline mode (user decision 2026-10-15): band around the whole core edge minus the drawing and the
            # excluded objects – the drawing propagated above is the EXCLUSION
            drawn = regions
            band_core = {f: core[f] for f in out_frames}
            members = self.group_members(name)
            if members and fg_fn is not None:
                # a group (2026-10-16): the band follows the members the zone mattes (CLIP2_A: the head), not the sure
                # ones (the hands) – neither their outer edge nor the head/hand contact is in it (an open outline)
                todo = [m for m in members if m not in fg_names]
                lds = [ld for ld in (self._member_core_loader(m, frames) for m in todo) if ld is not None]
                if lds:
                    band_core = {f: np.logical_or.reduce([ld(f) for ld in lds]) for f in out_frames}
            t0 = time.perf_counter()
            excl = self.zone_exclude(name, z, out_frames)
            # band_span (previews): the run's frames, so the points are the tracked ones even when only one frame's
            # region is built (2026-11-24: a one-frame span had no keys inside -> no CoTracker3 positions)
            band_at = self.band_points_fn(name, self.zone_band(name, z), list(band_span) if band_span else frames,
                                          only=only)
            tm["region_band_points"] = tm.get("region_band_points", 0.0) + time.perf_counter() - t0
            t0 = time.perf_counter()
            before = tm.get("region_points_at", 0.0) + tm.get("region_exclude", 0.0)
            regions = {**drawn, **outline_regions(z, band_core, drawn, timed("region_exclude", excl),
                                                  band_at=timed("region_points_at", band_at))}
            tm["region_band_area"] = tm.get("region_band_area", 0.0) + (time.perf_counter() - t0) - (
                tm.get("region_points_at", 0.0) + tm.get("region_exclude", 0.0) - before)
            t0 = time.perf_counter()
            if members and fg_fn is not None:
                from engine.export import seam_px
                from engine.zones import _disk_k, outline_in_px
                # the contact: seam gap + how deep the band reaches into the matted member (else a sliver stays there)
                k = _disk_k(max(1, seam_px(self.store.get(name)) + min(64, outline_in_px(z.params or {})) + 2))
                for f in out_frames:
                    m = fg_fn(f)
                    if m is not None and m.any():
                        regions[f] = regions[f] & ~cv2.dilate(m.astype(np.uint8), k).astype(bool)
            info = {**info, "region": "outline", "exclude_objects": list((z.params or {}).get("exclude_objects") or []),
                    "drawn": drawn}
            tm["region_group"] = tm.get("region_group", 0.0) + time.perf_counter() - t0
        t0 = time.perf_counter()
        if fg_fn is not None and matte:
            # parts of this object inside the region: not computed by the zone (they are foreground of the whole)
            for f in out_frames:
                m = fg_fn(f)
                if m is not None:
                    regions[f] = regions[f] & ~m
            info = {**info, "fg_objects": fg_names}
        tm["region_parts"] = tm.get("region_parts", 0.0) + time.perf_counter() - t0
        return regions, bgs, info

    def band_points_fn(self, name: str, s: "BandSettings", frames: Optional[Sequence[int]], only: Optional[Sequence[int]] = None):
        """THE points function of every band owner (engine/objband.BandSettings – stages 3 / 4 / 7, a whole-outline
        zone): f -> visible band control points (x, y, out, in, plate px), the widths scaled by the sliders over their
        reference (objband.scales); None without points (or an inactive band: LTX-2.5 „surowy”). Positions tracked by
        CoTracker3 from the points' keys (engine/bandtrack.py, cached per owner – the shared band once per group on its
        main object). `frames` = the run's frames (the tracking awaited); None = one frame at a time (a preview, never
        waited for); `only` (previews): the frames shown – positions resolved just there, the tracker never waited for
        (background, nearest keys meanwhile)."""
        from engine.bandmap import points_at
        from engine.bandtrack import track_positions
        from engine.zonecache import ZoneCache
        pts = s.band_points
        if not pts or not s.active:
            return None
        P = self.core_pictures(name)
        keyed = {int(k) for p in pts for k in p["keys"]} if P else ()     # a point's key acts on the whole held group
        if frames is None:   # a preview without a frame span: the points of each frame resolved on demand
            at = lambda f: P.source(f, keyed=keyed)
            return lambda f: self.band_points_fn(name, s, [at(f)], [at(f)])(at(f))
        fs = set(frames)
        src = lambda f: P.source(f, fs, keyed)
        only = [src(f) for f in only] if only is not None else None
        tracker = self._zone_tracker()
        front_fn, _ = self.front_holdout(name, frames, need=False)
        if only is None and tracker is not None:
            # the job bar names this wait (it used to keep the previous phase's label, e.g. "Stabilizacja rdzenia",
            # while a full-shot CoTracker3 tracking ran – sh060 2026-10-25); cached tracks return at once
            job_progress("Śledzenie punktów pasa (CoTracker3)", 0, len(frames))
        pos = track_positions(pts, list(frames), tracker, self._band_tracker_frames(name) if tracker else None,
                              ZoneCache(self.store.dir(name), s.owner_id).dir, core_at=self.band_core_at(name),
                              occluder_at=front_fn, resolve=only, wait=only is None)
        so, si = s.scales
        return lambda f: points_at(pts, src(f), pos.get(src(f), {}), so, si)

    def zone_band(self, name: str, z) -> "BandSettings":
        """The band a whole-outline zone works with (objband.band_for: the shared object band of the group unless the
        zone is detached, with the zone's rules for the feathers)."""
        from engine.objband import band_for
        obj = self.store.get(name)
        return band_for(obj, f"zone:{z.zone_id}", root=obj, zone=z)

    def band_core_at(self, name: str):
        """k -> the outline mask band points are tracked from (a group: its members with the seam), None if missing."""
        def at(k: int):
            try:
                return self.preview_core(name, [k])[k]
            except FileNotFoundError:
                return None
        return at

    def zone_fg(self, name: str, z, frames: Sequence[int]):
        """Objects that are one matte with `name` and count as SURE foreground of the zone (out of the ViTMatte region,
        sure FG of the trimap): f -> mask, names. (None, []) when there are none; ValueError when one has no mask yet.
        Default: params.fg_objects (a group member computes on its own, 2026-10-29). A group may say it per member with
        params.sure_fg (user report 2026-10-16, CLIP2_A: parent „Hands”, part „Head” with the hair – the head must be
        matted, the hands are the sure part): the listed members only, the parent included; their own masks 1+2
        (core_fix / core), never a group version (that is the whole)."""
        members = self.group_members(name) or []
        sure = (z.params or {}).get("sure_fg")
        if sure is None and members:
            sure = self.group_sure_default(name)
        if sure is not None and members:
            names = [n for n in sure if n in members]
        else:
            names = list(dict.fromkeys(n for n in ((z.params or {}).get("fg_objects") or []) if n != name))
        if not names:
            return None, []
        loaders = []
        for n in names:
            ld = self._member_core_loader(n, frames) if n in members else self._object_mask_loader(n, frames)
            if ld is None:
                raise ValueError(f"Część „{n}” obiektu „{name}” nie ma jeszcze maski (rdzeń albo wynik) – policz ją najpierw")
            loaders.append(ld)

        def fg(f: int):
            m = np.zeros((self.h, self.w), bool)
            for ld in loaders:
                m |= ld(f)
            return m
        return fg, names

    def zone_exclude(self, name: str, z, frames: Sequence[int]):
        """Masks of the objects a zone excludes (params.exclude_objects; e.g. a hand in front, the face): final alpha
        > 0.5 of the active version, else the core. None when the list is empty; ValueError when one has no mask yet."""
        names = [n for n in ((z.params or {}).get("exclude_objects") or []) if n != name]
        if not names:
            return None
        loaders = []
        for n in names:
            ld = self._object_mask_loader(n, frames)
            if ld is None:
                raise ValueError(f"Wykluczany obiekt „{n}” nie ma jeszcze maski (rdzeń albo wynik) – policz go najpierw")
            loaders.append(ld)

        def ex(f: int):
            m = np.zeros((self.h, self.w), bool)
            for ld in loaders:
                m |= ld(f)
            return m
        return ex

    def group_sure_default(self, name: str) -> Optional[List[str]]:
        """Default sure foreground of a group's zone: none (user decision 2026-12-06) – the ViTMatte band runs around the
        WHOLE group composition, as the band of every other edge stage (SH160 TIger: animal in front of its tail was cut
        out of the zone, the band showed only around the tail). A member that must stay solid (CLIP2_A: hands in front of
        the hair) is ticked in „Grupa – pewny pierwszy plan” (params.sure_fg). Until then: the members in front."""
        return [] if self.group_members(name) else None

    def _member_core_loader(self, name: str, frames: Sequence[int]):
        """f -> the own mask 1+2 of a group member (core_fix/ when present in that frame, else the SAM 3.1 core; a frame
        without either – outside the member's life range – = empty); None when the member has no mask in `frames`."""
        od = self.store.dir(name)
        dirs = [od / "core_fix", od / "core"]
        if not any((d / f"c_{f:04d}.png").exists() for d in dirs for f in frames):
            return None

        def ld(f):
            for d in dirs:
                m = _read_mask_cached(d / f"c_{f:04d}.png", self.w, self.h)
                if m is not None:
                    return m
            return np.zeros((self.h, self.w), bool)
        return ld

    def mask12_key(self, name: str, f: int) -> str:
        """Signature of everything the mask 1+2 of frame f depends on (cores, keys, brush zones, core stabilisation,
        objects in the project, the plate) – NOT the band sliders, feathers or points: a band edit reuses the mask
        (user report 2026-10-24: with the sliders in the key every slider move restarted the 45 s work-area batch and
        the previews looped on „przybliżony…”)."""
        from engine.stages import mask_sig   # core_stabilize_on: this module
        o = self.store.get(name)
        root = self.store.root
        cores = sorted((p.parent.parent.name, p.stat().st_mtime_ns) for p in root.glob("*/core/core.json"))
        objs = [(x["name"], x.get("depth_order"), x.get("group"), x.get("life")) for x in self.store.list()]
        return json.dumps([str(root), name, f, bool(core_stabilize_on(o)), objs, mask_sig(self.store, name), cores,
                           str(self.loader.pattern), str(getattr(self.loader, "gain_pattern", None)), self.use_mplate]
                          + ([self.exposure] if self.exposure else []),
                          default=str)

    # ---- the mask 1+2 of the work area, as the runs compute it (one batch), on disk for the previews (2026-10-24)
    def _mask12_dir(self, name: str) -> Path:
        return self.store.dir(name) / "cache" / "mask12"

    def _mask12_area_sig(self, name: str, frames: Sequence[int]) -> str:
        import hashlib
        return hashlib.sha1(json.dumps([self.mask12_key(name, -1), list(frames)]).encode()).hexdigest()[:16]

    def mask12_area(self, name: str, f: int) -> Optional[np.ndarray]:
        """The mask 1+2 of frame f from the work-area batch on disk when it is current (None: not computed / stale /
        outside the work area). The batch = the stabilisation over the whole work area, exactly as stages 3 / 4 / 5
        compute (a one-frame window differs by ~1–2 k px on sh060, 2026-10-24)."""
        frames = self.work_frames
        if not frames or f not in frames:
            return None
        d = self._mask12_dir(name)
        try:
            sig = json.loads((d / "mask12.json").read_text(encoding="utf-8")).get("sig")
        except (OSError, ValueError):
            return None
        if sig != self._mask12_area_sig(name, frames):
            return None
        im = cv2.imread(str(d / f"m_{f:04d}.png"), cv2.IMREAD_GRAYSCALE)
        return None if im is None else im > 127

    def mask12_status(self, name: str) -> Dict[str, Any]:
        """{ready, running, frames}: is the work-area mask 1+2 on disk and current (ready), is its batch running –
        a cheap poll for the previews (no recompute; GET /api/object/{o}/mask12_status, 2026-10-24)."""
        frames = self.work_frames or []
        sig = self._mask12_area_sig(name, frames) if frames else None
        d = self._mask12_dir(name)
        ready, n = False, 0
        try:
            j = json.loads((d / "mask12.json").read_text(encoding="utf-8"))
            ready = bool(sig) and j.get("sig") == sig
            n = len(j.get("frames") or [])
        except (OSError, ValueError):
            pass
        with _MASK12_WARM_LOCK:
            t = _MASK12_WARM.get(f"{self.store.dir(name)}|{sig}") if sig else None
            running = bool(t is not None and t.is_alive())
        return {"ready": ready, "running": running, "frames": n, "work_frames": len(frames)}

    def _mask12_batch(self, name: str, frames: Sequence[int]) -> Dict[int, np.ndarray]:
        """The mask 1+2 the stages compute on, for `frames` in one pass (group = the whole + brush, else the
        stabilised core + brush – stage 3 finalize / stage 4 vmm_run)."""
        keys = self.keys(name)
        obj = dict(self.store.get(name))
        if self.group_members(name):
            gcore = self.group_core(name, frames)
            zres = self.apply_zones(name, frames, gcore, keys, kinds=("brush",))
            return zres.core if zres else gcore
        return self._final_core(name, frames, obj, keys, kinds=("brush",))[0]

    def _corestab_sig_now(self, name: str) -> Optional[str]:
        """The stabilisation signature a work-area batch started now would have (defaults of stabilized_core)."""
        me = self.store.get(name)
        fronts = [o["name"] for o in self.store.list()
                  if o["name"] != name and o.get("depth_order", 0) < me.get("depth_order", 0)]
        return self._corestab_sig(name, self._visible(name, self.work_frames or []), self.keys(name), fronts, 2, 8)

    def mask12_warm(self, name: str) -> bool:
        """Start the work-area batch in the background (once per signature). True = started or running. One batch runs
        at a time; a newer signature of the object drops the queued ones and stops the running one – unless it
        stabilises the very same input (a change of depth order / life / group of any object changes the signature,
        rarely the input): then it finishes and the next batch reads its result from disk (cache/corestab)."""
        frames = self.work_frames
        if not frames:
            return False
        sig = self._mask12_area_sig(name, frames)
        okey = str(self.store.dir(name))
        tkey = f"{okey}|{sig}"
        with _MASK12_WARM_LOCK:
            _MASK12_WANT[okey] = (sig, self)
            t = _MASK12_WARM.get(tkey)
            if t is not None and t.is_alive():
                return True
            if t is not None:   # finished (ok or failed): never restarted for the same signature
                return False

            seen: Dict[Any, bool] = {}       # (wanted sig, object) -> does it need the stabilisation running now

            def wanted() -> bool:
                return _MASK12_WANT.get(okey, (sig,))[0] == sig

            def check(obj_name: str, stab_sig: Optional[str]) -> None:
                want, pipe = _MASK12_WANT.get(okey, (sig, self))
                if want == sig:
                    return
                k = (want, obj_name)
                if k not in seen:
                    try:
                        seen[k] = stab_sig is not None and pipe._corestab_sig_now(obj_name) == stab_sig
                    except (OSError, ValueError, KeyError):
                        seen[k] = False
                if not seen[k]:
                    raise _Mask12Superseded()

            def run():
                with _MASK12_RUN_LOCK:
                    _WARM_TLS.check = check
                    try:
                        if not wanted():
                            raise _Mask12Superseded()
                        batch()
                    except _Mask12Superseded:
                        with _MASK12_WARM_LOCK:      # asked for again later = computed again
                            _MASK12_WARM.pop(tkey, None)
                    finally:
                        _WARM_TLS.check = None

            def batch():
                try:
                    # CPU-only, read-only work (plate reads + stabilisation): it does not wait for the job list – the
                    # previews' own quiet jobs (a zone region every few seconds) kept it waiting for ever (2026-10-24)
                    vis = self._visible(name, frames)
                    masks = self._mask12_batch(name, vis)
                    if not wanted():
                        raise _Mask12Superseded()
                    d = self._mask12_dir(name)
                    d.mkdir(parents=True, exist_ok=True)
                    try:
                        (d / "mask12.json").unlink()
                    except OSError:
                        pass
                    for f, m in masks.items():
                        cv2.imwrite(str(d / f"m_{f:04d}.png"), np.asarray(m).astype(np.uint8) * 255)
                    write_json(d / "mask12.json", {"sig": sig, "frames": sorted(int(f) for f in masks)})
                    with _MASK12_WARM_LOCK:   # the files of the object's other signatures are overwritten now
                        for k in [k for k, th in _MASK12_WARM.items()
                                  if k.startswith(okey + "|") and k != tkey and not th.is_alive()]:
                            _MASK12_WARM.pop(k)
                except _Mask12Superseded:
                    raise
                except Exception as e:     # a preview helper: the one-frame stand-in stays
                    logging.getLogger("matte_desk").warning("mask 1+2 of the work area (%s): %s", name, e)
            t = threading.Thread(target=run, name=f"mask12-{name}", daemon=True)
            _MASK12_WARM[tkey] = t
            t.start()
        return True

    def mask12_preview(self, name: str, f: int) -> Tuple[np.ndarray, str]:
        """(mask, source) – the mask 1+2 of frame f as the stages compute on it (user decision 2026-10-24: the band
        previews of stages 3 / 4 / 5 / 7 show the band on the same mask as the runs): core_fix/ when current, else the
        work-area batch on disk (mask12_area); until that batch is ready the one-frame stand-in (stabilised +-2 frames
        + brush; ~1–2 k px off) and `last_mask12_approx` = True – the batch is started in the background."""
        key = self.mask12_key(name, f)
        hit = _EDGE_CORE_MEMO.get(key)
        if hit is not None:
            with _CORE_LRU_LOCK:
                _EDGE_CORE_MEMO.move_to_end(key)
            self.last_mask12_approx = False
            return hit[0].copy(), hit[1]
        disk = self._mask12_disk(name, f)
        group = "+group" if self.group_members(name) else ""
        # sources are ASCII: they go into the X-MD-Source header of GET …/edge_preview (latin-1 only)
        exact = (disk, f"mask12{group} (core_fix)") if disk is not None else None
        if exact is None:
            m = self.mask12_area(name, f)
            exact = (m, f"mask12{group} (work area)") if m is not None else None
        if exact is not None:
            with _CORE_LRU_LOCK:
                _EDGE_CORE_MEMO[key] = (exact[0].copy(), exact[1])
                while len(_EDGE_CORE_MEMO) > 64:
                    _EDGE_CORE_MEMO.popitem(last=False)
            self.last_mask12_approx = False
            return exact[0], exact[1]
        self.last_mask12_approx = bool(self.mask12_warm(name))
        hit = _APPROX_MEMO.get(key)
        if hit is not None:
            return hit[0].copy(), hit[1]
        if self.last_mask12_approx:
            # the batch is on its way: the stand-in is the fast core (~0.1 s), not a one-frame stabilisation – that cost
            # ~3 s alone and ~13 s next to the batch (measured sh060 2026-10-24), only to be replaced a moment later
            try:
                core = self._fast_core(name, [f])[f]
            except FileNotFoundError:
                raise ValueError(f"Brak rdzenia w klatce {f} – „▶▶ Przelicz nieaktualne” (etap 1)")
            return core, f"mask12{group} (approx: fast core until the work-area batch)"
        segs = [s for s in self._segments_in(name, [f]) if s.first <= f <= s.last]
        if not segs:
            raise ValueError(f"Klatka {f} poza kadrami obiektu – „▶▶ Przelicz nieaktualne” (etap 1)")
        win = [x for x in range(max(segs[0].first, f - 2), min(segs[0].last, f + 2) + 1)]
        try:
            win = self._visible(name, win)
        except ValueError:
            raise ValueError(f"obiekt niewidoczny w klatce {f} (zakres życia)")
        if f not in win:
            raise ValueError(f"obiekt niewidoczny w klatce {f} (zakres życia)")
        core, src = self._edge_preview_core(name, f, win, dict(self.store.get(name)))
        with _CORE_LRU_LOCK:
            _APPROX_MEMO[key] = (core.copy(), src)
            while len(_APPROX_MEMO) > 24:
                _APPROX_MEMO.popitem(last=False)
        return core, src

    def preview_core(self, name: str, frames: Sequence[int]) -> Dict[int, np.ndarray]:
        """Core of the previews. ONE frame (every band preview: lines, palettes, band points, Sapiens2) = the mask 1+2 the
        stages compute on (mask12_preview – the same in stages 3 / 4 / 5 / 7, user decision 2026-10-24). Several frames
        (the propagation of a zone drawing) = the fast stand-in: the SAM 3.1 core of `name`, a group = the members'
        masks 1+2 joined with the seam (no stabilisation; the runs compute on the stabilised mask)."""
        if len(frames) == 1:
            f = frames[0]
            try:
                return {f: self.mask12_preview(name, f)[0]}
            except ValueError as e:   # outside the crops / the life range: the same as a missing core for the callers
                raise FileNotFoundError(str(e))
        return self._fast_core(name, frames)

    def _fast_core(self, name: str, frames: Sequence[int]) -> Dict[int, np.ndarray]:
        if self._is_group(name):
            try:
                return self.group_core(name, frames)
            except ValueError as e:
                raise FileNotFoundError(str(e))
        members = self.group_members(name)
        if not members:
            return self.load_core(name, frames)
        from engine.export import seam_px, seamless_union
        lds = [self._member_core_loader(n, frames) for n in members]
        gap = seam_px(self.store.get(name))
        out = {}
        for f in frames:
            cs = [ld(f) for ld in lds if ld is not None]
            if not cs:
                raise FileNotFoundError(f"brak rdzenia klatki {f} – najpierw policz ujęcie")
            k = ("whole", name, f, gap, tuple(zlib.crc32(np.packbits(c)) for c in cs))   # content of the member masks
            w = _MASK_CACHE.get(k)
            out[f] = w if w is not None else _cache_put(k, seamless_union([c.astype(np.float32) for c in cs], cs, gap_px=gap) > 0.5)
        return out

    def _object_mask_loader(self, name: str, frames: Sequence[int]):
        """f -> bool mask of an object: final alpha > 0.5 of the active version, else the core of every frame; None = none."""
        from engine.export import run_alpha_loader
        try:
            o = self.store.get(name)
        except Exception:
            return None
        od = self.store.dir(name)
        run = o["tool"].get("active_run")
        if run and (od / "runs" / run / "run.json").exists():
            ld = run_alpha_loader(od, run, self.w, self.h)
            return lambda f, ld=ld: ld(f) > 0.5
        cd = od / "core"
        if cd.exists() and all((cd / f"c_{f:04d}.png").exists() for f in frames):
            return lambda f, cd=cd: (cv2.imread(str(cd / f"c_{f:04d}.png"), cv2.IMREAD_GRAYSCALE) > 127)
        return None

    def zone_region(self, name: str, zone_id: str, frames: Sequence[int], f: int) -> Dict[str, Any]:
        """`GET …/zones/{id}/region/{f}`: the propagated region of the zone in frame f as contours (plate px) + bbox."""
        from engine.zones import load_zones, zone_keys
        z = next((x for x in load_zones(self.store.dir(name)) if x.zone_id == zone_id), None)
        if z is None:
            raise ValueError(f"Brak strefy {zone_id}")
        frames = list(frames)
        span = list(frames)              # the band points are tracked over the whole span (as „Zastosuj”)
        from engine.zones import outline_without_drawing
        if outline_without_drawing(z):   # nothing to propagate: only this frame's core (fast, no CoTracker)
            frames = [f]
        core = self.preview_core(name, frames)   # a group: its whole (members + seam), as the zone computes
        # the band of the shown frame on the mask 1+2 the stages compute on (as stages 3 / 4 / 7, 2026-10-24); the
        # propagation of the drawing keeps the fast core of `frames` (its tracking cache is keyed on it)
        exact = self.preview_core(name, [f]) if len(frames) > 1 else {f: core[f]}
        # Comfy's models are freed only when CoTracker3 really tracks (zone_regions) – before, every frame step of
        # stage 5 unloaded them (~0.15 s + a 10-30 s reload on the next Comfy run, 2026-10-22)
        # only this frame: the band points resolved here, their tracking never awaited (background; 2026-10-21)
        approx = self.last_mask12_approx   # the shown frame's mask: the one-frame stand-in until the work-area batch
        regions, bgs, info = self.zone_regions(name, z, frames, core, only=[f], band_core=exact, band_span=span)
        core = {**core, **exact}   # the feather lines below: the same mask as the band
        reg = regions.get(f)
        out: Dict[str, Any] = {"zone_id": zone_id, "frame": f, "keys": info["keys"], "is_key": f in zone_keys(z), "contours": [],
                               "bbox": None, "area_px": int(reg.sum()) if reg is not None else 0, "approx": bool(approx)}
        if reg is not None and reg.any():
            cnts, _ = cv2.findContours(reg.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            out["contours"] = [cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2).tolist() for c in cnts if len(c) >= 3]
            ys, xs = np.where(reg)
            out["bbox"] = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
            out["bg_px"] = int(bgs[f].sum()) if f in bgs else 0
        if info.get("region") == "outline":
            # outline mode: the region is the band; the drawing (propagated) is the exclusion – the UI draws both and a
            # new key starts from the exclusion, never from the band
            out["region_mode"] = "outline"
            if reg is not None and reg.any():
                # the whole band ring – outer AND inner edges (user report 2026-10-21: with band points the band
                # vanished from the preview, only the outer edge came back); the UI fills it even-odd
                from engine.bandsys import area_lines_crop as area_lines, contours
                from engine.zones import zone_feather_at, zone_outer_feather_px, zone_whole
                if f in core:
                    # where the feathers end, both inside the band and never crossing: the same distances and lengths
                    # as apply_zones (one band system, engine/bandsys.py); the outer feather is literal (0 = hard, 2026-10-24).
                    # The feathers of `z` ARE the band's (objband.band_for through zone_params in load_zones) with the
                    # zone composition's floor of 0.5 px on the inset one (zone_feather_px, as apply_zones composes)
                    out.update(area_lines(reg, core[f], zone_feather_at(z, f), zone_outer_feather_px(z), whole=zone_whole(z)))
                else:
                    out["band_contours"] = contours(reg, cv2.RETR_CCOMP)
            dr = (info.get("drawn") or {}).get(f)
            out["exclude_contours"] = []
            if dr is not None and dr.any():
                cnts, _ = cv2.findContours(dr.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                out["exclude_contours"] = [cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2).tolist() for c in cnts if len(c) >= 3]
        return out

    def apply_zones(self, name: str, frames: Sequence[int], core: Dict[int, np.ndarray], keys: Dict[int, np.ndarray],
                    probs: Optional[Dict[int, np.ndarray]] = None, base_alpha=None, kinds: Optional[Sequence[str]] = None):
        """`kinds` (engine/stages.zone_kind: brush / matte / threshold; None = all): stage 2 / 3 use only the brush
        corrections, stage 4 brush + matte, stage 5 („Przelicz finalnie”) everything."""
        from engine.stages import zone_kind
        from engine.zonecache import ZoneCache
        from engine.zones import apply_zones, follow_transforms, load_zones, zone_keys
        zones = [z for z in load_zones(self.store.dir(name)) if z.enabled and (kinds is None or zone_kind(z) in kinds)]
        if not zones:
            return None
        # ViTMatte / BiRefNet zones look at the edge picture (engine/picture.py); brush and threshold zones at the beauty
        pic = self.picture(name, "edge") if any(z.criterion == "matte" for z in zones) else self.loader
        # CoTracker3 (zone propagation) and ViTMatte run on the GPU in THIS process: Comfy keeps ~10 GB after a
        # MatAnyone pass and they crash (cuDNN) or thrash – release Comfy's models first (user decision 2026-10-14)
        self.release_comfy_gpu("strefy: śledzenie CoTracker3 / ViTMatte")
        import time
        prep: Dict[str, float] = {}          # plan docs/PLAN_EDGE_SPEED.md A6: work before the zone's model loop
        tq = time.perf_counter()
        holdout = None
        clean_fn = None
        if any(z.criterion == "matte" for z in zones):
            clean_fn, _ = self.clean_source()
        if any(z.criterion == "matte" and z.holdout for z in zones):
            holdout, _ = self.front_holdout(name, frames)
        prep["prep_holdout"] = time.perf_counter() - tq
        # matte zones: regions from their keys (propagation + cache of the transforms); other criteria: as before
        regions_by_zone, bg_by_zone = {}, {}
        region_s: Dict[str, float] = {}
        region_steps: Dict[str, Dict[str, float]] = {}
        for z in zones:
            # brush corrections (stage 2): keys propagated by CoTracker3 like the matte zones (local warp, no points on
            # parts / objects in front); the old threshold zones keep the single drawing moved by follow_transforms
            if z.criterion == "matte" or zone_kind(z) == "brush":
                tq = time.perf_counter()
                rt: Dict[str, float] = {}
                r, b, _ = self.zone_regions(name, z, list(frames), core, timings=rt)
                regions_by_zone[z.zone_id], bg_by_zone[z.zone_id] = r, b
                region_s[z.zone_id] = time.perf_counter() - tq
                region_steps[z.zone_id] = rt
        tracker = self._zone_tracker()
        s = min(1.0, 1024.0 / max(self.w, self.h))
        frames_small = lambda: ([cv2.resize(self.loader.frame(f), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                                 for f in frames], s)
        def zone_tr(z):
            fr = list(frames)
            if z.static or z.frame in core:
                return follow_transforms(z, fr, core, frames_small if tracker else None, tracker)
            # the zone's drawing frame lies outside these frames (preview window around another frame): follow the zone
            # over the span from its drawing frame to these frames, keep only the asked frames
            ext = list(range(min(fr[0], z.frame), max(fr[-1], z.frame) + 1))
            small = lambda: ([cv2.resize(self.loader.frame(f), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                              for f in ext], s)
            t = follow_transforms(z, ext, self._lazy_core(name, core), small if tracker else None, tracker)
            return {f: t[f] for f in fr}
        tq = time.perf_counter()
        tr = {z.zone_id: zone_tr(z) for z in zones if zone_kind(z) != "brush"}   # brush regions: zone_regions above
        prep["prep_transforms"] = time.perf_counter() - tq
        user = [f for f, k in self.store.keys(name).items() if k.get("author") == "user"]
        ma_run = None
        # MatAnyone engine, or the ViTMatte hybrid with a MatAnyone base (experiment 2026-10-15)
        if any(z.criterion == "matte" and (z.matting == "matanyone" or (z.matting == "vitmatte" and
               str((z.params or {}).get("hybrid", "") or "") == "matanyone")) for z in zones):
            fin = self._finalizer(name)
            ma_run = lambda seg, sf, core_, keys_, start, scale, tag: fin._matanyone_segment(seg, sf, core_, keys_, start, scale, tag)
        fg_by_zone = {}
        tq = time.perf_counter()
        for z in zones:
            if z.criterion == "matte":
                fg_fn, _ = self.zone_fg(name, z, list(frames))
                if fg_fn is not None:
                    fg_by_zone[z.zone_id] = fg_fn
        prep["prep_parts"] = time.perf_counter() - tq
        tq = time.perf_counter()
        # held frames: each picture is corrected once (ViTMatte / BiRefNet get it once, their smoothing in time works over
        # the different pictures), in the frame the user drew in, else the first; its copies take the result below
        P = self.core_pictures(name)
        drawn: Dict[int, str] = {}
        for z in zones:
            for f in zone_keys(z) if P and zone_kind(z) == "brush" else ():
                drawn[f] = max(drawn.get(f, ""), str(((z.params or {}).get("drawn") or {}).get(str(f)) or ""))
        fs = set(frames)
        of = {f: P.source(f, fs, drawn) for f in frames} if P else {}
        res = apply_zones(sorted(set(of.values())) if P else frames, core, pic.frame, zones, tr, user_keys=user, holdout=holdout,
                          progress=job_progress, clean=clean_fn, ma_run=ma_run,
                          regions_by_zone=regions_by_zone, bg_by_zone=bg_by_zone,
                          cache_for=lambda zid: ZoneCache(self.store.dir(name), zid),
                          plate_sig=lambda f: self.plate_sig(f, pic),
                          probs=probs, base_alpha=base_alpha, fg_by_zone=fg_by_zone or None)
        if P:
            for f in frames:
                a = of[f]
                for d in (res.core, res.removed, res.soft, res.flags, res.weights) if a != f else ():
                    if a in d:
                        d[f] = d[a]
                    else:
                        d.pop(f, None)
        prep["apply_zones_call"] = time.perf_counter() - tq     # all zones + composing (each zone's own phases inside)
        prep.update(getattr(res, "timings", None) or {})
        # shared preparation (holdout of objects in front, parts) is reported in every zone; the region (band area,
        # CoTracker3 point tracking) per zone
        for zid, zst in res.stats.items():
            if isinstance(zst, dict) and isinstance(zst.get("phases"), dict):
                zst["phases"].update({k: round(v, 2) for k, v in prep.items()})
                if zid in region_s:
                    zst["phases"]["region"] = round(region_s[zid], 2)
                    zst["phases"].update({k: round(v, 2) for k, v in region_steps.get(zid, {}).items()})
        return res

    def apply_zone(self, name: str, frames: Sequence[int], zone_id: Optional[str] = None, progress_cb=None,
                   stage: Optional[str] = None):
        """See _apply_zone. ViTMatte on the mask 1+2 (vitmatte_base = core): the base is only the mask 1+2 written as a
        version – when the core it holds differs from today's (an older version kept by its signature while the
        stabilised core changed, user report 2026-11-11 „Hair”, v001 of 2026-10-29), it is written again and the apply
        retried once instead of asking for „Przelicz finalnie” of a stage the user does not use."""
        try:
            return self._apply_zone(name, frames, zone_id, progress_cb, stage)
        except CoreChanged:
            from engine.stages import vitmatte_base
            if stage != "vitmatte" or vitmatte_base(self.store.get(name)) != "core":
                raise
            self.core_base_run(name, frames, progress_cb, force=True)
            return self._apply_zone(name, frames, zone_id, progress_cb, stage)

    def _apply_zone(self, name: str, frames: Sequence[int], zone_id: Optional[str] = None, progress_cb=None,
                    stage: Optional[str] = None):
        """„Zastosuj” (plan step 4): recompute ONLY the zones (cache: frames with an unchanged hash cost nothing) on the
        base alpha of the active version (runs/v###/alpha_base, written by "Przelicz finalnie" when zones exist) -> a new
        version runs/v### with QA + edge report. The core must be unchanged since that version (else 'Przelicz finalnie').
        `stage="vitmatte"` (stage 4 of the 2026-10-15 layout): the base is the object's `vitmatte_base` – the stage-3
        MatAnyone2 version (tool.stage_runs.matanyone, must be current) or the mask 1+2 written as a version
        (core_base_run) – only the brush + matte zones -> tool.stage_runs["vitmatte@<base>"] (+ "vitmatte")."""
        import shutil
        import time
        from engine.refine import ZONE_FEATHER_PX, apply_soft_override, next_run_dir, read_alpha, write_alpha_exr
        from engine.stages import matte_sig, stage_run, vitmatte_base
        from engine.zones import MissingFront  # noqa: F401  (raised by apply_zones -> 409 in the API)
        # plan docs/PLAN_EDGE_SPEED.md A6b (2026-10-28): wall seconds per phase of the whole „Zastosuj” -> run.json "timings"
        tm: Dict[str, float] = {}
        t_all = time.perf_counter()

        def tick(key: str, t0: float) -> float:
            t1 = time.perf_counter()
            tm[key] = tm.get(key, 0.0) + (t1 - t0)
            return t1
        tq = time.perf_counter()
        obj = self.store.get(name)
        run = obj["tool"].get("active_run")
        kinds = None
        vbase = None
        if stage == "vitmatte":
            vbase = vitmatte_base(obj)
            if vbase == "core":
                run = self.core_base_run(name, frames, progress_cb)
            elif vbase == "videomama":
                run, ok, why = stage_run(self.store, name, "videomama")
                if not run or not ok:
                    raise ValueError("najpierw etap VideoMaMa („▶ Policz VideoMaMa”)" + (f" – {why}" if why else "")
                                     + " albo inna baza ViTMatte")
            else:
                run, ok, why = stage_run(self.store, name, "matanyone")
                if not run or not ok:
                    raise ValueError("najpierw etap 3 MatAnyone2 („▶ Przelicz MatAnyone2”)" + (f" – {why}" if why else "")
                                     + " albo baza ViTMatte = rdzeń + poprawki")
            kinds = ("brush", "matte")
        if not run:
            raise ValueError("brak wersji – najpierw „Przelicz finalnie”")
        tq = tick("base_version", tq)          # vitmatte_base: the mask 1+2 written as a version (core_base_run)
        rdir = self.store.dir(name) / "runs" / run
        rj = json.loads((rdir / "run.json").read_text(encoding="utf-8"))
        segs = [CropSegment.from_dict(d) for d in rj.get("segments_def", [])]
        from engine.workarea import run_frames
        frames = [f for f in frames if f in set(run_frames(self.store.dir(name), run) or frames)]  # work area of the version
        if not (rdir / "alpha_base").exists():
            raise ValueError(f"{run}: brak alphy bazowej (wersja bez stref albo sprzed kroku 4) – „Przelicz finalnie”")
        # the version was computed from the (stabilised) core: compare / reuse the same core and probability maps
        if rj.get("group"):   # a group version (stages 3 / 4 on the whole): the same whole of the masks 1+2
            core, soft = self.group_core(name, frames), {}
        else:
            core, soft = self.core_with_soft(name, frames, self.keys(name), bool(rj.get("core_stabilize")))
        keys = self.keys(name)
        # the version's base alpha (edge mode without zones): ViTMatte zones with trimap_source=base build their trimap
        # from it instead of the SAM3 core (read lazily, only by such zones)
        from engine.export import run_alpha_loader
        # one decode of each base EXR (A6b, 2026-10-28): the zones' feather composing reads the base through `keep`,
        # the overlay below takes the same array back (`take`); kept as float16 – lossless for the half EXR (checked
        # per array, else float32) – and dropped once the overlay used it
        base_cache: Dict[str, np.ndarray] = {}

        def keep(p: Path) -> np.ndarray:
            k = str(p)
            if k in base_cache:
                return base_cache[k].astype(np.float32)
            a = read_alpha(p)
            h16 = a.astype(np.float16)
            base_cache[k] = h16 if np.array_equal(h16.astype(np.float32), a) else a
            return a

        def take(p: Path) -> np.ndarray:
            got = base_cache.pop(str(p), None)
            return got.astype(np.float32) if got is not None else read_alpha(p)
        base_alpha = run_alpha_loader(self.store.dir(name), run, self.w, self.h, sub="alpha_base", reader=keep)
        tq = tick("core", tq)
        zres = self.apply_zones(name, frames, core, keys, probs=soft, base_alpha=base_alpha, kinds=kinds)
        tq = tick("zones", tq)
        # the core must be the one the version was computed from: SAM3 core + the add / remove zones + shrink / grow
        # (exactly what „Przelicz finalnie” passed to the edge mode and saved in runs/v###/core)
        # (a VideoMaMa base was guided by the mask 1+2 as it is – no MatAnyone shrink / grow)
        cmp = ((zres.core if zres else core) if vbase == "videomama"
               else self._shifted_core(zres.core if zres else core, obj, keys, zres))
        for seg in segs:
            for f in frames[:: max(1, len(frames) // 12)]:
                if not (seg.first <= f <= seg.last):
                    continue
                c0 = cv2.imread(str(rdir / "core" / seg.seg_id / f"c_{f:04d}.png"), cv2.IMREAD_GRAYSCALE)
                if c0 is None or not np.array_equal(c0 > 127, extract_crop(cmp[f].astype(np.float32), seg) > 0.5):
                    raise CoreChanged("rdzeń (albo poprawki pędzlem) zmienił się od tej wersji – „Przelicz finalnie” "
                                      "(„▶ Przelicz MatAnyone2”) zamiast „Zastosuj”")
        new_dir = next_run_dir(self.store.dir(name))
        tq = tick("core_check", tq)
        per_seg: Dict[str, Dict[int, np.ndarray]] = {}
        # frames are independent (read the base, blend, write the EXR, link the base, copy the core) and the EXR / cv2
        # work releases the GIL: a thread pool per segment (plan A6b 2026-10-28); the same calls per frame -> the same
        # bits. Step timings are summed over the threads ("overlay_steps"), the wall time is "overlay".
        from concurrent.futures import ThreadPoolExecutor
        from engine.qa import default_workers
        ov_steps: Dict[str, float] = {}

        def overlay(seg, f):
            st: Dict[str, float] = {}
            t = time.perf_counter()
            base = take(rdir / "alpha_base" / seg.seg_id / f"a_{f:04d}.exr")
            t = _tick(st, "overlay_read_base", t)
            a = base
            if zres and f in zres.soft:
                sa, sarea = zres.soft[f]
                area = extract_crop(sarea.astype(np.float32), seg) > 0.5
                a = apply_soft_override(base, extract_crop(sa.astype(np.float32), seg), area,
                                        zres.feather_px or ZONE_FEATHER_PX,
                                        extract_crop(zres.weights[f], seg) if f in zres.weights else None)
            t = _tick(st, "overlay_blend", t)
            write_alpha_exr(new_dir / "alpha" / seg.seg_id / f"a_{f:04d}.exr", a)
            job_thumb(f, a, seg.crop)
            t = _tick(st, "overlay_write_exr", t)
            try:
                os.link(rdir / "alpha_base" / seg.seg_id / f"a_{f:04d}.exr", new_dir / "alpha_base" / seg.seg_id / f"a_{f:04d}.exr")
            except OSError:
                shutil.copyfile(rdir / "alpha_base" / seg.seg_id / f"a_{f:04d}.exr", new_dir / "alpha_base" / seg.seg_id / f"a_{f:04d}.exr")
            shutil.copyfile(rdir / "core" / seg.seg_id / f"c_{f:04d}.png", new_dir / "core" / seg.seg_id / f"c_{f:04d}.png")
            _tick(st, "overlay_copy_base_core", t)
            return a, st
        tq = time.perf_counter()
        with ThreadPoolExecutor(max_workers=default_workers()) as pool:
            for n, seg in enumerate(segs):
                sf = [f for f in frames if seg.first <= f <= seg.last]
                for sub in ("alpha", "alpha_base", "core"):
                    (new_dir / sub / seg.seg_id).mkdir(parents=True, exist_ok=True)
                res = {}
                for i, (f, (a, st)) in enumerate(zip(sf, pool.map(lambda f, s=seg: overlay(s, f), sf))):
                    job_progress("Zastosuj: nakładanie stref", i + 1, len(sf))
                    res[f] = a
                    for k, v in st.items():
                        ov_steps[k] = ov_steps.get(k, 0.0) + v
                per_seg[seg.seg_id] = res
                if progress_cb:
                    progress_cb("Zastosuj", n + 1, len(segs))
        tick("overlay", tq)
        from engine.refine import assemble_full
        tq = time.perf_counter()
        full = assemble_full(per_seg, segs, frames, self.w, self.h)
        tq = tick("assemble_full", tq)
        rj2 = {**rj, "run": new_dir.name, "applied_from": run, "applied_zone": zone_id,
               "zones": zres.stats if zres else {}, "created_at": datetime.now().isoformat(timespec="seconds")}
        for k in ("stage", "core_fix_sig", "settings_sig", "gpu_spill_gb", "clearfix"):   # the spill / clear plate: this job's own
            rj2.pop(k, None)
        if stage == "vitmatte":
            rj2.update(stage="vitmatte", base=vbase, matte_sig=matte_sig(self.store.dir(name)), aux_plates=self.aux_plates,
                       exposure=self.picture(name, "edge").tag)
        write_run_json(new_dir, rj2)
        tq = time.perf_counter()
        qa_t: Dict[str, float] = {}
        qa = self.run_qa(name, frames, full, segs, new_dir, removed=zres.removed if zres else None,
                         soft_areas={f: a for f, (_, a) in zres.soft.items()} if zres and zres.soft else None,
                         timings=qa_t)
        tq = tick("qa", tq)
        if zres:
            for f, fl in zres.flags.items():
                if f in qa.flags:
                    qa.flags[f].extend(("yellow", x) for x in fl)
                    if qa.colours.get(f) == "green":
                        qa.colours[f] = "yellow"
        job_progress("Raport krawędzi", 0, len(frames))
        tq = time.perf_counter()
        edge = self.edge_report(segs, frames, full, cmp, save_dir=new_dir / "edge", timings=qa_t)
        tq = tick("edge_report", tq)
        mode = rj.get("edge_mode", "matanyone")
        qa.edge = {**qa.edge, "before": edge["median_abs"], "pieces_to_fix": edge["n_fix"], "corrected": False,
                   "fix_available": bool(edge["n_fix"]) and mode != "backlit", "pieces": edge["pieces"]}
        write_json(new_dir / "edge" / "edge.json", {"schema": "matte_desk/edge_fix@1.0", "mode": mode,
                                                    "fix": [p["id"] for p in edge["pieces"]], "attempts": 0}, indent=1)
        write_json(new_dir / "qa.json", qa.to_dict(), indent=1, ensure_ascii=False)
        extra = {}
        if stage == "vitmatte":
            extra["stage_runs"] = {**(self.store.get(name)["tool"].get("stage_runs") or {}), f"vitmatte@{vbase}": new_dir.name,
                                   "vitmatte": new_dir.name}
        self.store.update(name, tool={"active_run": new_dir.name, "final_valid": True,
                                      "status": "QA OK" if qa.gate_ok else "QA: flagi", "stale_from": None, **extra})
        tick("write_state", tq)
        total = time.perf_counter() - t_all
        tm["other"] = max(0.0, total - sum(tm.values()))
        rj2["timings"] = {"total": round(total, 1), "frames": len(frames), **{k: round(v, 2) for k, v in tm.items()},
                          "qa_steps": {k: round(v, 2) for k, v in qa_t.items()},
                          "overlay_steps": {k: round(v, 2) for k, v in ov_steps.items()}}
        write_run_json(new_dir, rj2)
        stats = zres.stats if zres else {}
        if stage == "vitmatte":
            from engine.clearfix import after_stage   # „Popraw clear plate'em” (2026-12-14)
            new_dir = new_dir.parent / after_stage(self, name, stage, new_dir.name)
        return full, new_dir, {"computed": sum(int(v.get("computed", 0)) for v in stats.values()),
                               "cached": sum(int(v.get("cached", 0)) for v in stats.values()), "zones": stats}

    def run_qa(self, name: str, frames: Sequence[int], full: Dict[int, np.ndarray], segs: Sequence[CropSegment],
               run_dir: Path, removed: Optional[Dict[int, np.ndarray]] = None, attempts: Optional[int] = None,
               soft_areas: Optional[Dict[int, np.ndarray]] = None, timings: Optional[Dict[str, float]] = None):
        """`soft_areas`: per-frame area of soft `matte` zones – strands there are not QA "islands" (plan section 12).
        `timings` (plan A6b): filled with wall seconds per QA step ("qa:<progress label>", from label change to label
        change – the steps report progress sparsely, so a step's time runs until the next step's first report)."""
        import time
        from engine.qa import run_qa
        prog = job_progress
        if timings is not None:
            cur = {"label": None, "t": time.perf_counter()}

            def prog(label, done, total):
                now = time.perf_counter()
                if cur["label"] is not None:
                    k = f"qa:{cur['label']}"
                    timings[k] = timings.get(k, 0.0) + (now - cur["t"])
                cur["label"], cur["t"] = label, now
                job_progress(label, done, total)
        obj = self.store.get(name)
        if attempts is None:
            attempts = int(obj["tool"].get("auto_attempts", 0))
        cj = self.store.dir(name) / "core" / "core.json"
        fb = {int(k): v for k, v in json.loads(cj.read_text()).get("fwd_bwd_iou", {}).items()} if cj.exists() else {}
        # uint8 gray: _GrayCache keeps it as is and returns float32 (same values, no per-frame integrality check)
        gray = lambda f: cv2.cvtColor((np.clip(self.loader.read(f), 0, 1) * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
        # holes / islands inside the area of a soft `matte` zone are the zone's topology (gaps between strands), not
        # defects (plan section 12); holes from Remove zones were already allowed; holes of the core (mask 1+2, as
        # written to the run's core/) are the object's own shape – hygiene keeps them, QA does not flag them
        core_dir = run_dir / "core"

        def _core_holes(f):
            from engine.edge import enclosed_holes
            m = None
            for s in segs:
                p = core_dir / s.seg_id / f"c_{f:04d}.png"
                c = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) if p.exists() else None
                if c is not None:
                    c = paste_crop(c.astype(np.float32) / 255.0, s, self.w, self.h) > 0.5
                    m = c if m is None else (m | c)
            return enclosed_holes(m) if m is not None and m.any() else None

        def _allowed(f):
            m = removed[f] if removed else None
            ch = _core_holes(f)
            if ch is not None:
                m = ch if m is None else (m | ch)
            if soft_areas and f in soft_areas:
                # + 8 px: a pocket of the base's soft edge (alpha ~0.4) closed by the zone's strands lies just outside
                # the area (SH020 2026-10-13: 17-44 px slivers along the zone border) – zone topology, not a defect
                sa = cv2.dilate(soft_areas[f].astype(np.uint8), np.ones((17, 17), np.uint8)).astype(bool)
                m = sa if m is None else (m | sa)
            return m
        allowed = _allowed
        allowed_isl = (lambda f: soft_areas.get(f)) if soft_areas else None
        cgray = None
        if self.clean is not None:
            cgray = lambda f: cv2.cvtColor((np.clip(self.clean.read(f), 0, 1) * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
        # Display gray of the WHOLE frame for camera shift (ECC), flow and clear-plate agreement – user decision 2026-10-13:
        # the raw-EXR log-luma band (Z27 2b, `qa_gray_rows`) was 2x faster but its ECC compensated the camera worse on
        # SH010 (flicker median +26 % suknia / +7 % figure, clear-plate agreement 0.470 -> 0.429). Quality first: only
        # bit-identical speedups (parallel QA, fast EXR reader) are used here.
        qa = run_qa(frames, lambda f: full[f], gray, fb, seg_boundaries=[s.first for s in segs[1:]],
                    allowed_holes=allowed, attempts=attempts + 1, allowed_islands=allowed_isl,
                    flicker_map_path=run_dir / "flicker_map.png", flow_check=True, load_clean_gray=cgray,
                    gray_source="display_full", progress_cb=prog)
        if timings is not None and cur["label"] is not None:
            k = f"qa:{cur['label']}"
            timings[k] = timings.get(k, 0.0) + (time.perf_counter() - cur["t"])
        write_json(run_dir / "qa.json", qa.to_dict(), indent=1, ensure_ascii=False)
        return qa


class _FrameMap(Mapping):
    """{frame: array} over `frames` whose values are made by `make(f)` on each access (not kept)."""

    def __init__(self, frames: Sequence[int], make: Callable[[int], np.ndarray]):
        self._frames, self._set, self._make = list(frames), set(frames), make

    def __getitem__(self, f: int) -> np.ndarray:
        if f not in self._set:
            raise KeyError(f)
        return self._make(f)

    def __iter__(self):
        return iter(self._frames)

    def __len__(self) -> int:
        return len(self._frames)


def _merge_times(into: Dict[str, float], st: Dict[str, float]) -> None:
    """Sums the step timings of one pool task into `into` (in the calling thread)."""
    for k, v in st.items():
        into[k] = into.get(k, 0.0) + v


def _link_or_copy(src: Path, dst: Path) -> None:
    """dst = the same file as src: a hard link (no second write), a copy where the file system refuses links. A version
    rewritten in place (automatic „sliders on the result”): an existing link of src already holds the new bytes, an
    older separate file is replaced."""
    import shutil
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if os.path.samefile(src, dst):
            return
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


# ----------------------------------------------------------------------------- edge pieces (Z27 pkt 1)
class _LazyCore(dict):
    """Core masks: the given frames + any other frame with a core on disk, loaded on first access (`in` / [] / get)."""

    def __init__(self, base: Dict[int, np.ndarray], load: Callable[[int], np.ndarray]):
        super().__init__(base)
        self._load = load
        self._absent: set = set()

    def __contains__(self, f) -> bool:
        if dict.__contains__(self, f):
            return True
        try:
            self[f]
            return True
        except KeyError:
            return False

    def __missing__(self, f):
        if f in self._absent:
            raise KeyError(f)
        try:
            m = self._load(int(f))
        except (FileNotFoundError, KeyError, ValueError, TypeError):
            self._absent.add(f)
            raise KeyError(f)
        self[f] = m
        return m

    def get(self, f, default=None):
        try:
            return self[f]
        except KeyError:
            return default


def core_stabilize_on(obj: Dict[str, Any]) -> bool:
    """Object option core_stabilize (user decision 2026-10-14: ON by default, also for objects created before the
    option existed; switched off per object in the settings)."""
    v = obj.get("core_stabilize")
    if v is None:
        try:
            defs = json.loads((Path(__file__).resolve().parents[1] / "defaults.json").read_text(encoding="utf-8"))
            return bool(defs.get("core_stabilize", True))
        except Exception:
            return True
    return bool(v)


def crop_plate_mask(seg: CropSegment) -> np.ndarray:
    """Crop-space bool mask of the pixels that lie inside the plate (False = mirror padding of the square crop)."""
    side = int(seg.side)
    l, t, r, b = (int(v) for v in seg.pad)
    m = np.zeros((side, side), bool)
    m[t:side - b, l:side - r] = True
    return m


def piece_id(k) -> str:
    """Contour piece key (contour index, ~64 px chunk) -> stable string id used by the API / UI."""
    return f"{int(k[0])}_{int(k[1])}"


def save_edge_measure(path: Path, seg: CropSegment, m) -> None:
    keys = list(m.piece_median)
    np.savez(path, seg_id=np.array(seg.seg_id), points=m.points, normals=m.normals, offsets=m.offsets,
             widths=m.widths, pieces=np.array(m.pieces, np.int32).reshape(-1, 2),
             pm_keys=np.array(keys, np.int32).reshape(-1, 2),
             pm_vals=np.array([m.piece_median[k] for k in keys], np.float64))


def load_edge_measure(path: Path):
    from engine.edge import EdgeMeasure
    d = np.load(path, allow_pickle=False)
    pieces = [tuple(int(v) for v in r) for r in d["pieces"]]
    m = EdgeMeasure(d["offsets"], d["points"], d["normals"], pieces, d["widths"])
    m.piece_median = {(int(k[0]), int(k[1])): float(v) for k, v in zip(d["pm_keys"], d["pm_vals"])}
    return str(d["seg_id"]), m


def edge_pieces(meas_by_f: Dict[int, Any], fix: Dict[Any, bool]) -> List[Dict[str, Any]]:
    """Pieces to correct: id, frames, median offset (+ = halo -> shrink, - = cut -> grow), per-frame medians."""
    out = []
    for k in sorted(k for k, v in fix.items() if v):
        series = {f: m.piece_median[k] for f, (_s, m) in meas_by_f.items() if k in m.piece_median}
        if not series:
            continue
        vals = list(series.values())
        med = float(np.median(vals))
        out.append({"id": piece_id(k), "first": min(series), "last": max(series), "n_frames": len(series),
                    "median_px": round(med, 3), "kind": "halo" if med > 0 else "cut",
                    "per_frame": {str(f): round(v, 3) for f, v in sorted(series.items())}})
    return out


def qa_gray_rows(pattern: str, frames: Sequence[int]) -> Optional[Callable[[int, int, int], np.ndarray]]:
    """Row-band log-luminance reader for QA (Z27 2b) when the plate is plain RGB EXR, else None.
    NOT used by `ObjectPipeline.run_qa` (user decision 2026-10-13, see there) – kept for measurements / tools."""
    from engine.exr_io import read_log_luma_rows
    if not frames:
        return None
    p0 = frame_path(pattern, list(frames)[0])
    if p0.suffix.lower() != ".exr":
        return None
    try:
        if read_log_luma_rows(p0, 0, 1) is None:
            return None
    except Exception:
        return None

    def rows(f: int, y0: int, y1: int) -> np.ndarray:
        g = read_log_luma_rows(frame_path(pattern, f), y0, y1)
        if g is None:
            raise FileNotFoundError(frame_path(pattern, f))
        return g
    return rows
