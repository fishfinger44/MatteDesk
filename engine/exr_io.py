# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""engine/exr_io.py - OpenEXR read/write that keeps the source encoding (SPEC 4c.3, 9).

"Zapis w kodowaniu źródła": same channels, pixel types (half/float), compression, metadata
(chromaticities, custom attributes) and data window as the source frame. Uses the legacy
OpenEXR Python API (InputFile/OutputFile), available in OpenEXR 3.x.

THE one place EXR files are written (user decision 2026-12-15): every module builds its header and calls `save` - never
OpenEXR.OutputFile or cv2.imwrite on its own (tests/test_exr_one_writer.py). The library's own worker threads are switched
on here: they are OFF by default and the Python binding holds the GIL, so thread pools did not help at all. Same bytes on
disk; a 4K plate frame 0.53 -> 0.07 s, a matte crop 0.045 -> 0.009 s, reading 0.37 -> 0.13 s. The exception: inputs for
ComfyUI (engine/comfy_io.py, uncompressed) and the low-resolution gain maps (engine/clean.py) go through cv2.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")   # before the first import of cv2
import cv2
import numpy as np

import Imath
import OpenEXR

EXR_THREADS_ENV = "MD_EXR_THREADS"      # 0 in the pool processes (engine/procpool.py): they already fill the cores


def set_threads() -> int:
    """Worker threads of the OpenEXR library in this process: MD_EXR_THREADS, else the cores, at most 16."""
    v = os.environ.get(EXR_THREADS_ENV, "").strip()
    n = int(v) if v.isdigit() else min(16, os.cpu_count() or 4)
    if hasattr(OpenEXR, "set_global_thread_count"):       # OpenEXR >= 3.3
        OpenEXR.set_global_thread_count(n)
    return n


set_threads()


def save(path: Union[str, Path], hdr: dict, planes: Dict[str, np.ndarray]) -> None:
    """Write one EXR: `planes` = {channel: array}, converted to the pixel type the header gives the channel."""
    data = {n: np.ascontiguousarray(planes[n]).astype(_PT[_ptype_name(ch)][1], copy=False).tobytes()
            for n, ch in hdr["channels"].items()}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    o = OpenEXR.OutputFile(str(path), hdr)
    try:
        o.writePixels(data)
    finally:
        o.close()


_PT = {
    "HALF": (Imath.PixelType(Imath.PixelType.HALF), np.float16),
    "FLOAT": (Imath.PixelType(Imath.PixelType.FLOAT), np.float32),
    "UINT": (Imath.PixelType(Imath.PixelType.UINT), np.uint32),
}


def _ptype_name(ch: "Imath.Channel") -> str:
    return str(ch.type)


def read_exr(path: Union[str, Path]) -> Tuple[Dict[str, np.ndarray], dict]:
    """Returns ({channel: float32 HxW array}, header). Header is the OpenEXR header dict (reusable for writing)."""
    f = OpenEXR.InputFile(str(path))
    try:
        hdr = f.header()
        dw = hdr["dataWindow"]
        w, h = dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1
        out = {}
        for name, ch in hdr["channels"].items():
            pt, dt = _PT[_ptype_name(ch)]
            out[name] = np.frombuffer(f.channel(name, pt), dtype=dt).reshape(h, w).astype(np.float32)
        return out, hdr
    finally:
        f.close()


def rgb_channel_names(channels: Dict[str, np.ndarray]) -> List[str]:
    """Names of the R, G, B channels (plain or layered like `rgba.R`)."""
    names = []
    for c in ("R", "G", "B"):
        cand = [n for n in channels if n == c or n.endswith("." + c)]
        if not cand:
            raise KeyError(f"no {c} channel in {sorted(channels)}")
        names.append(sorted(cand, key=len)[0])
    return names


def read_rgb(path: Union[str, Path]) -> np.ndarray:
    """HxWx3 float32 in **BGR** order (same as cv2.imread) for interop with the rest of the engine."""
    ch, _ = read_exr(path)
    r, g, b = rgb_channel_names(ch)
    return np.dstack([ch[b], ch[g], ch[r]])


def read_rgb_threaded(path: Union[str, Path]) -> np.ndarray:
    """`read_rgb` for loops that read many frames on threads: the OpenEXR binding holds the GIL, cv2 does not (8 threads,
    4K: 0.125 -> 0.048 s a frame). Plain R, G, B(, A) files whose data window is the display window; others: read_rgb."""
    f = OpenEXR.InputFile(str(path))
    try:
        hdr = f.header()
    finally:
        f.close()
    dw, sw = hdr["dataWindow"], hdr["displayWindow"]
    same = (dw.min.x, dw.min.y, dw.max.x, dw.max.y) == (sw.min.x, sw.min.y, sw.max.x, sw.max.y)
    if same and set(hdr["channels"]) in ({"R", "G", "B"}, {"R", "G", "B", "A"}):
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is not None and img.dtype == np.float32 and img.ndim == 3:
            return np.ascontiguousarray(img[..., :3])
    return read_rgb(path)


def write_exr_like(path: Union[str, Path], channels: Dict[str, np.ndarray], src_header: dict,
                   extra_attrs: Optional[dict] = None) -> None:
    """Write `channels` using the source header (pixel types, compression, metadata) unchanged."""
    hdr = dict(src_header)
    if extra_attrs:
        hdr.update(extra_attrs)
    save(path, hdr, channels)


def is_half(path: Union[str, Path]) -> bool:
    """Every channel of the file is half float."""
    f = OpenEXR.InputFile(str(path))
    try:
        return all(_ptype_name(ch) == "HALF" for ch in f.header()["channels"].values())
    finally:
        f.close()


def write_float_exr(path: Union[str, Path], img: np.ndarray) -> None:
    """A cv2-order image (BGR / BGRA) as a float32 ZIP EXR - what cv2.imwrite wrote, ~20x faster at 4K."""
    h, w = img.shape[:2]
    names = "BGRA"[:img.shape[2]]
    hdr = OpenEXR.Header(w, h)
    hdr["channels"] = {c: Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT)) for c in names}
    hdr["compression"] = Imath.Compression(Imath.Compression.ZIP_COMPRESSION)
    save(path, hdr, {c: img[..., i] for i, c in enumerate(names)})


def write_rgb_like(path: Union[str, Path], bgr: np.ndarray, src_path: Union[str, Path],
                   extra_attrs: Optional[dict] = None) -> None:
    """Replace R, G, B of the source frame by `bgr` (cv2 order); every other channel (alpha, layers) is copied."""
    f = OpenEXR.InputFile(str(src_path))
    try:
        hdr = f.header()
        names = hdr["channels"]
        b_g_r = rgb_channel_names(names)[::-1]
        # only the channels that are copied get decoded (a plain RGB plate: none – half of the write was this read)
        rest = [n for n in names if n not in b_g_r]
        dw = hdr["dataWindow"]
        shape = (dw.max.y - dw.min.y + 1, dw.max.x - dw.min.x + 1)
        ch = {n: np.frombuffer(f.channel(n), dtype=_PT[_ptype_name(names[n])][1]).reshape(shape) for n in rest}
    finally:
        f.close()
    if bgr.shape[:2] != shape:
        raise ValueError(f"write_rgb_like: image {bgr.shape[:2]} != source data window {shape}")
    img = bgr[..., :3]
    if img.dtype == np.float32 and all(_ptype_name(names[n]) == "HALF" for n in b_g_r):
        img = cv2.convertFp16(np.ascontiguousarray(img)).view(np.float16)    # = astype(float16), 4x faster
    ch.update({n: img[..., i] for i, n in enumerate(b_g_r)})
    write_exr_like(path, ch, hdr, extra_attrs)


def write_gray_exr(path: Union[str, Path], data: np.ndarray, half: bool = True,
                   channels: Tuple[str, ...] = ("R", "G", "B"), compression: str = "ZIP_COMPRESSION",
                   extra_attrs: Optional[dict] = None) -> None:
    """Single-plane image written into the given channels (e.g. alpha as rgb=a, or depth.disparity)."""
    h, w = data.shape[:2]
    hdr = OpenEXR.Header(w, h)
    pt = Imath.PixelType(Imath.PixelType.HALF if half else Imath.PixelType.FLOAT)
    hdr["channels"] = {c: Imath.Channel(pt) for c in channels}
    hdr["compression"] = Imath.Compression(getattr(Imath.Compression, compression))
    if extra_attrs:
        hdr.update(extra_attrs)
    plane = np.ascontiguousarray(data).astype(np.float16 if half else np.float32)
    save(path, hdr, {c: plane for c in channels})


# ----------------------------------------------------------------------------- fast reading (Z30)
# One OpenEXR `channels()` call decodes every requested channel in a single pass (ZIP/ZIPS decompress whole
# scanline blocks, so separate `channel()` calls – or cv2.imread + float conversion – decode the file several
# times). Optional scanline range: only the blocks covering rows y0..y1 are decompressed. Half data stays half
# (exact; float16 -> float32 is lossless), so `display_lut` can map it bit-identically to the float formula.

def _simple_layout(hdr: dict) -> Optional[Tuple[int, int, int, int]]:
    """(x0, y0, w, h) of the data window when it equals the display window (else None -> caller falls back)."""
    dw, dsp = hdr["dataWindow"], hdr.get("displayWindow", hdr["dataWindow"])
    if (dw.min.x, dw.min.y, dw.max.x, dw.max.y) != (dsp.min.x, dsp.min.y, dsp.max.x, dsp.max.y):
        return None
    return dw.min.x, dw.min.y, dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1


def read_half_rgb(path: Union[str, Path], y0: Optional[int] = None, y1: Optional[int] = None,
                  alpha: bool = False) -> Optional[np.ndarray]:
    """BGR(A) H x W x 3|4 array like `cv2.imread(path, IMREAD_UNCHANGED)` for plain R/G/B(/A) EXR files, read with
    one OpenEXR call. dtype float16 when all read channels are HALF (lossless), else float32. Rows [y0, y1)
    (image coordinates) only, when given. `alpha=True` adds the A channel when present (cv2 order BGRA).
    Returns None for layouts it does not mirror exactly (no plain R/G/B, data window != display window,
    non-float pixel types) – the caller then uses cv2.imread."""
    f = OpenEXR.InputFile(str(path))
    try:
        hdr = f.header()
        lay = _simple_layout(hdr)
        chs = hdr["channels"]
        if lay is None or not all(c in chs for c in ("R", "G", "B")):
            return None
        names = ["B", "G", "R"] + (["A"] if alpha and "A" in chs else [])
        types = {_ptype_name(chs[c]) for c in names}
        if not types <= {"HALF", "FLOAT"}:
            return None
        half = types == {"HALF"}
        pt, dt = _PT["HALF" if half else "FLOAT"]
        x0, top, w, h = lay
        a = 0 if y0 is None else max(0, int(y0))
        b = h if y1 is None else min(h, int(y1))
        if b <= a:
            return np.zeros((0, w, len(names)), dt)
        bufs = f.channels(names, pt, top + a, top + b - 1)
        return np.dstack([np.frombuffer(x, dtype=dt).reshape(b - a, w) for x in bufs])
    finally:
        f.close()


def imread_unchanged(path: Union[str, Path]) -> Optional[np.ndarray]:
    """Drop-in for `cv2.imread(path, cv2.IMREAD_UNCHANGED)` with the fast EXR reader (float32, same channels)."""
    import cv2
    p = Path(path)
    if p.suffix.lower() == ".exr" and p.exists():
        try:
            img = read_half_rgb(p, alpha=True)
        except Exception:
            img = None
        if img is not None:
            return img.astype(np.float32)
    return cv2.imread(str(p), cv2.IMREAD_UNCHANGED)


_LUTS: Dict[Tuple[float, float], np.ndarray] = {}
_LUT_MAX = 12     # an exposure slider being dragged asks for a new table at every step


def display_lut(white: float = 1.0, gamma: float = 1.0) -> np.ndarray:
    """PlateToDisplay (`engine.ingest.plate_to_display_float`) for every one of the 65 536 half values, float32.
    `display(x_half) = lut[x_half.view(uint16)]` – identical to the formula on float32(x_half)."""
    key = (float(white), float(gamma))
    lut = _LUTS.get(key)
    if lut is None:
        from engine.ingest import plate_to_display_float
        allh = np.arange(65536, dtype=np.uint32).astype(np.uint16).view(np.float16).astype(np.float32)
        with np.errstate(invalid="ignore", divide="ignore"):   # NaN / Inf entries behave as in the formula
            lut = plate_to_display_float(allh, white, gamma)
        if len(_LUTS) >= _LUT_MAX:
            _LUTS.clear()
        _LUTS[key] = lut
    return lut


def display_half(x: np.ndarray, white: float = 1.0, gamma: float = 1.0) -> np.ndarray:
    """PlateToDisplay of a float16 array through the LUT (float32 result)."""
    return display_lut(white, gamma)[np.ascontiguousarray(x, np.float16).view(np.uint16)]


_LUTS_U8: Dict[Tuple[float, float], np.ndarray] = {}


def display_half_u8_rgb(bgr: np.ndarray, white: float = 1.0, gamma: float = 1.0) -> np.ndarray:
    """`(display_half(bgr) * 255.0).astype(uint8)[..., ::-1]` (contiguous RGB) in one gather: the same
    elementwise float32 ops applied once to all 65 536 half values, channel flip done by the index view."""
    key = (float(white), float(gamma))
    lut8 = _LUTS_U8.get(key)
    if lut8 is None:
        with np.errstate(invalid="ignore"):
            lut8 = (display_lut(white, gamma) * 255.0).astype(np.uint8)
        if len(_LUTS_U8) >= _LUT_MAX:
            _LUTS_U8.clear()
        _LUTS_U8[key] = lut8
    return lut8[np.ascontiguousarray(bgr, np.float16).view(np.uint16)[..., ::-1]]


# ----------------------------------------------------------------------------- QA gray from the raw EXR (Z27 2b)
LOG_LUMA_RANGE = (-12.0, 4.0)   # log2 scene luminance mapped to 0..255 (16 stops, 1/16 EV per code value)


def log_luma(bgr: np.ndarray, lo: float = LOG_LUMA_RANGE[0], hi: float = LOG_LUMA_RANGE[1]) -> np.ndarray:
    """Scene-linear BGR -> log2 luminance (Rec.709 weights over the three channels – AP0 channels are strongly
    correlated, the mix is more robust to noise than one channel) on a FIXED scale 0..255, float16 (spacing
    <= 0.125 code = 0.008 EV; 2 B / px like the former uint8 display gray x 2). Fixed (not per frame), so the camera
    shift / flow / clear-plate measurements compare like with like between frames and plates."""
    import cv2
    x = np.ascontiguousarray(bgr, dtype=np.float32)
    lum = cv2.transform(x, np.array([[0.0722, 0.7152, 0.2126]], np.float32))   # one pass, ~15x faster than numpy
    lum = lum.reshape(x.shape[:2])
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        np.fmax(lum, np.float32(2.0 ** lo), out=lum)        # fmax: NaN -> floor; +Inf stays (clipped to 255 below)
        np.log2(lum, out=lum)
        lum -= np.float32(lo)
        lum *= np.float32(255.0 / (hi - lo))
    np.clip(lum, 0, 255, out=lum)
    return lum.astype(np.float16)


def read_log_luma_rows(path: Union[str, Path], y0: Optional[int] = None, y1: Optional[int] = None) -> Optional[np.ndarray]:
    """float16 log-luminance (0..255 scale) of rows [y0, y1) of a plain RGB EXR (one OpenEXR call, only those
    scanlines decoded); None when the layout is not supported (caller falls back)."""
    img = read_half_rgb(path, y0, y1)
    return None if img is None else log_luma(img)
