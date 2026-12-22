# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""Plate CONTENT check (NEXT_STEPS „sprawdzanie zgodności plate'ów przy ładowaniu”, user report 2026-10-17): a backlit /
clear plate of the right resolution but from another shot, or with the frame shifted, used to pass silently.

Method (exposure-independent – backlit and clear plates have other exposures and no object): per frame, luminance →
log → gradient magnitude at ≤ WORK_SIDE px; the beauty's and the plate's gradient images are compared by phase
correlation (shift, px of the full plate) and by normalised cross-correlation after that shift (score: same scene ≈ edges
in the same places). A few frames spread over the common range; the median decides.

    state  ok       same scene, shift <= SHIFT_OK_PX
           shifted  same scene, shifted by more  (→ „Dopasuj” = the existing alignment)
           other    low score: looks like another shot – a WARNING only, the plate is used (user 2026-12-14: who loads a
                    clear plate means it; only a wrong resolution keeps a plate out)
           unknown  no common frame / unreadable

A low score alone does not reject a plate: an object that fills the frame over a defocused set leaves no common edges
(SH180 2026-12-14: a perfect clear plate scored -0.11). Then the picture itself is compared in place (`background_match`):
the part of the frame with the same brightness (one exposure offset for the frame) must be large, structured and gone
when the plate is mirrored. A backlit (other light) is not rescued by it – as before.

Also the frame range against the beauty (missing frames = a note). BG (the comp target) and depth are not checked
(another image by design). Thresholds: `SCORE_OTHER`, `SHIFT_OK_PX` – calibrated on SH010 (tools/plate_match_calib.py).
"""
from __future__ import annotations

import glob
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

WORK_SIDE = 768          # long side of the compared gradient images
N_FRAMES = 3             # frames compared (spread over the common range)
SCORE_OTHER = 0.40       # median score below: another shot. SH010 2026-11-06: same scene 0.60–0.73, another shot 0.05–0.15, a mirrored beauty 0.16–0.29
SHIFT_OK_PX = 4.0        # full-plate px; above = shifted
BG_SIDE = 512            # long side of the in-place brightness compare
BG_TOL_EV = 0.15         # a pixel "agrees" within this after the frame's exposure offset
BG_MIN_FRAC = 0.40       # SH180 2026-12-14: the right clear plate 0.57, another shot 0.10-0.12, the plate mirrored 0.22-0.24
BG_MIN_RANGE_EV = 2.0    # the agreeing pixels must span this much (two flat black frames agree and prove nothing)
CHECKED = ("backlit", "cleanplate", "clean_plate")


def is_checked(name: str) -> bool:
    return name.startswith(CHECKED)


_TOKEN = re.compile(r"#+|%0?(\d*)d")


def is_still(pattern: str) -> bool:
    """A single image (no #### / %04d frame token), e.g. a one-frame clean plate held over the whole shot."""
    return not _TOKEN.search(Path(pattern).name)


def frames_of(pattern: str) -> Dict[int, str]:
    """frame number -> file of a #### / %04d sequence ({} for a still: no frame numbers – see `is_still`)."""
    m = _TOKEN.search(pattern)
    if not m or is_still(pattern):
        return {}
    n = len(m.group(0)) if m.group(0).startswith("#") else max(1, int(m.group(1) or 1))
    head, tail = pattern[:m.start()], pattern[m.end():]
    rx = re.escape(head) + r"(\d{%d,})" % n + re.escape(tail)
    out = {}
    for f in glob.glob(glob.escape(head) + "[0-9]" * n + "*" + glob.escape(tail)):
        mm = re.fullmatch(rx, f.replace("\\", "/")) or re.fullmatch(rx, f)
        if mm:
            out[int(mm.group(1))] = f
    return out


def plate_frames(beauty: Dict[int, str], plate_pattern: str) -> Dict[int, str]:
    """The plate's frames; a still stands for every beauty frame (when the file exists)."""
    if is_still(plate_pattern):
        return {f: plate_pattern for f in beauty} if os.path.isfile(plate_pattern) else {}
    return frames_of(plate_pattern)


def _lum(path: str) -> Optional[np.ndarray]:
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        return None
    if raw.dtype == np.uint8:
        img = raw.astype(np.float32) / 255.0
    elif raw.dtype == np.uint16:
        img = raw.astype(np.float32) / 65535.0
    else:
        img = raw.astype(np.float32)
    if img.ndim == 3:
        img = img[..., :3] @ np.array([0.0722, 0.7152, 0.2126], np.float32)   # BGR → luminance
    return img


def grad_image(lum: np.ndarray, side: int = WORK_SIDE) -> Tuple[np.ndarray, float]:
    """(normalised gradient magnitude of log luminance at <= side px, scale to full px)."""
    h, w = lum.shape
    s = min(1.0, side / max(h, w))
    small = cv2.resize(lum, (max(8, round(w * s)), max(8, round(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else lum
    lg = np.log(np.maximum(small, 1e-4))
    gx = cv2.Sobel(lg, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lg, cv2.CV_32F, 0, 1, ksize=3)
    g = np.sqrt(gx * gx + gy * gy)
    g = np.minimum(g, np.percentile(g, 99.5))          # a few hot edges must not rule the correlation
    g = (g - g.mean()) / (g.std() + 1e-6)
    return g.astype(np.float32), 1.0 / s


def compare(a: np.ndarray, b: np.ndarray) -> Tuple[Tuple[float, float], float]:
    """((dx, dy) of b against a in the gradient image's px, NCC after undoing it)."""
    win = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(a, b, win)
    m = np.float32([[1, 0, -dx], [0, 1, -dy]])
    bb = cv2.warpAffine(b, m, (b.shape[1], b.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mg = int(np.ceil(max(abs(dx), abs(dy)))) + 4      # the borders the shift invented do not count
    if 2 * mg + 8 > min(a.shape):                     # a tiny image / a huge shift: nothing left to compare
        return (float(dx), float(dy)), 0.0
    aa, bc = a[mg:-mg, mg:-mg], bb[mg:-mg, mg:-mg]
    aa = (aa - aa.mean()) / (aa.std() + 1e-6)
    bc = (bc - bc.mean()) / (bc.std() + 1e-6)
    return (float(dx), float(dy)), float((aa * bc).mean())


def background_match(lum_a: np.ndarray, lum_b: np.ndarray) -> Dict[str, Any]:
    """Same picture outside the object? {frac, range_ev, mirror, ok}: the part of the frame whose log2 luminance agrees
    in place, the brightness span of that part, the same part against the mirrored plate (chance agreement)."""
    def lg(x: np.ndarray) -> np.ndarray:
        s = min(1.0, BG_SIDE / max(x.shape))
        x = cv2.resize(x, (max(8, round(x.shape[1] * s)), max(8, round(x.shape[0] * s))), interpolation=cv2.INTER_AREA)
        return np.log2(np.clip(np.nan_to_num(x), 0, None) + 1e-3)

    def agree(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        d = a - b
        h, e = np.histogram(d, bins=np.arange(-8.0, 8.05, 0.1))
        g = float(e[int(h.argmax())]) + 0.05                       # exposure offset = the most common difference
        near = np.abs(d - g) < 0.2
        g = float(np.median(d[near])) if near.any() else g
        return np.abs(d - g) < BG_TOL_EV
    a, b = lg(lum_a), lg(lum_b)
    ok = agree(a, b)
    frac = float(ok.mean())
    rng = float(np.percentile(b[ok], 95) - np.percentile(b[ok], 5)) if ok.any() else 0.0
    mirror = float(agree(a, b[:, ::-1]).mean())
    return {"frac": round(frac, 3), "range_ev": round(rng, 2), "mirror": round(mirror, 3),
            "ok": bool(frac >= BG_MIN_FRAC and rng >= BG_MIN_RANGE_EV and mirror < 0.7 * frac)}


def pick_frames(common: Sequence[int], n: int = N_FRAMES) -> List[int]:
    c = sorted(common)
    if len(c) <= n:
        return c
    return [c[int(round(i * (len(c) - 1) / (n - 1)))] for i in range(n)]


def check(beauty_pattern: str, plate_pattern: str, n: int = N_FRAMES) -> Dict[str, Any]:
    """Content check of a backlit / clear plate against the beauty (module docstring)."""
    bf = frames_of(beauty_pattern)
    pf = plate_frames(bf, plate_pattern)
    out: Dict[str, Any] = {"plate_frames": [min(pf), max(pf)] if pf else None, "plate_count": len(pf),
                           "beauty_frames": [min(bf), max(bf)] if bf else None}
    missing = sorted(set(bf) - set(pf))
    out["missing"] = len(missing)
    if missing:
        out["missing_first"] = missing[:5]
    common = sorted(set(bf) & set(pf))
    if not common:
        return {**out, "state": "unknown", "why": "brak wspólnych numerów klatek z beauty"}
    rows, bgs = [], []
    for f in pick_frames(common, n):
        la, lb = _lum(bf[f]), _lum(pf[f])
        if la is None or lb is None or la.shape != lb.shape:
            continue
        ga, k = grad_image(la)
        gb, _ = grad_image(lb)
        (dx, dy), score = compare(ga, gb)
        bgs.append(background_match(la, lb))
        rows.append({"frame": f, "dx": round(dx * k, 1), "dy": round(dy * k, 1), "score": round(score, 3)})
    if not rows:
        return {**out, "state": "unknown", "why": "nie udało się odczytać klatek (inna rozdzielczość?)"}
    score = float(np.median([r["score"] for r in rows]))
    dx = float(np.median([r["dx"] for r in rows]))
    dy = float(np.median([r["dy"] for r in rows]))
    shift = float(np.hypot(dx, dy))
    out.update(frames=rows, score=round(score, 3), dx=round(dx, 1), dy=round(dy, 1), shift_px=round(shift, 1))
    if score < SCORE_OTHER:
        state = "other"
        good = [b for b in bgs if b["ok"]]
        out["bg"] = {"frac": round(float(np.median([b["frac"] for b in bgs])), 3), "ok": 2 * len(good) > len(bgs)}
        if out["bg"]["ok"]:          # the shift of unrelated edges means nothing here – „Zmierz” checks the alignment
            state = "ok"
            out.update(dx=0.0, dy=0.0, shift_px=0.0)
    elif shift > SHIFT_OK_PX:
        state = "shifted"
    else:
        state = "ok"
    return {**out, "state": state}


def describe(r: Optional[Dict[str, Any]]) -> Optional[str]:
    """One Polish line for stage 0 (EN in static/i18n/en.json); None = nothing to say."""
    if not r:
        return None
    st = r.get("state")
    miss = f"; brak {r['missing']} klatek z zakresu beauty" if r.get("missing") else ""
    if st == "other":
        return f"⚠ wygląda na inne ujęcie – sprawdź, czy to dobry plik (plate jest używany){miss}"
    if st == "shifted":
        return f"⚠ przesunięty o {r['shift_px']:.0f} px względem beauty – „Dopasuj” (wyrównanie){miss}"
    if st == "ok" and (r.get("bg") or {}).get("ok"):
        return f"✓ ta sama scena (tło zgodne w {100 * r['bg']['frac']:.0f}% kadru){miss}"
    if st == "ok":
        return f"✓ ta sama scena (podobieństwo {r['score']:.2f}){miss}"
    return f"? {r.get('why', 'nie sprawdzono')}{miss}"


# ----------------------------------------------------------------------------- cache in the project
def cache_key(beauty_pattern: str, plate_pattern: str) -> str:
    def stamp(p: str) -> str:
        fs = [(0, p)] if is_still(p) and os.path.isfile(p) else sorted(frames_of(p).items())
        if not fs:
            return "0"
        st = Path(fs[0][1]).stat()
        return f"{len(fs)}:{st.st_size}:{int(st.st_mtime)}"
    return f"{beauty_pattern}|{stamp(beauty_pattern)}|{plate_pattern}|{stamp(plate_pattern)}"


CACHE_NAME = "plate_match.json"   # in the tool's work folder (<work>/matte_desk/) – never the shot manifest
_LOCK = None
_RUNNING: set = set()


def _lock():
    global _LOCK
    if _LOCK is None:
        import threading
        _LOCK = threading.Lock()
    return _LOCK


def _load(work_dir: Path) -> Dict[str, Any]:
    import json
    try:
        return json.loads((Path(work_dir) / CACHE_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def cached(work_dir: Optional[Path], beauty_pattern: str, plate_pattern: str) -> Optional[Dict[str, Any]]:
    """The stored result for exactly these sequences (key = patterns + frame count / size / mtime of the first frame)."""
    if not work_dir or not beauty_pattern or not plate_pattern:
        return None
    d = _load(Path(work_dir))
    r = d.get(cache_key(beauty_pattern, plate_pattern))
    if r is None or (r.get("state") == "other" and "bg" not in r):   # „other” from before the background test: measure again
        return None
    return r


def forget(work_dir: Path, plate_pattern: str) -> None:
    """„Zmierz ponownie”: drop the stored results of this plate, the next ensure() measures again."""
    from engine.jsonio import write_json
    with _lock():
        d = _load(Path(work_dir))
        d = {k: v for k, v in d.items() if not k.split("|")[2:3] == [plate_pattern]}
        write_json(Path(work_dir) / CACHE_NAME, d)


def run(work_dir: Path, beauty_pattern: str, plate_pattern: str) -> Dict[str, Any]:
    """Compute and store (a few seconds: 3 frame pairs at full size are read)."""
    from engine.jsonio import write_json
    key = cache_key(beauty_pattern, plate_pattern)
    r = check(beauty_pattern, plate_pattern)
    with _lock():
        d = _load(Path(work_dir))
        d = {k: v for k, v in d.items() if not k.split("|")[2:3] == [plate_pattern]}   # older results of this plate go
        d[key] = r
        write_json(Path(work_dir) / CACHE_NAME, d)
    return r


def ensure(work_dir: Optional[Path], beauty_pattern: str, plate_pattern: str) -> Optional[Dict[str, Any]]:
    """The stored result, or None while it is computed in a background thread (started once per key)."""
    r = cached(work_dir, beauty_pattern, plate_pattern)
    if r is not None or not work_dir:
        return r
    key = cache_key(beauty_pattern, plate_pattern)
    with _lock():
        if key in _RUNNING:
            return None
        _RUNNING.add(key)
    import threading

    def go():
        try:
            run(Path(work_dir), beauty_pattern, plate_pattern)
        except Exception:   # unreadable plate etc.: no result, stage 0 keeps saying "sprawdzam"; never breaks the page
            pass
        finally:
            with _lock():
                _RUNNING.discard(key)
    threading.Thread(target=go, daemon=True, name="plate-match").start()
    return None
