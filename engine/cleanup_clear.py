# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""The clear plate as the patch of Inpaint (user 2026-12-16: „pod spodem mamy gotowy clear plate, po co model?”).

Order of the sources when something is REMOVED (`clear_first`): the clear plate, then the model only in what it does not
cover; „tylko clear plate” never runs a model. „Zastąp” is always the model's (the clear plate has no new object), and so
is „tylko model”.

`ClearPatch.at(f)` = the clear plate's frame made to sit in the plate:
  * level: a smooth map of plate / clear plate per FRAME (the light changes while the shot runs: SH180_080, a puppet
    coming closer shades the set, 0.94 -> 0.87 in 12 frames), measured around the patch and only where both plates show
    the same background – their ratio is nearly the same in R, G and B (light, not content) and near the frame's median;
    where nothing can be measured the map goes to that median;
  * grain: what the plate has more of, measured once per shot on the same pixels (engine/cleanup3d/grain).
"""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

SMALL = 1024              # the level is measured on frames of at most this long side
BLUR_REL = 0.003          # blur before the ratio (x long side): detail is not level
SMOOTH_REL = 0.025        # smoothness of the level map (x long side)
MIN_LEVEL = 0.05          # darker pixels (brightest channel) carry no reliable ratio
CHROMA_MAX = 1.06         # largest / smallest channel ratio above this = other content, not light
RATIO_LIMIT = (0.6, 1.6)
RATIO_SPREAD = 0.12       # |log ratio - median| beyond this = not the same background
MIN_SHARE = 0.002         # share of the frame that must be measurable
MIN_OVERLAP_PX = 8.0      # the model draws at least this far over the clear plate around a hole
HOLE_MODEL_SHARE = 0.005  # more of the patch than this without a clear plate -> the model; less -> LaMa / OpenCV

Frame = Callable[[int], Optional[Tuple[np.ndarray, np.ndarray]]]


def clear_first(s: Dict[str, Any]) -> bool:
    """Does the clear plate go before the model with these settings?"""
    return s.get("fill") in ("auto", "cleanplate") and (s.get("prompt_mode") or "remove") != "replace"


def valid_area(img: np.ndarray, original: Optional[Callable[[], Optional[np.ndarray]]] = None) -> np.ndarray:
    """bool: where the ALIGNED clear plate has a picture. The shift leaves an exactly black border; a pixel that is black
    in the plate before the alignment too (a black sky, 8-bit) is picture. Negative noise of an EXR is picture."""
    zero = ~np.asarray(img).any(axis=2)
    if not zero.any():
        return ~zero
    o = original() if original is not None else None
    if o is not None and o.shape[:2] == img.shape[:2]:
        zero &= o[..., :3].any(axis=2)
    return ~zero


def level_map(plate: np.ndarray, clear: np.ndarray, avoid: np.ndarray, ok: np.ndarray,
              box: Optional[Tuple[int, int, int, int]] = None) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[List[float]]]:
    """(gain map h x w x 3 or None, bool map of the pixels it was measured on, the median per channel).
    `box` (x0, y0, x1, y1) = the maps only there (the patch is a small part of a 4K frame)."""
    h, w = plate.shape[:2]
    sc = min(1.0, SMALL / float(max(h, w)))
    size = (max(1, round(w * sc)), max(1, round(h * sc)))
    long = max(size)
    small = lambda x: cv2.GaussianBlur(cv2.resize(np.asarray(x, np.float32), size, interpolation=cv2.INTER_AREA), (0, 0),  # noqa: E731
                                       max(0.8, BLUR_REL * long))
    p, c = small(plate), small(clear)
    k = 2 * int(np.ceil(3 * BLUR_REL * long)) + 3          # what the blur mixes with the object stays out
    bad = cv2.resize((avoid | ~ok).astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0
    bad = cv2.dilate(bad.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    r = p / np.maximum(c, 1e-6)
    lo, hi = r.min(axis=2), r.max(axis=2)
    use = ~bad & (c.max(axis=2) > MIN_LEVEL) & (p.min(axis=2) > 0) & (lo > RATIO_LIMIT[0]) & (hi < RATIO_LIMIT[1])
    use &= hi <= CHROMA_MAX * np.maximum(lo, 1e-6)
    need = max(64, int(MIN_SHARE * use.size))
    if int(use.sum()) < need:
        return None, None, None
    lr = np.log(np.maximum(r, 1e-6))
    med = np.median(lr[use], axis=0)
    use &= np.abs(lr - med).max(axis=2) < RATIO_SPREAD
    use = cv2.erode(use.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0      # the fringes of moving edges
    if int(use.sum()) < need:
        return None, None, None
    med = np.median(lr[use], axis=0)
    u = use.astype(np.float32)
    sg = SMOOTH_REL * long
    den = cv2.GaussianBlur(u, (0, 0), sg)[..., None]
    num = cv2.GaussianBlur((lr - med) * u[..., None], (0, 0), sg)
    g = np.exp(med + num / (den + 0.02)).astype(np.float32)
    x0, y0, x1, y1 = box or (0, 0, w, h)
    sx, sy = size[0] / w, size[1] / h                       # the sampling of cv2.resize, for the box alone
    M = np.array([[sx, 0, (x0 + 0.5) * sx - 0.5], [0, sy, (y0 + 0.5) * sy - 0.5]], np.float64)
    up = lambda x, i: cv2.warpAffine(x, M, (x1 - x0, y1 - y0), flags=i | cv2.WARP_INVERSE_MAP,  # noqa: E731
                                     borderMode=cv2.BORDER_REPLICATE)
    return up(g, cv2.INTER_LINEAR), up(use.astype(np.uint8), cv2.INTER_NEAREST) > 0, [float(x) for x in np.exp(med)]


class ClearPatch:
    """The clear plate levelled and grained to the plate. `frame(f)` -> (BGR, bool / 0..1 where it has a picture) or
    None; `mask(f)` = the patch (0..1); `s` = the Cleanup settings (tone, grain, grain_strength)."""

    def __init__(self, frame: Frame, plate: Callable[[int], np.ndarray], mask: Callable[[int], np.ndarray],
                 s: Dict[str, Any], linear: bool):
        self.frame, self.plate, self.mask, self.s, self.linear = frame, plate, mask, s, linear
        self._shot: Optional[Dict[str, Any]] = None
        self._lock = threading.Lock()
        self._cov: Dict[int, Optional[Tuple[Tuple[int, int], np.ndarray]]] = {}      # packed bits, every frame of the shot fits
        self.gains: Dict[int, Optional[List[float]]] = {}
        self.stats: Dict[int, Dict[str, Any]] = {}

    def covered(self, f: int) -> Optional[np.ndarray]:
        """bool: where the clear plate has a picture in frame f; None = it has no such frame."""
        f = int(f)
        if f not in self._cov:
            got = self.frame(f)
            self._cov[f] = None if got is None else self._pack(got[1])
        c = self._cov[f]
        return None if c is None else np.unpackbits(c[1], count=c[0][0] * c[0][1]).reshape(c[0]).astype(bool)

    @staticmethod
    def _pack(ok: np.ndarray) -> Tuple[Tuple[int, int], np.ndarray]:
        b = np.asarray(ok) > 0.5
        return b.shape, np.packbits(b)

    def hole_mask(self, gen: Callable[[int], np.ndarray], margin_px: float) -> Callable[[int], np.ndarray]:
        """f -> the video model's mask when it fills only the holes: its whole mask (`gen`, cu.gen_mask_fn) where the
        clear plate has no picture, grown by the generation margin (at least MIN_OVERLAP_PX) over the clear plate."""
        from engine.cleanup import grow_hard

        def at(f: int) -> np.ndarray:
            g, c = np.asarray(gen(f), np.float32), self.covered(f)
            if c is None:
                return g
            g = g * ~c
            return grow_hard([g], max(MIN_OVERLAP_PX, float(margin_px))) if g.any() else g
        return at

    def under(self, f: int) -> np.ndarray:
        """The plate with the clear plate already in the patch: what the model gets, so that it continues the real
        background into the hole and never sees the removed object next to it."""
        plate = self.plate(f).astype(np.float32)
        m = self.mask(f)
        got = self.at(f, plate, m) if (m > 0).any() else None
        if got is None:
            return plate
        a = (m * got[1])[..., None]
        return plate * (1.0 - a) + got[0] * a

    def holes(self, frames: Sequence[int]) -> Dict[str, Any]:
        """{"px", "share", "frames"}: the part of the patch the clear plate does not cover."""
        def one(f: int) -> Tuple[int, int]:
            m = self.mask(f) > 0
            c = self.covered(f)
            return int(m.sum()), int(m.sum()) if c is None else int((m & ~c).sum())
        with ThreadPoolExecutor(max_workers=6) as ex:
            res = list(ex.map(one, frames))
        total, miss = sum(a for a, _ in res), sum(b for _, b in res)
        return {"px": miss, "share": miss / total if total else 0.0, "frames": [f for f, (_, b) in zip(frames, res) if b]}

    def _levelled(self, f: int, plate: np.ndarray, m: np.ndarray, box: Tuple[int, int, int, int]):
        """(picture, levelled in `box`; ok; the pixels of `box` where both plates show the same background or None)"""
        got = self.frame(f)
        if got is None:
            return None
        img, ok = np.asarray(got[0], np.float32), np.asarray(got[1]) > 0.5
        if int(f) not in self._cov:
            self._cov[int(f)] = self._pack(ok)
        gain, same, med = level_map(plate, img, m > 0, ok, box)
        self.gains[int(f)] = med
        if gain is not None and self.s.get("tone", True):
            x0, y0, x1, y1 = box
            img = img.copy()
            img[y0:y1, x0:x1] *= gain
        return img, ok, same

    def _box(self, m: np.ndarray) -> Tuple[int, int, int, int]:
        from engine.cleanup import GRAIN_PAD_PX as pad
        h, w = m.shape[:2]
        on = (m > 0).astype(np.uint8)
        if not cv2.countNonZero(on):
            return 0, 0, w, h
        x, y, bw, bh = cv2.boundingRect(on)
        return max(0, x - pad), max(0, y - pad), min(w, x + bw + pad), min(h, y + bh + pad)

    def prepare(self, frames: Sequence[int]) -> None:
        """The shot's grain, measured once on a few frames."""
        from engine import cleanup as cu
        from engine.cleanup3d import grain as GR
        with self._lock:
            if self._shot is not None:
                return
            mode = GR.clean_mode(self.s.get("grain"))

            def one(f: int):
                m = self.mask(f)
                if not (m > 0).any():
                    return None
                plate = np.asarray(self.plate(f), np.float32)
                x0, y0, x1, y1 = box = self._box(m)
                got = self._levelled(f, plate, m, box)
                if got is None or got[2] is None:
                    return None
                c = np.s_[y0:y1, x0:x1]
                return GR.measure(plate[c], got[0][c], got[2] & ~(m[c] > 0), self.linear)
            pick = list(frames)[::max(1, int(np.ceil(len(frames) / cu.GRAIN_FRAMES)))] if mode != "off" else []
            with ThreadPoolExecutor(max_workers=cu.FRAME_WORKERS) as ex:      # frames of 4K EXR: reading is the cost
                ms = list(ex.map(one, pick))
            meas = GR.combine(ms)
            self._shot = {"meas": meas, "added": GR.decide(meas, mode)}

    def at(self, f: int, plate: Optional[np.ndarray] = None, m: Optional[np.ndarray] = None
           ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        from engine.cleanup3d import grain as GR
        plate = np.asarray(self.plate(f), np.float32) if plate is None else plate
        m = self.mask(f) if m is None else m
        x0, y0, x1, y1 = box = self._box(m)
        got = self._levelled(f, plate, m, box)
        if got is None:
            return None
        img, ok, _ = got
        self.prepare([f])          # a preview: no run measured the shot before
        shot = self._shot or {}
        st: Dict[str, Any] = {"grain": {"added": False, "mode": GR.clean_mode(self.s.get("grain")), "shot": True}}
        if shot.get("added") and (m > 0).any():
            c = np.s_[y0:y1, x0:x1]
            on = m[c] > 0
            img = img.copy()
            img[c] = GR.apply(img[c], plate[c], on, ~on, on.astype(np.float32), int(f), self.s, self.linear, st,
                              meas=shot["meas"])
        self.stats[int(f)] = st
        return img, ok.astype(np.float32)

    def notes(self) -> List[str]:
        from engine.cleanup import frame_ranges
        bad = sorted(f for f, g in self.gains.items() if g is None)
        return [f"Clear plate nie zgadza się z beauty wokół obiektu w {frame_ranges(bad)} – poziom niewyrównany, "
                "sprawdź te klatki"] if bad and self.s.get("tone", True) else []

    def report(self) -> Dict[str, Any]:
        return {"level": {str(f): [round(x, 4) for x in g] if g else None for f, g in sorted(self.gains.items())},
                "levelled": bool(self.s.get("tone", True))}

    def grain_report(self) -> Optional[Dict[str, Any]]:
        from engine.cleanup3d import grain as GR
        out = GR.summary(self.stats)
        sm = (self._shot or {}).get("meas")
        if out is not None and sm is not None:
            out.update(plate=round(float(np.mean(sm["plate_sigma"])), 5), patch=round(float(np.mean(sm["patch_sigma"])), 5),
                       measured=int(sm.get("frames") or 0), shot=True)
        return out
