# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""MergeMatte „auto wg tła” (user request 2026-12-06): the edge knobs set from the Comp background.

The goal is the palette's own QA measure „Tło w krawędzi” (engine/merge_matte.edge_bg): how far the comp's soft edge is
from a clean edge α · F + (1 − α) · BG (F = the object's interior colour, BG = the NEW background). A bright old sky
left in hair over a dark new background is a large distance; over a similar background it is small – so the best knobs
depend on the background, which is what the user asked for.

Search: coordinate descent over the knobs that move the edge colour towards the clean edge – Decontaminate (amount,
spread), Darken edge (amount, width), Match edge (amount, exposure). Alpha (choke / soften), light wrap / flare, bleed,
edge blur and the log curve are creative choices and stay as the user set them (wrap / flare move the edge AWAY from a
clean over on purpose, the measure would always switch them off). One frame (the current one), the edge band's bounding
box scaled down to `max_px` once (150 k px: the same choice as 400 k on the measured scenes, ~2.7× faster) and the candidate
values of one knob tried in parallel threads (numpy / OpenCV release the GIL, ~3×) – about 1–2 s on a 6K plate (was ~10 s,
user request 2026-12-06), no model, no GPU. `progress(done, total)` is called after every round (and may raise to cancel).
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from engine import merge_matte as mm

# (knob, candidate values) in search order – an amount before its width / exposure (a width means nothing at amount 0)
SEARCH: List[Tuple[str, Sequence[float]]] = [
    ("decon", (0.0, 0.25, 0.5, 0.75, 1.0)),
    ("decon_spread", (10.0, 20.0, 30.0, 50.0, 80.0)),
    ("darken", (0.0, 0.25, 0.5, 0.75, 1.0)),
    ("darken_width", (2.0, 4.0, 8.0, 14.0, 22.0)),
    ("match", (0.0, 0.25, 0.5, 0.75, 1.0)),
    ("match_exposure", (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0)),
]
AUTO_KNOBS = tuple(n for n, _ in SEARCH)
NEEDS = {"decon_spread": "decon", "darken_width": "darken", "match_exposure": "match"}   # skipped while the amount is 0
MIN_GAIN = 0.02     # % of full scale: a change smaller than this is not worth a non-neutral knob (keeps the comp simple)


def edge_rect(alpha: np.ndarray, pad: int) -> Optional[Tuple[int, int, int, int]]:
    """Bounding box (x, y, w, h) of the soft edge band 0.05 < α < 0.95 grown by pad px; None without a band."""
    band = (alpha > mm.EDGE_LO) & (alpha < mm.EDGE_HI)
    ys, xs = np.nonzero(band)
    if not len(xs):
        return None
    H, W = alpha.shape[:2]
    x0, y0 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
    x1, y1 = min(W, int(xs.max()) + 1 + pad), min(H, int(ys.max()) + 1 + pad)
    return x0, y0, x1 - x0, y1 - y0


def _crop(plate_srgb, alpha, bg_srgb, rect, max_px):
    x, y, w, h = rect
    s = min(1.0, float(np.sqrt(max_px / float(w * h))))
    pl = np.ascontiguousarray(plate_srgb[y:y + h, x:x + w], np.float32)
    a = np.ascontiguousarray(alpha[y:y + h, x:x + w], np.float32)
    b = np.asarray(bg_srgb, np.float32)
    b = np.ascontiguousarray(b[y:y + h, x:x + w]) if b.ndim == 3 else b
    if s < 1.0:
        sz = (max(1, round(w * s)), max(1, round(h * s)))
        pl = cv2.resize(pl, sz, interpolation=cv2.INTER_AREA)
        a = cv2.resize(a, sz, interpolation=cv2.INTER_AREA)
        if b.ndim == 3:
            b = cv2.resize(b, sz, interpolation=cv2.INTER_AREA)
    return pl, a, b, s


def auto_knobs(plate_srgb: np.ndarray, alpha: np.ndarray, bg_srgb, base: Mapping[str, object],
               max_px: int = 150_000, progress: Optional[Callable[[int, int], None]] = None,
               workers: Optional[int] = None) -> Dict[str, Any]:
    """Knobs = `base` with AUTO_KNOBS chosen to minimise „Tło w krawędzi” over `bg_srgb` (flat colour or image, display
    sRGB) on one frame. `base` must carry the effective log curve (as the preview gets it). Returns {knobs (only the
    AUTO_KNOBS), before (plain over), start (base knobs), after, evals, scale} – before / start / after = edge_bg dicts."""
    a_full = np.clip(np.asarray(alpha, np.float32), 0, 1)
    rect = edge_rect(a_full, pad=int(np.ceil(3 * mm.BLUR_SIGMA_PER_SIZE * 80)) + 8)
    if rect is None:
        raise ValueError("maska nie ma miękkiej krawędzi (0,05 < α < 0,95) – nie ma czego dopasować")
    pl, a, b, s = _crop(plate_srgb, a_full, bg_srgb, rect, max_px)
    base = mm.knobs(base)
    sp = mm.EDGE_SPREAD * s
    evals = 0

    def measure(k: Mapping[str, object]) -> Dict[str, Any]:
        nonlocal evals
        evals += 1
        ks = {**k, **{n: float(k[n]) * s for n in mm.PX_KNOBS}}
        comp = np.clip(mm.comp_srgb(pl, a, b, ks), 0, 1)
        a2 = a
        if ks["choke"] != 0 or ks["soften"] != 0:
            a2 = mm.blur(mm.filter_erode(a, ks["choke"]), ks["soften"])
        return mm.edge_bg(pl, a, comp, b, sp, comp_alpha=a2)

    def score(r: Dict[str, Any]) -> float:
        return float("inf") if r["mean_abs"] is None else float(r["mean_abs"])

    total = 3 + 2 * sum(len(v) for _, v in SEARCH)   # upper bound (pass 2 is skipped when pass 1 settles)
    tick = progress or (lambda done, tot: None)
    pool = ThreadPoolExecutor(max_workers=workers or max(1, min(6, (os.cpu_count() or 2) - 1)))
    try:
        before, start, best = pool.map(measure, [{**mm.KNOB_DEFAULTS, "log_curve": "none"}, base,
                                                 {**base, "decon": 0.0, "darken": 0.0, "match": 0.0, "match_exposure": 0.0}])
        if start["mean_abs"] is None:
            raise ValueError("maska nie ma pełnego wnętrza (α ≥ 0,95) – nie ma koloru obiektu do porównania")
        tick(evals, total)
        # start from neutral edge knobs (keep the user's creative knobs), then descend twice over the search list
        cur = {**base, "decon": 0.0, "darken": 0.0, "match": 0.0, "match_exposure": 0.0}
        for _ in range(2):
            changed = False
            for n, values in SEARCH:
                need = NEEDS.get(n)
                if need and float(cur[need]) == 0:
                    continue
                cand = [float(v) for v in values if float(cur[n]) != float(v)]
                results = list(pool.map(lambda v: measure({**cur, n: v}), cand))   # one round = the knob's values at once
                for v, r in sorted(zip(cand, results), key=lambda x: score(x[1])):
                    # a non-neutral value must win by MIN_GAIN; going back to neutral only needs to be no worse
                    neutral = v == float(mm.KNOB_DEFAULTS[n])
                    if score(r) < score(best) - (0.0 if neutral else MIN_GAIN) or (neutral and score(r) <= score(best)):
                        cur, best, changed = {**cur, n: v}, r, True
                    break   # only the round's best candidate is considered (as the serial search ended up with)
                tick(evals, total)
            if not changed:
                break
    finally:
        pool.shutdown(wait=True)
    tick(total, total)
    return {"knobs": {n: float(cur[n]) for n in AUTO_KNOBS}, "before": before, "start": start, "after": best,
            "evals": evals, "scale": round(s, 6), "rect": list(rect)}
