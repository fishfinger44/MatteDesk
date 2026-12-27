# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""engine/roto_fingers.py - stage Roto, „Palce” (user decision 2026-12-27): a hand as a palm and five fingers, for close-ups.
Works with the body parts (engine/roto_parts.py, which calls it) and without them (only the hands are cut out of the matte).

The joints are those of Sapiens2-pose-0.4B. A hand is split only in the pictures where the model is sure of it: of a hidden hand it
guesses, and lays the guess on the fingers of the hand in front (score 0.5 there, 0.9 for the seen one, 2026-12-27). Elsewhere the
hand is one shape. A thumb folded under the palm is less sure than the other fingers (0.9 of them): it gives way to what lies on it and
goes on under it. The edge between two fingers that touch is a guess from their bones: half way between them."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

NAMES = ("thumb", "index", "middle", "ring", "little")                       # the order of the joints: 4 each, tip first
LABEL = {"thumb": "Kciuk", "index": "Palec wskazujący", "middle": "Palec środkowy", "ring": "Palec serdeczny", "little": "Mały palec",
         "palm": "Śródręcze", "hand": "Dłoń"}
FIRST, WRIST = {"r": 21, "l": 42}, {"r": 41, "l": 62}
SURE = 0.7                       # mean score of a hand's joints
GAP, RUN = 4, 6                  # pictures: shorter doubts are passed over, a shorter sight is none
HALF = 0.1                       # half a finger, of the hand's length (wrist to knuckles)
MIN_FINGER = 4.0                 # x the accuracy: a thinner finger is not worth a shape


def parts(side: str) -> Tuple[str, ...]:
    return tuple(f"{n}_{side}" for n in NAMES + ("palm", "hand"))


def bones(K: np.ndarray, side: str) -> Dict[str, List[Tuple[np.ndarray, np.ndarray]]]:
    """{finger | "palm": its segments} of one hand; a finger starts a little past its knuckle (the web), the thumb at its own."""
    w, a = K[WRIST[side]], FIRST[side]
    out: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {"palm": []}
    knuckles = []
    for q, n in enumerate(NAMES):
        tip, p2, p1, base = (K[a + 4 * q + i] for i in range(4))
        start = p1 if n == "thumb" else base + 0.25 * (p1 - base)
        out[n] = [(start, p1), (p1, p2), (p2, tip + 0.3 * (tip - p2))] if n != "thumb" else [(p1, p2), (p2, tip + 0.3 * (tip - p2))]
        out["palm"] += [(w, base), (base, start)]
        if n != "thumb":
            knuckles.append(base)
    out["palm"] += list(zip(knuckles, knuckles[1:]))
    return out


def _runs(ok: np.ndarray) -> np.ndarray:
    ok = ok.copy()
    for value, least in ((False, GAP + 1), (True, RUN)):
        edge = np.flatnonzero(np.diff(ok.astype(int))) + 1
        for a, b in zip([0, *edge], [*edge, len(ok)]):
            if ok[a] == value and b - a < min(least, len(ok)):
                ok[a:b] = not value
    return ok


def hands(K: np.ndarray, S: np.ndarray, tol: float) -> Dict[str, Dict[str, Any]]:
    """{side: {on (T,) bool = split into fingers here, size = the hand's length px, under (T,) 0..1 = the thumb is hidden}}: the hands worth it; K, S = raw joints of the
    pictures (T, 308, 2), (T, 308)."""
    out = {}
    for s in "rl":
        a = FIRST[s]
        on = _runs(S[:, a:a + 21].mean(1) >= SURE)
        if not on.any():
            continue
        palm = np.linalg.norm(K[:, a + 11] - K[:, WRIST[s]], axis=1)
        middle = np.linalg.norm(K[:, a + 8] - K[:, a + 11], axis=1)
        size = float(np.median(np.maximum(palm, middle)[on]))                 # one of them is seen from the side more often than both
        if 2 * HALF * size >= MIN_FINGER * tol:
            sure = S[:, a:a + 20].reshape(len(S), 5, 4)[:, :, :3].mean(2)
            rel = sure[:, 0] / np.maximum(sure[:, 1:].mean(1), 1e-6)
            pad = np.pad(rel, 2, mode="edge")
            rel = np.median([pad[i:i + len(rel)] for i in range(5)], 0)
            out[s] = {"on": on, "size": size, "under": np.clip((0.95 - rel) / 0.05, 0, 1)}
    return out


def around(matte: np.ndarray) -> np.ndarray:
    """The matte's box with as much again round it: the model is surer of a hand when it sees where it belongs (0.9 for the whole
    picture, 0.7 for the hand's own box, 2026-12-27)."""
    a = np.asarray(matte) > 0.5
    ys, xs = np.flatnonzero(a.any(1)), np.flatnonzero(a.any(0))
    out = np.zeros(a.shape, np.float32)
    if len(ys):
        m = int(0.75 * max(ys[-1] - ys[0], xs[-1] - xs[0]))
        out[max(0, ys[0] - m):ys[-1] + m + 1, max(0, xs[0] - m):xs[-1] + m + 1] = 1
    return out


def distance(X: np.ndarray, segments: Sequence[Tuple[np.ndarray, np.ndarray]], seg: Callable) -> np.ndarray:
    return np.min([seg(X, a, b) for a, b in segments], 0)
