# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""engine/roto_parts.py - stage Roto: the matte of a person as body parts (user decision 2026-12-27, docs/PLAN_ROTO_KRZYWE.md
„Podział na części ciała”): head with hair, torso, 2 x upper arm, 2 x forearm with hand, legs with trousers as one shape.

The joints come from Sapiens2-pose-0.4B (engine/sapiens2.py), in every picture. A pixel of the matte belongs to the nearest
bone, measured in half widths of its part; every part reaches a little past its cut and always covers its own width round its
bones, so neighbours overlap at the joints and the torso goes on under an arm in front of it. All parts together = the matte.
The outer edge of a part is the matte's own; an edge inside the figure (arm over torso) is only a guess from the bones.

`tracks()` gives what engine/roto.convert makes shapes of: outlines linked through the shot, each with its part."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from engine import roto_fingers as FI, roto_fit as F

BODY = ("head", "forearm_r", "forearm_l", "arm_r", "arm_l", "torso", "legs")       # left / right = the person's
PARTS = ("head",) + FI.parts("r") + FI.parts("l") + BODY[1:]                       # the order of the layers
LABEL = {"head": "Głowa", "torso": "Tułów", "arm_r": "Ramię P", "arm_l": "Ramię L", "forearm_r": "Przedramię P",
         "forearm_l": "Przedramię L", "legs": "Nogi",
         **{f"{n}_{s}": f"{t} {s.upper().replace('R', 'P')}" for s in "rl" for n, t in FI.LABEL.items()}}
# Sapiens2-pose, 308 points: 0-20 body and feet, 21-41 right hand, 42-62 left hand (41 / 62 = the wrists)
J = dict(l_sho=5, r_sho=6, l_elb=7, r_elb=8, l_hip=9, r_hip=10, l_kne=11, r_kne=12, l_ank=13, r_ank=14, r_wri=41, l_wri=62)
HAND = {"r": slice(21, 41), "l": slice(42, 62)}
SURE = 0.3                       # a joint below this score is taken from the pictures around
LAP = 0.5                        # how far (half widths of an arm) a part goes past its cut
GRID = 4                         # the bones' distances are counted on 1 / GRID of the picture
OWN_PIECE = 0.02                 # of the matte: a detached piece smaller than this is no body part


def steady(K: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Joints (T, N, 2) without single jumps: unsure ones interpolated between sure pictures, then half of a median of 3."""
    K = K.astype(np.float64).copy()
    t = np.arange(len(K))
    for j in range(K.shape[1]):
        ok = S[:, j] >= SURE
        if ok.any() and not ok.all():
            for a in (0, 1):
                K[~ok, j, a] = np.interp(t[~ok], t[ok], K[ok, j, a])
    if len(K) > 2:
        K[1:-1] = 0.5 * K[1:-1] + 0.5 * np.median([K[:-2], K[1:-1], K[2:]], 0)
    return K


def seen(S: np.ndarray) -> float:
    """How sure the model is of a person: shoulders, elbows and hips, the median of the shot."""
    return float(np.median(S[:, [J[k] for k in ("l_sho", "r_sho", "l_elb", "r_elb", "l_hip", "r_hip")]]))


def _seg(X: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    v = b - a
    t = np.clip(((X - a) @ v) / max(float(v @ v), 1e-6), 0, 1)
    return np.linalg.norm(X - (a + t[..., None] * v), axis=-1)


def _grid(box: Sequence[int], g: int) -> np.ndarray:
    x0, y0, w, h = box
    yy, xx = np.mgrid[0:-(-h // g), 0:-(-w // g)]
    return np.stack([xx, yy], -1) * float(g) + (g - 1) / 2 + np.array([x0, y0], np.float64)


def fields(K: np.ndarray, width: float, w: int, h: int, hands: Optional[Dict[str, float]] = None, body: bool = True) -> Dict[str, np.ndarray]:
    """{part: (h / GRID, w / GRID)}: the distance to the bones of each part in half widths of that part; `width` = shoulder to
    shoulder, px. `hands` {side: length px} are parts of their own; without `body` they lie on one part „body” = all the rest."""
    X = _grid((0, 0, w, h), GRID)
    k = lambda n: K[J[n]]                                             # noqa: E731
    D = {}
    for s, size in (hands or {}).items():
        b = FI.bones(K, s)
        D["hand_" + s] = FI.distance(X, sum(b.values(), []), _seg) / (2 * FI.HALF * size)
    if not body:
        D["body"] = np.full(X.shape[:2], 1.0)
        for s, size in (hands or {}).items():                         # the forearm begins at the wrist
            v = k(s + "_wri") - K[FI.FIRST[s] + 11]
            v = v / max(float(np.linalg.norm(v)), 1e-6) * size
            D["body"] = np.minimum(D["body"], _seg(X, k(s + "_wri") + 0.1 * v, k(s + "_wri") + 1.5 * v) / (0.35 * size))
        return {p: d.astype(np.float32) for p, d in D.items()}
    sho, hip = (k("l_sho") + k("r_sho")) / 2, (k("l_hip") + k("r_hip")) / 2
    up = (sho - hip) / max(float(np.linalg.norm(sho - hip)), 1e-6)
    D.update({"head": _seg(X, sho + up * 0.35 * width, sho + up * 0.8 * width) / (0.55 * width),
              "torso": _seg(X, sho - up * 0.15 * width, hip + up * 0.3 * width) / (0.475 * width)})
    for s in "lr":
        wr = k(s + "_wri")
        tip = wr + (K[HAND[s]].mean(0) - wr) * 1.6
        D["arm_" + s] = _seg(X, k(s + "_sho"), k(s + "_elb")) / (0.15 * width)
        D["forearm_" + s] = _seg(X, k(s + "_elb"), wr) / (0.15 * width)
        if "hand_" + s not in D:
            D["forearm_" + s] = np.minimum(D["forearm_" + s], _seg(X, wr, tip) / (0.15 * width))
    D["legs"] = np.min([_seg(X, k(a), k(b)) / (0.25 * width) for a, b in (("l_hip", "r_hip"), ("l_hip", "l_kne"), ("l_kne", "l_ank"),
                                                                           ("r_hip", "r_kne"), ("r_kne", "r_ank"))], 0)
    return {p: D[p].astype(np.float32) for p in PARTS if p in D}


def assign(D: np.ndarray, m: np.ndarray, own: float = OWN_PIECE, loose: Optional[int] = None, crumb: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """(D with every part in one piece, mask of small detached pieces of the matte `m`). A piece of a part that hangs apart
    from its largest one goes to the part it touches most; the part `loose` may have many, down to `crumb` pixels."""
    lab = np.where(m, D.argmin(0), -1)
    n, cc, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    small = np.isin(cc, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] < own * max(1, int(m.sum()))])
    lab[small] = -1
    D = D.copy()
    k3 = np.ones((3, 3), np.uint8)
    for _ in range(2):
        for p in range(len(D)):
            n, cc, st, _ = cv2.connectedComponentsWithStats((lab == p).astype(np.uint8), connectivity=8)
            for i in sorted(range(1, n), key=lambda i: -st[i, cv2.CC_STAT_AREA])[1:]:
                if p == loose and st[i, cv2.CC_STAT_AREA] > crumb:
                    continue
                x, y, bw, bh = st[i, :4]
                box = np.s_[max(0, y - 1):y + bh + 1, max(0, x - 1):x + bw + 1]
                a = cc[box] == i
                round_ = lab[box][(cv2.dilate(a.astype(np.uint8), k3) > 0) & ~a]
                round_ = round_[(round_ >= 0) & (round_ != p)]
                if not len(round_):
                    continue                                          # a piece of the matte of its own
                q = int(np.bincount(round_).argmax())
                lab[box][a] = q
                d = D[(slice(None),) + box]
                d[q][a], d[p][a] = np.minimum(d[q][a], d[p][a]), d[q][a] + 9.0
    return D, small


def _cut(alpha: np.ndarray, D: np.ndarray, unit: float, g: int, lap: float, back: float = 0.0, reach: float = 0.0, **how: Any) -> Tuple[List[Optional[np.ndarray]], np.ndarray]:
    """The matte cut along the distances `D` (N parts on 1 / g of the picture, in half widths = `unit` px);
    `back` = how far (half widths) the last part stands back from the others where they meet;
    `reach` = no overlap further than this from the bones (there the parts are equally far and it would run along the whole hand)."""
    h, w = alpha.shape
    m = cv2.resize(alpha, (D.shape[2], D.shape[1]), interpolation=cv2.INTER_AREA) > 0.5
    width_of = D
    D = D.copy()
    D[-1] += back
    D, small = assign(D, m, **how)
    big = lambda o: cv2.resize(o.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)      # noqa: E731
    rest = big(cv2.dilate(small.astype(np.uint8), np.ones((3, 3), np.uint8)))
    out: List[Optional[np.ndarray]] = []
    for i in range(len(D)):
        free = i == how.get("loose")                      # what is left over goes under nothing: it would show as crumbs along the fingers
        o = (0 if free else lap) - D[i] + np.delete(D, i, 0).min(0) if len(D) > 1 else np.full(D[i].shape, 9.0, np.float32)
        if reach:
            o = np.maximum(o - lap, np.minimum(o, reach - width_of[i]))
        if not free:
            o = np.maximum(o, 1.0 - width_of[i])
        o = cv2.GaussianBlur(o * unit, (0, 0), 1.5)
        k = np.clip(big(o) / 2 + 0.5, 0, 1) * (1 - rest)
        out.append(alpha * k if (k > 0.5).any() else None)
    return out, alpha * rest


def fingers(alpha: np.ndarray, K: np.ndarray, side: str, size: float, under: float = 0.0) -> Dict[str, np.ndarray]:
    """{finger / palm: its matte} of the matte of one hand; `under` = the thumb lies under the others."""
    ys, xs = np.flatnonzero((alpha > 0.02).any(1)), np.flatnonzero((alpha > 0.02).any(0))
    if not len(ys):
        return {}
    y0, x0 = max(0, int(ys[0]) - 8), max(0, int(xs[0]) - 8)
    a = alpha[y0:ys[-1] + 9, x0:xs[-1] + 9]
    unit = FI.HALF * size
    g = int(np.clip(unit // 6, 1, GRID))
    X, b = _grid((x0, y0, a.shape[1], a.shape[0]), g), FI.bones(K, side)
    names = [n for n in b if n != "thumb"] + ["thumb"]
    # outside a bent knuckle the palm and the finger are equally far (the same point is the nearest): the palm has it, not the noise
    D = np.stack([FI.distance(X, b[n], _seg) / unit + (0.05 if n != "palm" else 0) for n in names]).astype(np.float32)
    got, rest = _cut(a, D, unit, g, 0.3, back=under, reach=1.6, own=0.0)
    out = {}
    for n, v in zip(names, got):
        if v is not None:
            out[f"{n}_{side}"] = np.zeros_like(alpha)
            out[f"{n}_{side}"][y0:y0 + a.shape[0], x0:x0 + a.shape[1]] = v
    return out


def part_masks(alpha: np.ndarray, K: np.ndarray, width: float, hands: Optional[Dict[str, Tuple[bool, float, float]]] = None,
               body: bool = True) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """({part: its matte}, the matte of the small detached pieces). hands {side: (split into fingers here, length px, thumb hidden)}."""
    h, w = alpha.shape
    size = {s: v[1] for s, v in (hands or {}).items()}
    D = fields(K, width, w, h, size, body)
    names = list(D)
    unit = 0.15 * width if body else 2 * FI.HALF * float(np.mean(list(size.values())))
    how = {} if body else {"loose": names.index("body"), "own": 0.0, "crumb": (1.5 * unit / GRID) ** 2}
    got, rest = _cut(alpha, np.stack(list(D.values())), unit, GRID, LAP, **how)
    out = {n: a for n, a in zip(names, got) if a is not None}
    for s, (split, v, under) in (hands or {}).items():
        if split and f"hand_{s}" in out:
            out.update(fingers(out.pop(f"hand_{s}"), K, s, v, under))
    return out, rest


def frame_outlines(alpha: np.ndarray, K: np.ndarray, width: float, min_area: float, hands: Optional[Dict[str, Tuple[bool, float, float]]] = None,
                   body: bool = True) -> Dict[str, List[Dict[str, Any]]]:
    """{part: [its outline], "rest": [holes, detached pieces, everything that is no hand]} of one picture."""
    parts, rest = part_masks(alpha, K, width, hands, body)
    out: Dict[str, List[Dict[str, Any]]] = {"rest": F.outlines(rest, min_area)}
    if "body" in parts:                                   # its holes are the hands in front of it
        out["rest"] += [x for x in F.outlines(parts.pop("body"), min_area) if not x["hole"]]
    for p in PARTS:
        got = [x for x in (F.outlines(parts[p], min_area) if p in parts else []) if not x["hole"]]
        # a finger under others, cut by the gaps between them: which piece it is, tracks() decides over the whole shot
        out[p] = [x for x in got[:4] if x["area"] > 0.15 * got[0]["area"]] if p.rsplit("_", 1)[0] in FI.NAMES else got[:1]
    # the matte's own holes: a hole of a part may be an arm that lies in front of it
    out["rest"] += [x for x in F.outlines(alpha, min_area) if x["hole"]]
    return out


def _same_piece(run: Sequence[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """One piece per picture: large, and near the one in the pictures beside it (the cheapest way through all of them)."""
    if all(len(o) == 1 for o in run):
        return [o[0] for o in run]
    c = [np.array([np.mean(x["pts"], 0) for x in o]) for o in run]
    own = [np.array([1 - x["area"] / o[0]["area"] for x in o]) * o[0]["area"] ** 0.5 for o in run]
    cost, back = own[0], []
    for t in range(1, len(run)):
        way = cost[:, None] + np.linalg.norm(c[t - 1][:, None] - c[t][None], axis=2)
        back.append(way.argmin(0))
        cost = way.min(0) + own[t]
    i = [int(cost.argmin())]
    for b in reversed(back):
        i.append(int(b[i[-1]]))
    return [o[k] for o, k in zip(run, reversed(i))]


def tracks(per_frame: Sequence[Dict[str, List[Dict[str, Any]]]], link: Callable) -> List[Dict[str, Any]]:
    """[{part, hole, first, items}]: a part is one shape as long as it is there (whatever its overlap with the frame before);
    the rest is linked by overlap (`link`)."""
    out = []
    for p in PARTS:
        live = None
        for t, fr in enumerate(per_frame):
            o = fr[p]
            if not o:
                live = None
                continue
            if live is None:
                live = {"part": p, "hole": False, "first": t, "items": []}
                out.append(live)
            live["items"].append(o)
    for t in out:
        t["items"] = _same_piece(t["items"])
    return out + link([fr["rest"] for fr in per_frame])
