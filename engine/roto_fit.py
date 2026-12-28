# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""engine/roto_fit.py - a finished matte as Bezier shapes: the SAME few points in every frame (docs/PLAN_ROTO_KRZYWE.md,
trial 2026-12-26 in experiments/roto_curves). Geometry only, no files, no project; engine/roto.py keeps the state.

outlines() -> link() (which outline is the same shape in the next frame) -> follow() (720 samples of the outline carried
frame after frame) -> pick_knots() (points chosen for the WHOLE shot) -> fit_frames() (arcs in every frame) -> raster().

A shape in a frame = theta (P, 3, 2): point, in handle, out handle as absolute positions in OpenCV pixel coordinates (0, 0 =
the centre of the first pixel). `to_spline` / `from_spline` = the one curve format of the program (engine/curves.py), where the
handles are relative to the point and 0, 0 is the corner of the picture."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

SAMPLES = 720                    # samples of a long outline; a short one gets fewer (one per SAMPLE_PX)
SAMPLE_PX = 4.0
SOFT_K = 2.5                     # width of a soft edge (px) = this x its sigma
CUSP_DEG = 20.0                  # handles bent more than this in half of the frames = a corner


# ----------------------------------------------------------------------------- outlines of one frame
def outlines(alpha: np.ndarray, min_area: float, level: float = 0.5) -> List[Dict[str, Any]]:
    """The outlines of one matte at `level`, sub-pixel, largest first: {pts, hole, area, box, soft, soft_at}. `soft` = sigma
    (px) of the matte's edge, measured across the outline; `soft_at` = the same at every point (a run of 15 px)."""
    a = np.asarray(alpha, np.float32)
    ys, xs = np.flatnonzero((a > level).any(axis=1)), np.flatnonzero((a > level).any(axis=0))
    if not len(ys):
        return []
    y0, x0 = max(0, int(ys[0]) - 8), max(0, int(xs[0]) - 8)
    # 4 px of black around: an object cut by the picture's edge is a closed outline along that edge
    a = np.pad(a[y0:ys[-1] + 9, x0:xs[-1] + 9], 4)
    off_xy = np.array([x0 - 4, y0 - 4], np.float64)
    cs, hi = cv2.findContours((a > level).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    sm = cv2.GaussianBlur(a, (0, 0), 1.0)
    off = np.arange(-3, 3.01, 0.25)
    out = []
    for i, c in enumerate(cs):
        area = cv2.contourArea(c)
        if area < min_area or len(c) < 12:
            continue
        hole = bool(hi[0][i][3] >= 0)
        p = c[:, 0].astype(np.float64)
        if hole:
            p = p[::-1]
        n = normals(p, 4)
        q = p[:, None] + n[:, None] * off[None, :, None]
        v = cv2.remap(sm, q[..., 0].astype(np.float32), q[..., 1].astype(np.float32), cv2.INTER_LINEAR) - level
        d = np.where((v[:, :-1] * v[:, 1:]) <= 0, np.abs(off[:-1] + .125), 9)
        j = d.argmin(1)
        r = np.arange(len(p))
        v0, v1 = v[r, j], v[r, j + 1]
        dv = np.where(np.abs(v0 - v1) < 1e-9, 1, v0 - v1)
        hit = d[r, j] < 9
        p = p + n * np.where(hit, off[j] + 0.25 * v0 / dv, 0)[:, None]
        slope = np.where(hit, np.abs(v0 - v1) / 0.25, np.nan)
        sigma = lambda x: np.sqrt(np.maximum(0.0, (0.399 / np.maximum(x, 0.01)) ** 2 - 1.0))      # noqa: E731  minus the blur of `sm`
        soft = float(sigma(np.nanmedian(slope))) if hit.any() else 0.0
        m = np.where(hit, slope, 0.0)
        run = lambda x: np.convolve(np.concatenate([x[-7:], x, x[:7]]), np.ones(15), "valid")     # noqa: E731
        near = run(m) / np.maximum(run(hit.astype(float)), 1e-9)
        out.append({"pts": p + off_xy, "hole": hole, "area": float(area), "soft": soft,
                    "soft_at": np.where(run(hit.astype(float)) > 0, sigma(near), soft).astype(np.float32),
                    "box": [*(p.min(0) + off_xy), *(p.max(0) + off_xy)]})
    return sorted(out, key=lambda o: -o["area"])


def _overlap(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    """IoU of two outlines (drawn small: at most 192 px)."""
    x0, y0 = min(a["box"][0], b["box"][0]), min(a["box"][1], b["box"][1])
    x1, y1 = max(a["box"][2], b["box"][2]), max(a["box"][3], b["box"][3])
    s = min(1.0, 192.0 / max(x1 - x0, y1 - y0, 1.0))
    size = (int((y1 - y0) * s) + 3, int((x1 - x0) * s) + 3)
    m = []
    for o in (a, b):
        k = np.zeros(size, np.uint8)
        cv2.fillPoly(k, [np.round((o["pts"] - [x0, y0]) * s + 1).astype(np.int32)], 1)
        m.append(k > 0)
    return float((m[0] & m[1]).sum()) / max(1, int((m[0] | m[1]).sum()))


def link(per_frame: Sequence[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Outlines of consecutive pictures -> shapes [{hole, first (index), items}]: the best overlap in the next frame, for a
    small fast shape without overlap the nearest one of a similar size. An outline without a partner ends / starts a shape."""
    done, live = [], []
    for t, outs in enumerate(per_frame):
        cand = []
        for i, tr in enumerate(live):
            a = tr["items"][-1]
            for j, b in enumerate(outs):
                if a["hole"] != b["hole"]:
                    continue
                ca, cb = np.add(a["box"][:2], a["box"][2:]) / 2, np.add(b["box"][:2], b["box"][2:]) / 2
                size = max(a["box"][2] - a["box"][0], a["box"][3] - a["box"][1])
                gap, ratio = float(np.linalg.norm(ca - cb)), b["area"] / a["area"]
                if gap > 1.5 * size + 4 or not 0.2 < ratio < 5:
                    continue
                iou = _overlap(a, b)
                if iou >= 0.15:
                    cand.append((1 + iou, i, j))
                elif 0.4 < ratio < 2.5:
                    cand.append((1 - gap / (1.5 * size + 4), i, j))
        used_i, used_j = set(), set()
        for _, i, j in sorted(cand, reverse=True):
            if i not in used_i and j not in used_j:
                live[i]["items"].append(outs[j])
                used_i.add(i)
                used_j.add(j)
        done += [tr for i, tr in enumerate(live) if i not in used_i]
        live = [tr for i, tr in enumerate(live) if i in used_i]
        live += [{"hole": o["hole"], "first": t, "items": [o]} for j, o in enumerate(outs) if j not in used_j]
    return done + live


# ----------------------------------------------------------------------------- the same samples through the shot
def length(p: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1).sum())


def resample(p: np.ndarray, n: int) -> np.ndarray:
    q = np.vstack([p, p[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    at = np.linspace(0, s[-1], n, endpoint=False)
    return np.stack([np.interp(at, s, q[:, k]) for k in (0, 1)], 1)


def normals(p: np.ndarray, k: int = 3) -> np.ndarray:
    t = np.roll(p, -k, 0) - np.roll(p, k, 0)
    return np.stack([t[:, 1], -t[:, 0]], 1) / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)


def shift(prev: np.ndarray, cur: np.ndarray) -> np.ndarray:
    """(2,) how far the shape as a whole moved from the samples `prev` to the outline `cur`: the outlines laid on each other
    line to line, a part that appeared or changed counts little. The move of the centre is no substitute: an arm that comes out
    pulls it, and every point creeps along the outline a little in each frame (sh060, 60 frames: the top of the head by up to
    48 samples of 720 instead of 17)."""
    from scipy.spatial import cKDTree
    c = resample(cur, len(prev))
    nc, np_, tree = normals(c), normals(prev), cKDTree(c)
    best = None
    for s in (np.zeros(2), c.mean(0) - prev.mean(0), np.median(c, 0) - np.median(prev, 0)):
        for _ in range(20):
            d, i = tree.query(prev + s)
            ok = (np_ * nc[i]).sum(1) > 0.5
            r = ((c[i] - prev - s) * nc[i]).sum(1)
            w = ok / (1 + (d / (1.5 * max(1.0, float(np.median(d[ok])) if ok.any() else 1.0))) ** 2) ** 2
            step = np.linalg.solve((nc[i] * w[:, None]).T @ nc[i] + 1e-3 * np.eye(2), (nc[i] * (w * r)[:, None]).sum(0))
            s = s + step
            if np.hypot(*step) < 0.05:
                break
        q = float(np.minimum(tree.query(prev + s)[0], 20).mean())
        if best is None or q < best[0]:
            best = (q, s)
    return best[1]


def match(prev: np.ndarray, cur: np.ndarray, size: float, m: int = 4, jump: int = 16, starts: int = 24, wn: float = 0.6,
          wj: float = 0.004, cap: float = 0.05, near: Any = None, where: bool = False, move: Any = None) -> Any:
    """prev (N samples) -> N positions on the closed polyline `cur`, in order (cyclic dynamic programming). The loop's opening
    is found on every 4th sample, then refined. Frame after frame, never pairs joined later: samples that fall together where
    a limb is hidden must be able to spread again (`cap` = the most one uneven step costs)."""
    if move is None:
        move = shift(prev, cur)
    if near is None and len(prev) >= 400:
        near = match(prev[::4], cur, size, m, jump, starts, wn, wj, cap, near=(None, None), where=True, move=move)
        near = (near[0] * 4, near[1])
    n = len(prev)
    M = m * n
    c = resample(cur, M).astype(np.float32)
    nc, np_ = normals(c, 3 * m), normals(prev).astype(np.float32)
    sh = (prev + move).astype(np.float32)
    k = np.float32(1.0 / (0.1 * size))
    D = ((sh[:, None, 0] - c[None, :, 0]) * k) ** 2 + ((sh[:, None, 1] - c[None, :, 1]) * k) ** 2 + np.float32(wn) * (1 - np_ @ nc.T)
    s0 = D.argmin(1)
    i0 = int(D.min(1).argmin())                       # the surest sample opens the loop
    if near is not None and near[0] is not None:
        i0 = near[0]
        s0[i0] = int(np.linalg.norm(c - near[1], axis=1).argmin())
        starts = 2
    D = np.roll(D, -i0, 0)
    cand = (s0[i0] + np.arange(-(starts // 2), starts // 2 + 1) * m) % M
    even = min(length(prev) / length(cur) * m, jump)  # a step in px, not in parts of the outline: it grows with an arm that comes out
    pen = np.minimum(wj * (np.arange(jump + 1) - even) ** 2, cap).astype(np.float32)
    best = None
    left = M - np.arange(M + 1)
    close = np.where(left <= jump, np.minimum(wj * (left - even) ** 2, cap), 1e9)
    for st in cand:
        d = np.roll(D, -int(st), 1)
        dd = np.hstack([d, d[:, :1]])
        acc = np.full(M + 1, 1e9, np.float32)
        acc[0] = d[0, 0]
        back = np.zeros((n, M + 1), np.int8)
        pad = np.full(M + 1 + jump, 1e9, np.float32)
        for i in range(1, n):
            pad[jump:] = acc
            low = pad[jump:] + pen[0]
            b = np.zeros(M + 1, np.int8)
            for q in range(1, jump + 1):
                t = pad[jump - q:M + 1 + jump - q] + pen[q]
                less = t < low
                b[less] = q
                np.minimum(low, t, out=low)
            back[i] = b
            acc = low + dd[i]
        fin = acc + close
        e = int(fin.argmin())
        if best is None or fin[e] < best[0]:
            path = np.zeros(n, int)
            j = e
            for i in range(n - 1, -1, -1):
                path[i] = j
                j -= back[i][j]
            best = (fin[e], (path + st) % M)
    out = c[np.roll(best[1], i0)].astype(np.float64)
    return (i0, out[i0]) if where else out


def plan(polys: Sequence[np.ndarray]) -> Tuple[int, float]:
    """(samples, size px) of a shape for `follow_on`."""
    n = int(np.clip(np.median([length(p) for p in polys]) / SAMPLE_PX, 32, SAMPLES)) // 4 * 4
    return n, max(8.0, max(float(np.ptp(p, axis=0).max()) for p in polys))


def follow_on(job: Dict[str, Any]) -> np.ndarray:
    """The samples `prev` (N, 2) carried through the next pictures `polys` of the same shape -> (T, N, 2)."""
    out, prev = [], job["prev"]
    for p in job["polys"]:
        prev = match(prev, p, job["size"])
        out.append(prev)
    return np.array(out)


def follow(polys: Sequence[np.ndarray]) -> np.ndarray:
    """C (T, N, 2): the same N samples of a shape in every picture."""
    n, size = plan(polys)
    first = resample(polys[0], n)
    return np.concatenate([first[None], follow_on({"prev": first, "polys": polys[1:], "size": size})]) if len(polys) > 1 else first[None]


# ----------------------------------------------------------------------------- arcs
def bern(t: np.ndarray) -> np.ndarray:
    return np.stack([(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t ** 3], -1)


def seg_fit(d: np.ndarray, iters: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    """d (T, n, 2) -> control points (T, 4, 2), error (T, n): the ends fixed, free handles."""
    L = np.cumsum(np.concatenate([np.zeros((len(d), 1)), np.linalg.norm(np.diff(d, axis=1), axis=2)], 1), axis=1)
    t = L / np.maximum(L[:, -1:], 1e-6)
    n = d.shape[1]
    P = q = d
    for it in range(iters):
        B = bern(t)
        r = d - B[..., :1] * d[:, :1] - B[..., 3:] * d[:, -1:]
        A = B[..., 1:3]
        G = np.einsum('tni,tnj->tij', A, A) + np.eye(2) * 1e-3 * n
        third = np.stack([d[:, 0] * 2 / 3 + d[:, -1] / 3, d[:, 0] / 3 + d[:, -1] * 2 / 3], 1)
        h = np.linalg.solve(G, np.einsum('tni,tnc->tic', A, r) + 1e-3 * n * third)
        P = np.concatenate([d[:, :1], h, d[:, -1:]], 1)
        q = np.einsum('tni,tic->tnc', B, P)
        if it < iters - 1:                             # Newton step of the parameters
            d1 = 3 * np.einsum('tni,tic->tnc', np.stack([(1 - t) ** 2, 2 * t * (1 - t), t * t], -1), np.diff(P, axis=1))
            num, den = ((q - d) * d1).sum(2), np.maximum((d1 ** 2).sum(2), 1e-6)
            t = np.maximum.accumulate(np.clip(t - num / den, 0, 1), axis=1)
            t[:, 0], t[:, -1] = 0, 1
    return P, np.linalg.norm(q - d, axis=2)


def pick_knots(C: np.ndarray, tol: float, pmax: int = 150, pct: float = 90) -> List[int]:
    """Sample indices of the shape's points, chosen for the WHOLE shot: a point is added where the arcs are furthest from the
    outline, until `pct` % of the frames are within `tol` px. C (T, N, 2)."""
    n = C.shape[1]
    CC = np.concatenate([C, C], 1)
    b = int(np.linalg.norm(C - C[:, :1], axis=2).mean(0).argmax())
    kn = sorted({0, b if b else n // 2})
    cache: Dict[Tuple[int, int], Tuple[float, int]] = {}

    def ev(i: int, j: int) -> Tuple[float, int]:
        if (i, j) not in cache:
            _, e = seg_fit(CC[:, i:j + 1])
            cache[i, j] = (float(np.percentile(e.max(1), pct)), i + int(np.sqrt((e ** 2).mean(0)).argmax()))
        return cache[i, j]
    while True:
        segs = [(kn[k], kn[k + 1] if k + 1 < len(kn) else kn[0] + n) for k in range(len(kn))]
        sc = [ev(*s) if s[1] - s[0] > 3 else (0.0, 0) for s in segs]
        w = max(range(len(segs)), key=lambda k: sc[k][0])
        if len(kn) >= 4 and (sc[w][0] <= tol or len(kn) >= pmax):
            return kn
        if sc[w][0] <= 0:
            return kn
        i, j = segs[w]
        kn = sorted(set(kn + [min(max(sc[w][1], i + 2), j - 2) % n]))


def fit_frames(C: np.ndarray, kn: Sequence[int]) -> np.ndarray:
    """theta (T, P, 3, 2) of the shape with its points at the samples `kn`."""
    n = C.shape[1]
    CC = np.concatenate([C, C], 1)
    P = len(kn)
    th = np.zeros((len(C), P, 3, 2))
    for k in range(P):
        c, _ = seg_fit(CC[:, kn[k]:(kn[k + 1] if k + 1 < P else kn[0] + n) + 1], 6)
        th[:, k, 0], th[:, k, 2], th[:, (k + 1) % P, 1] = c[:, 0], c[:, 1], c[:, 2]
    return th


def draw(th: np.ndarray, step: int = 16) -> np.ndarray:
    """theta (P, 3, 2) -> the closed polyline (P * step, 2)."""
    B = bern(np.linspace(0, 1, step, endpoint=False))
    nx = np.roll(th, -1, 0)
    return np.einsum('ni,pic->pnc', B, np.stack([th[:, 0], th[:, 2], nx[:, 1], nx[:, 0]], 1)).reshape(-1, 2)


def dist(a: np.ndarray, b: np.ndarray, px: float = 1.0) -> np.ndarray:
    """Distances both ways between two closed polylines, a sample every `px`."""
    from scipy.spatial import cKDTree
    a, b = (resample(p, max(16, int(length(p) / px))) for p in (a, b))
    return np.r_[cKDTree(a).query(b)[0], cKDTree(b).query(a)[0]]


def similarity(a: np.ndarray, b: np.ndarray, iters: int = 8) -> complex:
    """Rotation and scale of b against a as one complex number (robust: a moving limb does not turn the whole)."""
    za, zb = a[:, 0] + 1j * a[:, 1], b[:, 0] + 1j * b[:, 1]
    w, m = np.ones(len(a)), 1 + 0j
    for _ in range(iters):
        ma, mb = (w * za).sum() / w.sum(), (w * zb).sum() / w.sum()
        m = (w * (zb - mb) * np.conj(za - ma)).sum() / max((w * abs(za - ma) ** 2).sum(), 1e-9)
        w = 1 / np.maximum(abs(zb - m * za - (mb - m * ma)), 2.0)
    return complex(m) if abs(m) > 0.05 else 1 + 0j


def insert_point(th: np.ndarray, i: int, t: float) -> np.ndarray:
    """(..., P, 3, 2) -> P + 1 points: a new one after point `i`, at the part `t` of its arc; the curve stays the same (de
    Casteljau). Linear, so corrections kept as offsets are cut the same way."""
    j, mix = (i + 1) % th.shape[-3], lambda a, b: a + (b - a) * t
    a, b, c = mix(th[..., i, 0, :], th[..., i, 2, :]), mix(th[..., i, 2, :], th[..., j, 1, :]), mix(th[..., j, 1, :], th[..., j, 0, :])
    d, e = mix(a, b), mix(b, c)
    out = th.astype(np.float64).copy()
    out[..., i, 2, :], out[..., j, 1, :] = a, c
    return np.insert(out, i + 1, np.stack([mix(d, e), d, e], -2), axis=-3)


def drop_part(th: np.ndarray, i: int) -> float:
    """Where on the joined arc point `i` of (T, P, 3, 2) stood: one number for all frames, so the joining is linear."""
    p = th[:, i, 0]
    a, b = np.linalg.norm(th[:, i, 1] - p, axis=-1), np.linalg.norm(th[:, i, 2] - p, axis=-1)
    if np.median(np.minimum(a, b)) < 0.5:                 # a corner without tangents: the distances to the neighbours
        a, b = (np.linalg.norm(th[:, k % th.shape[1], 0] - p, axis=-1) for k in (i - 1, i + 1))
    return float(np.clip(np.median(a / np.maximum(a + b, 1e-6)), 0.2, 0.8))


def drop_point(th: np.ndarray, i: int, t: float) -> np.ndarray:
    """(..., P, 3, 2) without point `i`: the neighbours keep the directions of their tangents, which grow over the joined arc
    (the exact opposite of insert_point)."""
    P = th.shape[-3]
    a, b = (i - 1) % P, (i + 1) % P
    out = th.astype(np.float64).copy()
    out[..., a, 2, :] = out[..., a, 0, :] + (out[..., a, 2, :] - out[..., a, 0, :]) / t
    out[..., b, 1, :] = out[..., b, 0, :] + (out[..., b, 1, :] - out[..., b, 0, :]) / (1 - t)
    return np.delete(out, i, axis=-3)


def turn(d: np.ndarray, m: complex) -> np.ndarray:
    """Offsets (..., 2) turned and scaled by m."""
    z = (d[..., 0] + 1j * d[..., 1]) * m
    return np.stack([z.real, z.imag], -1)


def fit_shape(job: Dict[str, Any]) -> Dict[str, Any]:
    """The arcs of one shape (runs in a pool process): job {C = its samples, polys, softs, tol, pmax} -> {theta (T, P, 3, 2),
    turn (T,), err (T, 2) = mean / 95th percentile distance of the arcs from the outline, px, soft (P,) = width (px) of the
    matte's soft edge at every point, the median of the shot}."""
    from scipy.spatial import cKDTree
    C = job["C"]
    th = fit_frames(C, pick_knots(C, job["tol"], job.get("pmax", 150)))
    ref = C[len(C) // 2]
    err, soft = [], []
    for t, p in enumerate(job["polys"]):
        d = dist(draw(th[t]), p, 2.0)
        err.append((d.mean(), np.percentile(d, 95)))
        if job.get("softs"):
            soft.append(job["softs"][t][cKDTree(p).query(th[t, :, 0])[1]])
    return {"theta": th.astype(np.float32), "turn": np.array([similarity(ref, c) for c in C], np.complex64),
            "err": np.array(err, np.float32), "soft": np.median(soft, 0) * SOFT_K if soft else np.zeros(th.shape[1])}


def halves(th: np.ndarray, a: int, b: int) -> List[Tuple[List[int], np.ndarray]]:
    """A shape (T, P, 3, 2) cut between its points `a` and `b`, in every frame: [(its points, theta)] of the two halves. The new
    edge bends a little into the other half, so the two overlap there (a joint that bends opens no gap)."""
    P = th.shape[1]
    mid = draw(th[len(th) // 2])
    x, y = mid[:, 0], mid[:, 1]
    side = np.sign(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y)) or 1.0
    out = []
    for i, j in ((a, b), (b, a)):
        idx = [(i + k) % P for k in range((j - i) % P + 1)]
        h = th[:, idx].astype(np.float64).copy()
        v = h[:, 0, 0] - h[:, -1, 0]                          # along the cut, from the last point back to the first
        n = np.stack([v[:, 1], -v[:, 0]], 1) * side
        h[:, -1, 2], h[:, 0, 1] = h[:, -1, 0] + 0.15 * v + 0.1 * n, h[:, 0, 0] - 0.15 * v + 0.1 * n
        out.append((idx, h))
    return out


def refit(old: np.ndarray, moved: np.ndarray, new: np.ndarray) -> np.ndarray:
    """A correction made on other points: the old shape `old`, corrected to `moved`; `new` = the shape with its new points in
    the same frame. -> `new` with the same correction (every place of the outline moves as the nearest old place did)."""
    from scipy.spatial import cKDTree
    a, b = draw(old, 24), draw(moved, 24)
    n = 24
    q = draw(new, n)
    d, i = cKDTree(a).query(q)
    q = q + (b - a)[i]
    P = len(new)
    qq = np.concatenate([q, q[:n + 1]])
    out = np.zeros_like(new, dtype=np.float64)
    for k in range(P):
        c, _ = seg_fit(qq[None, k * n:(k + 1) * n + 1], 6)
        out[k, 0], out[k, 2], out[(k + 1) % P, 1] = c[0, 0], c[0, 1], c[0, 2]
    base = np.zeros_like(out)                           # the same fit of the uncorrected curve: only the difference is taken
    qq = np.concatenate([draw(new, n), draw(new, n)[:n + 1]])
    for k in range(P):
        c, _ = seg_fit(qq[None, k * n:(k + 1) * n + 1], 6)
        base[k, 0], base[k, 2], base[(k + 1) % P, 1] = c[0, 0], c[0, 1], c[0, 2]
    return new + (out - base)


# ----------------------------------------------------------------------------- pixels
def _blur(a: np.ndarray, feather: float) -> np.ndarray:
    return cv2.GaussianBlur(a, (0, 0), feather / SOFT_K) if feather > 1.2 else a


def along(v: np.ndarray, step: int = 16) -> np.ndarray:
    """One number per point -> the numbers of `draw`'s samples (straight from point to point)."""
    t = np.linspace(0, 1, step, endpoint=False)
    return (v[:, None] * (1 - t) + np.roll(v, -1)[:, None] * t).reshape(-1)


def _soften(a: np.ndarray, p: np.ndarray, soft: np.ndarray) -> np.ndarray:
    """`a` = a hard shape, `p` = its outline in the same pixels, `soft` = width of the soft edge at every sample of it: every
    pixel gets the blur of the nearest place of the outline (between two of a few blurred pictures)."""
    lo, hi = float(soft.min()), float(soft.max())
    lev = [lo]
    while lev[-1] < hi:                                   # steps of ~1.4 x: the mix of two neighbours is as good as the blur between
        lev.append(min(hi, max(lev[-1] * 1.4, lev[-1] + 2.0)))
    lab = np.full(a.shape, 255, np.uint8)                 # the outline's pixels = 0, each with its own sample
    q = resample_with(p, soft, 0.7)
    xy, val = np.round(q[:, :2]).astype(int), q[:, 2]
    ok = (xy >= 0).all(1) & (xy < [a.shape[1], a.shape[0]]).all(1)
    if not ok.any():
        return _blur(a, float(np.median(soft)))
    xy, val = xy[ok], val[ok]
    lab[xy[:, 1], xy[:, 0]] = 0
    _, near = cv2.distanceTransformWithLabels(lab, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    of = np.zeros(int(near.max()) + 1, np.float32)
    of[near[xy[:, 1], xy[:, 0]]] = val
    w = cv2.blur(of[near], (9, 9))
    out = np.zeros_like(a)
    for i, f in enumerate(lev):
        k = np.ones_like(w)
        if i:
            k = np.minimum(k, np.clip((w - lev[i - 1]) / (f - lev[i - 1]), 0, 1))
        if i + 1 < len(lev):
            k = np.minimum(k, np.clip((lev[i + 1] - w) / (lev[i + 1] - f), 0, 1))
        out += k * _blur(a, f)
    return out


def resample_with(p: np.ndarray, v: np.ndarray, px: float) -> np.ndarray:
    """(n, 3): x, y and the number `v` every `px` along the closed polyline."""
    q, u = np.vstack([p, p[:1]]), np.r_[v, v[:1]]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    at = np.linspace(0, s[-1], max(8, int(s[-1] / px)), endpoint=False)
    return np.stack([np.interp(at, s, q[:, 0]), np.interp(at, s, q[:, 1]), np.interp(at, s, u)], 1)


def raster(th: np.ndarray, w: int, h: int, feather: float = 0.0, soft: Optional[Sequence[float]] = None
           ) -> Tuple[Optional[Tuple[int, int, int, int]], Optional[np.ndarray]]:
    """(box x0 y0 x1 y1, coverage 0..1 of the box): the filled shape, anti-aliased; `feather` = width (px) of the soft edge,
    centred on the curve; `soft` = a width of its own at every point. (None, None) = nothing inside the picture."""
    p = draw(np.asarray(th, np.float64))
    sf = np.asarray(soft, np.float64) if soft is not None else None
    if sf is not None and np.ptp(sf) < 0.05:
        feather, sf = float(sf[0]), None
    m = int(np.ceil((feather if sf is None else sf.max()) * 1.5)) + 3
    x0, y0 = np.maximum(np.floor(p.min(0)).astype(int) - m, 0)
    x1, y1 = np.minimum(np.ceil(p.max(0)).astype(int) + m + 1, [w, h])
    if x1 <= x0 or y1 <= y0:
        return None, None
    s = 4 if (x1 - x0) * (y1 - y0) < 6e6 else 2
    # a margin outside the picture: the blur at the picture's edge sees the shape that goes on beyond it
    k = np.zeros(((y1 - y0 + 2 * m) * s, (x1 - x0 + 2 * m) * s), np.uint8)
    q = ((p - [x0 - m, y0 - m] + 0.5) * s - 0.5) * 16
    cv2.fillPoly(k, [np.round(q).astype(np.int32)], 255, cv2.LINE_8, 4)
    a = cv2.resize(k, (x1 - x0 + 2 * m, y1 - y0 + 2 * m), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    a = _blur(a, feather) if sf is None else _soften(a, p - [x0 - m, y0 - m], along(sf))
    return (int(x0), int(y0), int(x1), int(y1)), a[m:-m, m:-m]


# ----------------------------------------------------------------------------- the program's curve format
def corners(theta: np.ndarray) -> np.ndarray:
    """(P,) bool: the point is a corner in at least half of the frames."""
    i, o = theta[:, :, 0] - theta[:, :, 1], theta[:, :, 2] - theta[:, :, 0]
    li, lo = np.linalg.norm(i, axis=-1), np.linalg.norm(o, axis=-1)
    cos = (i * o).sum(-1) / np.maximum(li * lo, 1e-6)
    return ((cos < np.cos(np.radians(CUSP_DEG))) & (li > 0.5) & (lo > 0.5)).mean(0) >= 0.5


def to_spline(th: np.ndarray, cusp: Optional[Sequence[bool]] = None) -> Dict[str, Any]:
    r = lambda v: [round(float(v[0]), 2), round(float(v[1]), 2)]   # noqa: E731
    return {"type": "bezier", "closed": True,
            "pts": [{"p": r(t[0] + 0.5), "in": r(t[1] - t[0]), "out": r(t[2] - t[0]),
                     "cusp": bool(cusp[i]) if cusp is not None else False} for i, t in enumerate(np.asarray(th, np.float64))]}


def from_spline(sp: Dict[str, Any]) -> np.ndarray:
    th = np.array([[q["p"], np.add(q["p"], q["in"]), np.add(q["p"], q["out"])] for q in sp["pts"]], np.float64)
    if th.ndim != 3 or th.shape[1:] != (3, 2) or not np.isfinite(th).all():
        raise ValueError("krzywa: zły zapis punktów")
    return th - 0.5
