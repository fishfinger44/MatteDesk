# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""engine/roto.py - Stage Roto (docs/PLAN_ROTO_KRZYWE.md, user decisions 2026-12-26 / 27): a finished matte turned into
Bezier shapes the user corrects in a few key frames. Optional, phase „Poprawki”, after Final Touch.

  the motion   every frame has its own arcs, taken from the matte (engine/roto_fit.py): the same few points through the shot.
               The user never sees them as keys.
  the keys     = CORRECTIONS of one shape: how far its points stand from that motion. Between two keys the correction passes
               smoothly from one to the other; beyond the first / last key it fades out over `reach` frames (0 = it stays).
               It is kept in the shape's own turn and scale, so it turns with the object.
  ranges       = more corrections of a shape (`spans`), each the same in every frame of its range (the whole shot, from a frame on,
               between two frames), without keys; outside the range it fades out over `reach` frames, 0 = ends at once. The keys
               stand on top of them.
  the points   can be added and taken out (`edit_points`): in every frame, corrections and softness with them.
  the matte    mode "mask" (default): the source matte itself, replaced by the curves only where a correction changes it - hair
               and soft edges stay; mode "curves": the filled curves alone.

Files: objects/<o>/roto/roto.json (source, settings, shapes, keys) + roto/motion.npz (the arcs); the conversion before the
last one stays in roto/previous/. The result is a version runs/v### (stage "roto", tool.stage_runs.roto), written again after
corrections; only the newest one is kept unless something uses the old one.

Held frames (engine/held.py): the shapes are made once per picture, a key acts on every copy of its picture."""
from __future__ import annotations

import hashlib
import json
import shutil
import threading
import uuid
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from engine import roto_fit as F
from engine.held import Pictures
from engine.jsonio import read_state, write_json
from engine.lru import LockedLRU

SCHEMA = "matte_desk/roto@1.0"
SOURCES = ("final_touch", "ltx", "vitmatte", "videomama", "matanyone", "core", "version")
SOURCE_LABEL = {"final_touch": "Final Touch", "ltx": "LTX-2.5", "vitmatte": "ViTMatte", "videomama": "VideoMaMa",
                "matanyone": "MatAnyone2", "core": "rdzeń + poprawki", "version": "wersja z listy"}
MODES = ("mask", "curves")
TOL_RANGE = (1.0, 30.0)
REACH_DEFAULT, REACH_MAX = 8, 500
FEATHER_MAX = 200.0
POINTS_MAX = 200                 # of one shape, added by hand
MAX_SHAPES = 80                  # the largest ones; a matte full of holes (hair) would give hundreds of specks
MIN_AREA = 2e-5                  # of the picture: smaller outlines are no shapes
COLORS = ("#ffd24a", "#4ac8ff", "#ff7ab8", "#7dff8a", "#ff9a4a", "#b79bff", "#4affd8", "#ff6b6b", "#c8e04a", "#8ab4ff")
CHUNK = 8                        # pictures of a shape followed in one go: how often progress and „Przerwij” come round
_MOTION = LockedLRU(4)
_LOCK = threading.RLock()


# ----------------------------------------------------------------------------- state
def default_tol(w: int, h: int) -> float:
    return round(max(1.0, 5.0 * max(w, h) / 3840) * 2) / 2


def _stamp() -> str:
    """Names one state of the curves (`made`: caches, undo). The clock of Windows gives two quick edits the same time."""
    return f"{datetime.now().isoformat(timespec='milliseconds')}-{uuid.uuid4().hex[:8]}"


def _dir(od: Path) -> Path:
    return Path(od) / "roto"


def load(od: Path) -> Optional[Dict[str, Any]]:
    """roto.json, None = the object was not turned into curves."""
    d = read_state(_dir(od) / "roto.json")
    for s in (d or {}).get("shapes") or []:               # the first version of the ranges knew only the whole shot (2026-12-28)
        if s.get("all"):
            s["spans"] = [{"a": None, "b": None, "off": s["all"]}, *(s.get("spans") or [])]
        s.pop("all", None)
    return d if d and d.get("shapes") is not None else None


def _save(od: Path, d: Dict[str, Any]) -> None:
    write_json(_dir(od) / "roto.json", d, ensure_ascii=False)


def _need(od: Path) -> Dict[str, Any]:
    d = load(od)
    if d is None:
        raise ValueError("obiekt nie ma jeszcze krzywych – „Zamień na krzywe”")
    return d


def _shape(d: Dict[str, Any], sid: str) -> Dict[str, Any]:
    for s in d["shapes"]:
        if s["id"] == sid:
            return s
    raise KeyError(f"brak kształtu {sid}")


def sig(d: Dict[str, Any]) -> str:
    """What the version on disk depends on (names, colours and locks do not count)."""
    x = {"made": d["made"], "mode": d["mode"], "reach": d["reach"],
         "shapes": [[s["id"], s["on"], s["feather"], {f: k["off"] for f, k in s["keys"].items()}] + ([s["soft"]] if s.get("soft") else [])
                    + ([{"spans": s["spans"]}] if s.get("spans") else [])
                    for s in d["shapes"]]}
    return hashlib.sha1(json.dumps(x, sort_keys=True).encode()).hexdigest()[:12]


# ----------------------------------------------------------------------------- the source matte
def resolve(store: Any, name: str, source: Optional[str], run: Optional[str] = None) -> Dict[str, Any]:
    """{source, run = token for engine/export.run_alpha_loader | None, ok, why}. source None = the last thing done: Final
    Touch when it has corrections, else the newest edge result, else the mask 1+2. A stale result stays usable."""
    from engine.final_touch import corrections_sig, load as ft_load
    from engine.groups import _source_run, ft_run
    if source is not None and source not in SOURCES:
        raise ValueError(f"source: {' | '.join(SOURCES)}")
    for src in ([source] if source else [s for s in SOURCES if s != "version"]):
        if src == "final_touch":
            if not source and not corrections_sig(ft_load(store.dir(name))):
                continue
            r, ok, why = ft_run(store, name)
        elif src == "core" and store.get(name).get("kind") == "group":
            r, ok, why = "core", True, ""
        else:
            r, ok, why = _source_run(store, name, src, run)
        if r or source:
            return {"source": src, "run": r, "ok": bool(r and ok), "why": why}
    return {"source": None, "run": None, "ok": False, "why": "brak maski – najpierw rdzeń SAM 3.1"}


def _run_json(od: Path, run: Optional[str]) -> Dict[str, Any]:
    try:
        return json.loads((Path(od) / "runs" / str(run) / "run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def token_sig(store: Any, name: str, token: str) -> str:
    """Changes when the matte behind the token was computed again."""
    from engine.final_touch import base_run, corrections_sig, is_ft, load as ft_load
    from engine.stages import mask_sig
    od = store.dir(name)
    b = base_run(token)
    rj = _run_json(od, b)
    x = [b, mask_sig(store, name) if b == "core" else [rj.get("created_at"), rj.get("clearfix")],
         corrections_sig(ft_load(od)) if is_ft(token) else ""]
    return hashlib.sha1(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()[:12]


def token_frames(store: Any, name: str, token: str, shot: Sequence[int]) -> List[int]:
    """Frames of the shot the source matte covers."""
    from engine.final_touch import base_run
    from engine.workarea import core_coverage, run_frames, thing_life, visible_frames
    b, obj = base_run(token), store.get(name)
    fr = visible_frames(shot, thing_life(store, obj))
    if b != "core":
        ok = run_frames(store.dir(name), b)
    elif obj.get("kind") == "group":
        ok = None
    else:
        ok = [f for a, z in core_coverage(store.dir(name)) or [] for f in range(a, z + 1)]
    return fr if ok is None else [f for f in fr if f in set(ok)]


def source_state(store: Any, name: str, d: Dict[str, Any]) -> Tuple[bool, str]:
    """(the curves still belong to today's source matte, why not)."""
    s = d["source"]
    now = resolve(store, name, s["source"], s["run"] if s["source"] == "version" else None)
    lbl = SOURCE_LABEL[s["source"]]
    if not now["run"]:
        return False, f"maska źródłowa ({lbl}): {now['why']}"
    if now["run"] != s["run"] or token_sig(store, name, now["run"]) != s["sig"]:
        return False, f"maska źródłowa ({lbl}) zmieniona po zamianie na krzywe"
    if not now["ok"]:
        return False, f"maska źródłowa ({lbl}) nieaktualna: {now['why']}"
    return True, ""


def run_state(store: Any, name: str) -> Tuple[Optional[str], bool, str]:
    """engine/stages.stage_run of stage Roto: (run, valid, why)."""
    od = store.dir(name)
    run = ((store.get(name).get("tool") or {}).get("stage_runs") or {}).get("roto")
    rj = _run_json(od, run)
    d = load(od)
    if not rj or d is None:
        return None, False, ""
    ok, why = source_state(store, name, d)
    if not ok:
        return run, False, why + " – „Zamień na krzywe” ponownie (poprawki zostaną przeniesione)"
    if (rj.get("roto") or {}).get("sig") != sig(d):
        return run, False, "poprawki krzywych zmienione po ostatnim zapisie – „▶ Zapisz wynik”"
    return run, True, ""


def only_unsaved(store: Any, name: str) -> bool:
    """The stage is stale only because the corrections were not written yet (the export writes them itself)."""
    d = load(store.dir(name))
    return d is not None and source_state(store, name, d)[0] and not run_state(store, name)[1]


# ----------------------------------------------------------------------------- matte -> curves
def _follow_and_fit(tracks: List[Dict[str, Any]], tol: float, workers: Optional[int]) -> List[Dict[str, Any]]:
    """fit_shape of every shape. Following is a chain (frame after frame), so shapes run side by side and a long one goes in
    pieces of CHUNK pictures."""
    from concurrent.futures import FIRST_COMPLETED, wait
    from engine.comfy_io import job_progress
    from engine.procpool import default_workers, open_pool, submit
    polys = [[o["pts"] for o in t["items"]] for t in tracks]
    softs = [[o["soft_at"] for o in t["items"]] for t in tracks]
    plans = [F.plan(p) for p in polys]
    C = [[F.resample(p[0], n)[None]] for p, (n, _) in zip(polys, plans)]
    done = [1] * len(tracks)
    out: List[Any] = [None] * len(tracks)
    total, n_done = sum(len(p) for p in polys) + len(tracks), len(tracks)

    def next_job(i: int):
        if done[i] < len(polys[i]):
            return F.follow_on, {"prev": C[i][-1][-1], "polys": polys[i][done[i]:done[i] + CHUNK], "size": plans[i][1]}
        return F.fit_shape, {"C": np.concatenate(C[i]), "polys": polys[i], "softs": softs[i], "tol": tol}

    def took(i: int, res: Any) -> None:
        nonlocal n_done
        if isinstance(res, dict):
            out[i] = res
            n_done += 1
        else:
            C[i].append(res)
            done[i] += len(res)
            n_done += len(res)
        job_progress("Krzywe", n_done, total)
    w = min(workers or default_workers(400 << 20), max(1, len(tracks)))
    with open_pool(w) as pool:
        if pool is None:
            for i in range(len(tracks)):
                while out[i] is None:
                    fn, job = next_job(i)
                    took(i, fn(job))
            return out
        run = {}
        for i in range(len(tracks)):
            fn, job = next_job(i)
            run[submit(pool, fn, job)] = i
        while run:
            for fu in wait(run, return_when=FIRST_COMPLETED).done:
                i = run.pop(fu)
                took(i, fu.result())
                if out[i] is None:
                    fn, job = next_job(i)
                    run[submit(pool, fn, job)] = i
    return out


def convert(store: Any, name: str, shot: Sequence[int], w: int, h: int, source: Optional[str] = None, run: Optional[str] = None,
            tol: Optional[float] = None, workers: Optional[int] = None, pose: Optional[Tuple[Callable, Callable]] = None,
            parts: Optional[bool] = None, fingers: bool = False) -> Dict[str, Any]:
    """„Zamień na krzywe”: the source matte -> shapes, the corrections of the previous curves carried over, the version
    written. `parts` = „Podziel na części ciała” (engine/roto_parts.py), `fingers` = „Palce” (engine/roto_fingers.py), both need
    `pose` (frame -> its picture, (picture, matte) -> the joints). -> {run, shapes, kept_keys, lost_keys, skipped, hands}."""
    from engine import deletion as DEL, roto_parts as RP
    from concurrent.futures import ThreadPoolExecutor
    from engine.comfy_io import job_progress
    from engine.export import run_alpha_loader
    from engine.held import object_pictures
    from engine.qa import default_workers
    from engine.workarea import intervals_from_frames
    od = store.dir(name)
    src = resolve(store, name, source, run)
    if not src["run"]:
        raise ValueError(f"{SOURCE_LABEL.get(src['source'], 'Roto')}: {src['why']}")
    frames = token_frames(store, name, src["run"], shot)
    if not frames:
        raise ValueError("maska źródłowa nie obejmuje żadnej klatki ujęcia")
    tol = float(np.clip(tol if tol else default_tol(w, h), *TOL_RANGE))
    token_was = token_sig(store, name, src["run"])
    P = object_pictures(od)
    reps = P.reps(frames)
    load_a = run_alpha_loader(od, src["run"], w, h)
    outs, link, one = [], F.link, lambda i: F.outlines(load_a(reps[i]), MIN_AREA * w * h)
    parts, fingers = bool(pose) and parts is not False, bool(pose) and fingers
    hands: Dict[str, Any] = {}
    if parts or fingers:
        K, hands = _joints(*pose, load_a, reps, parts, tol if fingers else None)
        width = float(np.median(np.linalg.norm(K[:, RP.J["l_sho"]] - K[:, RP.J["r_sho"]], axis=1)))
        link = lambda o: RP.tracks(o, F.link)             # noqa: E731
        one = lambda i: RP.frame_outlines(load_a(reps[i]), K[i], width, MIN_AREA * w * h,       # noqa: E731
                                          {s: (bool(v["on"][i]), v["size"], float(v["under"][i])) for s, v in hands.items()}, parts)
    with ThreadPoolExecutor(max_workers=max(1, min(6, default_workers()))) as ex:
        for i, o in enumerate(ex.map(one, range(len(reps)))):
            outs.append(o)
            job_progress("Obrysy maski", i + 1, len(reps))
    tracks = []
    a = 0
    while a < len(reps):                                  # a gap in the frames ends every shape
        b = a + 1
        while b < len(reps) and P.of(reps[b]) == P.of(reps[b - 1]) + 1:
            b += 1
        tracks += [{**t, "first": t["first"] + a} for t in link(outs[a:b])]
        a = b
    if not tracks:
        raise ValueError("maska źródłowa jest pusta")
    area = lambda t: float(np.median([o["area"] for o in t["items"]]))   # noqa: E731
    # largest first: a hole after its shape, an island after its hole; body parts before everything else, a returning one after its first
    tracks.sort(key=lambda t: (RP.PARTS.index(t["part"]), t["first"]) if "part" in t else (len(RP.PARTS), -max(o["area"] for o in t["items"])))
    skipped = max(0, len(tracks) - MAX_SHAPES)
    tracks = tracks[:MAX_SHAPES]
    fits = _follow_and_fit(tracks, tol, workers)
    shapes, motion = [], {}
    for i, (t, r) in enumerate(zip(tracks, fits)):
        sid = f"s{i + 1:02d}"
        fr = reps[t["first"]:t["first"] + len(t["items"])]
        soft = float(np.median([o["soft"] for o in t["items"]])) * 2.5
        worst = int(r["err"][:, 1].argmax())
        shapes.append({"id": sid, "name": "", "color": COLORS[i % len(COLORS)], "hole": bool(t["hole"]), "on": True, "lock": False,
                       "feather": round(soft, 1) if soft > 1.2 else 0.0, "feather_fit": round(soft, 1) if soft > 1.2 else 0.0, "soft": None, "measured": np.round(r["soft"], 1).tolist(), "area": round(area(t)), "points": int(r["theta"].shape[1]),
                       "first": int(fr[0]), "last": int(P.frames_with(fr[-1])[-1]),
                       "err": [round(float(r["err"][:, 0].mean()), 2), round(float(r["err"][worst, 1]), 1), int(fr[worst])], "keys": {},
                       **({"part": t["part"]} if "part" in t else {})})
        motion[sid] = {"frames": np.array(fr, np.int32), "theta": r["theta"], "turn": r["turn"]}
    d = {"schema": SCHEMA, "made": _stamp(), "size": [int(w), int(h)],
         "source": {**{k: src[k] for k in ("source", "run")}, "sig": token_was}, "tol": tol, "mode": "mask", "reach": REACH_DEFAULT,
         "held": P.within(frames), "coverage": intervals_from_frames(frames), "shapes": shapes, "skipped": skipped,
         "parts": parts, "fingers": fingers}
    with _LOCK:
        old = load(od)
        kept = lost = 0
        if old and _split(old) == _split(d):     # the user's cuts again, between the points nearest to the old ones
            for q in old.get("cuts") or []:
                _cut_again(d, motion, q)
        if old:
            try:
                kept, lost = _carry_over(old, _motion(od, old), d, motion)
            except (OSError, ValueError, KeyError):       # the old motion file is gone: nothing to measure the corrections on
                lost = sum(len(s["keys"]) for s in old["shapes"])
            d.update(mode=old["mode"], reach=old["reach"])
            prev = _dir(od) / "previous"
            prev.mkdir(parents=True, exist_ok=True)
            for n in ("roto.json", "motion.npz"):
                if (_dir(od) / n).exists():
                    shutil.copy2(_dir(od) / n, prev / n)
        _save_motion(od, motion)
        _save(od, d)
        if (_dir(od) / "undo").exists():                  # steps of the curves that are gone
            DEL.remove(_dir(od) / "undo", inside=_dir(od))
    rn = write_run(store, name)
    return {"run": rn, "shapes": len(shapes), "kept_keys": kept, "lost_keys": lost, "skipped": skipped, "hands": len(hands)}


def _split(d: Dict[str, Any]) -> Tuple[bool, bool]:
    return bool(d.get("parts")), bool(d.get("fingers"))


def _joints(picture: Callable, joints: Callable, load_a: Callable[[int], np.ndarray], reps: Sequence[int], body: bool = True,
            tol: Optional[float] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    """((T, 308, 2) the joints in every picture, the hands to split: roto_fingers.hands when `tol`); an empty matte takes the
    joints of the picture next to it."""
    from engine.comfy_io import job_progress
    from engine import roto_fingers as FI
    from engine.roto_parts import SURE, seen, steady
    from concurrent.futures import ThreadPoolExecutor
    got = []
    job_progress("Części ciała (Sapiens2-pose-0.4B)", 0, len(reps))        # the first picture waits for the model
    with ThreadPoolExecutor(max_workers=3) as ex:         # files read ahead, a few at a time (4K pictures); the model in this thread
        for a in range(0, len(reps), 6):
            for pic, m in [(ex.submit(picture, f), ex.submit(load_a, f)) for f in reps[a:a + 6]]:
                got.append(joints(pic.result(), m.result() if body else FI.around(m.result())))
                job_progress("Części ciała (Sapiens2-pose-0.4B)", len(got), len(reps))
    ok = [i for i, g in enumerate(got) if g is not None]
    if not ok or (body and seen(np.array([got[i][1] for i in ok])) < SURE):
        raise ValueError("nie widzę tu postaci – podział na części ciała działa tylko dla ludzi (wyłącz go i zamień na krzywe)")
    near = [got[min(ok, key=lambda j: abs(i - j))] for i in range(len(got))]
    K, S = np.array([g[0] for g in near], np.float64), np.array([g[1] for g in near], np.float64)
    hands = FI.hands(K, S, tol) if tol else {}
    if not body and not hands:
        raise ValueError("nie widzę tu dłoni dość dużej i wyraźnej – podział na palce działa tylko dla ludzi (wyłącz „Palce” i zamień na krzywe)")
    for s, v in hands.items():                            # a hidden hand's joints lie on the other one: from the pictures around
        S[~v["on"], FI.FIRST[s]:FI.FIRST[s] + 21] = 0
    return steady(K, S), hands


def _save_motion(od: Path, motion: Dict[str, Dict[str, np.ndarray]]) -> None:
    _dir(od).mkdir(parents=True, exist_ok=True)
    tmp = _dir(od) / "motion.tmp.npz"
    np.savez_compressed(tmp, **{f"{s}_{k}": v for s, m in motion.items() for k, v in m.items()})
    tmp.replace(_dir(od) / "motion.npz")


def _motion(od: Path, d: Dict[str, Any]) -> Dict[str, Dict[str, np.ndarray]]:
    p = _dir(od) / "motion.npz"
    key = (str(p), d["made"], p.stat().st_mtime_ns)
    m = _MOTION.get(key)
    if m is None:
        with np.load(p) as z:
            m = {s["id"]: {k: z[f"{s['id']}_{k}"] for k in ("frames", "theta", "turn")} for s in d["shapes"]}
        _MOTION.put(key, m)
    return m


def _carry_over(old: Dict[str, Any], om: Dict[str, Any], new: Dict[str, Any], nm: Dict[str, Any]) -> Tuple[int, int]:
    """Names, switches and corrections of the previous curves on the new ones. A shape is the same when its outline still
    overlaps in the frames of its keys (without keys: its middle frame). -> (keys carried over, keys lost)."""
    A, B = Curves(old, om), Curves(new, nm)

    def moved(off: Any, c: np.ndarray, b: np.ndarray, tc: complex, tb: complex) -> np.ndarray:
        off = np.array(off, np.float64)
        if not np.any(off) or (b.shape == c.shape and np.abs(b - c).max() < 0.5):       # the same points again: the correction as it is
            return off if b.shape == c.shape else np.zeros_like(b)
        return F.turn(F.refit(c, c + F.turn(off, tc), b) - b, 1 / tb)
    if _split(old) != _split(new):
        return _carry_by_place(A, B)
    pairs = []
    for s in old["shapes"]:
        own = [int(f) for f in om[s["id"]]["frames"]]
        at = [int(f) for f in s["keys"]] or [own[len(own) // 2]]
        for t in new["shapes"]:
            if t["hole"] != s["hole"] or t.get("part") != s.get("part"):
                continue
            v = []
            for f in at:
                a, b = A.base(s["id"], f), B.base(t["id"], f)
                if a is not None and b is not None:
                    pa, pb = F.draw(a, 6), F.draw(b, 6)
                    v.append(F._overlap({"pts": pa, "box": [*pa.min(0), *pa.max(0)]}, {"pts": pb, "box": [*pb.min(0), *pb.max(0)]}))
            if v and np.mean(v) > 0.3:
                pairs.append((float(np.mean(v)), s["id"], t["id"]))
    to: Dict[str, str] = {}
    for _, a, b in sorted(pairs, reverse=True):
        if a not in to and b not in to.values():
            to[a] = b
    kept = lost = 0
    for s in old["shapes"]:
        t = _shape(new, to[s["id"]]) if s["id"] in to else None
        if t is not None:
            t.update({k: s[k] for k in ("name", "color", "on", "lock")})
            if s.get("feather_set"):
                t.update(feather=s["feather"], feather_set=True)
            if s.get("soft"):                             # the softness of a point goes to the points near its place
                f = next((f for f in B.m[t["id"]]["frames"][len(B.m[t["id"]]["frames"]) // 2:] if A.base(s["id"], int(f)) is not None), None)
                if f is not None:
                    q, i = F.draw(A.base(s["id"], int(f))), B.base(t["id"], int(f))[:, 0]
                    near = np.linalg.norm(q[None] - i[:, None], axis=2).argmin(1)
                    t["soft"] = [round(float(v), 1) for v in F.along(widths(s))[near]]
        for f, k in s["keys"].items():
            b = B.base(t["id"], int(f)) if t is not None else None
            if b is None:
                lost += 1
                continue
            c = A.base(s["id"], int(f))
            t["keys"][f] = {"t": k.get("t"), "off": _round(moved(k["off"], c, b, A.turn(s["id"], int(f)), B.turn(t["id"], int(f))))}
            kept += 1
        for x in (s.get("spans") or []) if t is not None else []:
            f = _common_frame(A, s["id"], B, t["id"], x)
            if f is not None:
                off = moved(x["off"], A.base(s["id"], f), B.base(t["id"], f), A.turn(s["id"], f), B.turn(t["id"], f))
                t.setdefault("spans", []).append({**x, "off": _round(off)})
    return kept, lost


def _common_frame(A: "Curves", a: str, B: "Curves", b: str, span: Dict[str, Any]) -> Optional[int]:
    """The middle one of the frames of the range where both shapes live."""
    fr = [int(f) for f in B.m[b]["frames"] if A.base(a, int(f)) is not None and A.weight(span["a"], span["b"], int(f)) == 1]
    return fr[len(fr) // 2] if fr else None


def _carry_by_place(A: "Curves", B: "Curves") -> Tuple[int, int]:
    """Corrections of a whole matte on its body parts and back: the shapes are others now, so every place of the outline keeps
    its correction, and the points that do not lie on the old outline (the cuts inside the figure) get none."""
    near = 2.0 * float(B.d["tol"]) + 4.0
    kept = lost = 0

    def placed(sid: str, off: Any, tid: str, f: int) -> Optional[np.ndarray]:
        c, b = A.base(sid, f), B.base(tid, f)
        far = np.linalg.norm(F.draw(c)[None] - b[:, 0][:, None], axis=2).min(1)
        k = np.clip(2 - far / near, 0, 1)[:, None, None]
        got = F.turn((F.refit(c, c + F.turn(np.array(off, np.float64), A.turn(sid, f)), b) - b) * k, 1 / B.turn(tid, f))
        return got if np.abs(got).max() > 0.3 else None
    for s in A.d["shapes"]:
        got: Dict[str, Dict[int, np.ndarray]] = {}
        frames = [int(f) for f in s["keys"]]
        for f in frames:
            was, hit = s["keys"][str(f)]["off"], False
            for t in B.d["shapes"]:
                if B.base(t["id"], f) is None or t["hole"] != s["hole"] or not np.any(np.abs(was) > np.float64(0.05)):
                    continue
                off = placed(s["id"], was, t["id"], f)
                if off is not None:
                    got.setdefault(t["id"], {})[f] = off
                    hit = True
            kept, lost = kept + hit, lost + (not hit)
        for x in s.get("spans") or []:
            for t in B.d["shapes"]:
                f = _common_frame(A, s["id"], B, t["id"], x) if t["hole"] == s["hole"] else None
                off = placed(s["id"], x["off"], t["id"], f) if f is not None else None
                if off is not None:
                    t.setdefault("spans", []).append({**x, "off": _round(off)})
        for tid, by in got.items():
            keys = _shape(B.d, tid)["keys"]
            for f in frames:                              # without a correction there: none, so the others end where they did
                if B.base(tid, f) is not None:
                    was = keys.get(str(f), {"off": 0.0})["off"]
                    off = np.array(was, np.float64) + by.get(f, np.zeros_like(B.base(tid, f)))
                    keys[str(f)] = {"t": s["keys"][str(f)].get("t"), "off": _round(off)}
    return kept, lost


# ----------------------------------------------------------------------------- the curves of a frame
def widths(s: Dict[str, Any]) -> np.ndarray:
    """Width (px) of the soft edge at every point of a shape: its own (`soft`) or the shape's one (`feather`)."""
    own = s.get("soft") or [None] * int(s["points"])
    return np.array([s["feather"] if v is None else v for v in own], np.float64)


def matte_widths(s: Dict[str, Any]) -> np.ndarray:
    """The same with the softness nobody touched: what the matte itself has. A point set to something else is a correction."""
    w, fit = widths(s), float(s.get("feather_fit", s["feather"]))
    own = np.isclose(w, np.array(s.get("measured") or [fit] * len(w), np.float64)) if s.get("soft") else np.zeros(len(w), bool)
    return np.where(own, w, fit)


def _round(off: np.ndarray) -> List[Any]:
    return np.round(np.asarray(off, np.float64), 2).tolist()


class Curves:
    """The shapes of one object at any frame: motion + corrections."""

    def __init__(self, d: Dict[str, Any], motion: Dict[str, Dict[str, np.ndarray]]):
        self.d, self.m = d, motion
        self.P = Pictures(d.get("held") or [])
        self._row = {s: {int(f): i for i, f in enumerate(m["frames"])} for s, m in motion.items()}
        self._ip: Dict[str, Any] = {}
        self.memo: Optional[Dict[Any, Any]] = None        # rasters kept while a point is dragged (class Live)

    def row(self, sid: str, f: int) -> Optional[int]:
        return self._row[sid].get(self.P.frames_with(f)[0])

    def base(self, sid: str, f: int) -> Optional[np.ndarray]:
        i = self.row(sid, f)
        return None if i is None else self.m[sid]["theta"][i].astype(np.float64)

    def turn(self, sid: str, f: int) -> complex:
        return complex(self.m[sid]["turn"][self.row(sid, f)])

    def rest(self, sid: str, f: int) -> Optional[np.ndarray]:
        """The shape without its keys: the motion with the corrections of the ranges."""
        b, a = self.base(sid, f), self.spans(sid, f)
        return b if b is None or a is None else b + F.turn(a, self.turn(sid, f))

    def weight(self, a: Optional[int], b: Optional[int], f: int) -> float:
        """How much of a range's correction acts in frame f: 1 inside, passing to 0 over `reach` pictures outside."""
        i, r = self.P.of(f), int(self.d["reach"])
        far = max(self.P.of(a) - i if a is not None else 0, i - self.P.of(b) if b is not None else 0, 0)
        u = 1.0 - far / r if r > 0 else float(far == 0)
        return u * u * (3 - 2 * u) if u > 0 else 0.0

    def spans(self, sid: str, f: int) -> Optional[np.ndarray]:
        """The corrections of the ranges in frame f, in the shape's own turn and scale; None = none."""
        got = [(self.weight(x["a"], x["b"], f), x["off"]) for x in _shape(self.d, sid).get("spans") or []]
        got = [w * np.array(off, np.float64) for w, off in got if w > 0]
        return sum(got[1:], got[0]) if got else None

    def changed(self, sid: str, f: int) -> bool:
        return self.offset(sid, f) is not None or self.spans(sid, f) is not None

    def key_frame(self, sid: str, f: int) -> Optional[int]:
        """The key that holds in frame f: its own or one of another copy of the same picture."""
        ks = {int(k): v.get("t") for k, v in _shape(self.d, sid)["keys"].items()}
        got = [k for k in self.P.frames_with(f) if k in ks]
        return max(got, key=lambda k: (str(ks[k] or ""), k)) if got else None

    def _inter(self, sid: str):
        if sid not in self._ip:
            keys = _shape(self.d, sid)["keys"]
            by = {self.P.of(int(f)): int(f) for f in keys}
            x = sorted(by)
            y = [np.array(keys[str(self.key_frame(sid, by[i]))]["off"], np.float64) for i in x]
            r = int(self.d["reach"])
            if x and r > 0:                               # faded out beyond the outer keys
                x, y = [x[0] - r, *x, x[-1] + r], [np.zeros_like(y[0]), *y, np.zeros_like(y[0])]
            fn = None
            if len(x) > 1:
                from scipy.interpolate import PchipInterpolator      # smooth, never beyond the two keys around
                fn = PchipInterpolator(x, np.array(y), axis=0)
            self._ip[sid] = (x, y, fn)
        return self._ip[sid]

    def offset(self, sid: str, f: int) -> Optional[np.ndarray]:
        """The correction the keys give in frame f, in the shape's own turn and scale; None = none."""
        x, y, fn = self._inter(sid)
        if not x:
            return None
        i = min(max(self.P.of(f), x[0]), x[-1])
        off = y[0] if fn is None else fn(i)
        return off if np.abs(off).max() > 5e-3 else None

    def at(self, sid: str, f: int) -> Optional[np.ndarray]:
        b = self.rest(sid, f)
        if b is None:
            return None
        off = self.offset(sid, f)
        return b if off is None else b + F.turn(off, self.turn(sid, f))

    # -------------------------------------------------------------- pixels
    def _raster(self, sid: str, th: np.ndarray, v: np.ndarray) -> Tuple[Any, Any]:
        w, h = self.d["size"]
        if self.memo is None:
            return F.raster(th, w, h, float(v[0]), v if np.ptp(v) > 0 else None)
        key = (th.tobytes(), v.tobytes())
        got = self.memo.setdefault(sid, {})
        if key not in got:
            while len(got) > 1:                           # the matte's own curve and the last corrected one
                del got[list(got)[-1]]
            got[key] = F.raster(th, w, h, float(v[0]), v if np.ptp(v) > 0 else None)
        return got[key]

    def _fill(self, f: int, get: Callable[[str, int], Optional[np.ndarray]], every: bool,
              soft: Callable[[Dict[str, Any]], np.ndarray] = widths) -> np.ndarray:
        w, h = self.d["size"]
        out = np.zeros((h, w), np.float32)
        for s in self.d["shapes"]:                        # largest first: a hole after its shape, an island after its hole
            th = get(s["id"], f) if every or s["on"] else None
            v = soft(s)
            box, a = self._raster(s["id"], th, v) if th is not None else (None, None)
            if box is None:
                continue
            r = out[box[1]:box[3], box[0]:box[2]]
            r[...] = r * (1 - a) if s["hole"] else r + a * (1 - r)
        return out

    def alpha(self, f: int, source: Optional[Callable[[int], np.ndarray]]) -> np.ndarray:
        """The matte of frame f; `source(f)` = the source matte, read only in mode "mask"."""
        if self.d["mode"] == "curves":
            return self._fill(f, self.at, False)
        src = source(f)
        live = [s for s in self.d["shapes"] if self.row(s["id"], f) is not None]
        if all(s["on"] and not self.changed(s["id"], f) and np.array_equal(widths(s), matte_widths(s)) for s in live):
            return src
        a0 = self.memo.get("matte") if self.memo is not None else None
        if a0 is None:
            a0 = self._fill(f, self.base, True, matte_widths)
            if self.memo is not None:
                self.memo["matte"] = a0
        a1 = self._fill(f, self.at, False)
        ch = (np.abs(a1 - a0) > 0.02).astype(np.uint8)
        if not ch.any():
            return src
        # the curves all round the change, passing into the source matte: the source's outline runs up to `tol` px beside the
        # curve, and a thin rest of it would stay outside a corrected edge
        r = int(np.ceil(self.d["tol"] * 1.5 + max([widths(s).max() for s in live] + [0]) + 2))
        ys, xs = np.flatnonzero(ch.any(axis=1)), np.flatnonzero(ch.any(axis=0))
        box = np.s_[max(0, ys[0] - 4 * r):ys[-1] + 4 * r + 1, max(0, xs[0] - 4 * r):xs[-1] + 4 * r + 1]
        k = cv2.dilate(ch[box], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * r + 1, 4 * r + 1))).astype(np.float32)
        k = cv2.blur(k, (2 * r + 1, 2 * r + 1))
        out = src.astype(np.float32).copy()
        out[box] = out[box] * (1 - k) + a1[box] * k
        return out


def curves(od: Path, d: Optional[Dict[str, Any]] = None) -> Curves:
    d = d or _need(od)
    return Curves(d, _motion(od, d))


class Live:
    """The matte of one frame while a point is dragged: nothing is stored, only the dragged shape is drawn anew, and all of it at
    `k` of the plate's size (what the screen shows)."""

    def __init__(self, od: Path, d: Dict[str, Any], f: int, k: float):
        from engine.export import run_alpha_loader
        self.key, self.f, self.k, self.full = (str(od), sig(d), f, k), f, k, Curves(d, _motion(od, d))
        w, h = d["size"]
        size = [max(1, round(w * k)), max(1, round(h * k))]
        px = lambda v: v if v is None else [x if x is None else x * k for x in v] if isinstance(v, list) else v * k      # noqa: E731
        small = {**d, "size": size, "tol": d["tol"] * k,
                 "shapes": [{**s, **{n: px(s[n]) for n in ("feather", "feather_fit", "soft", "measured") if n in s}} for s in d["shapes"]]}
        self.c = Curves(small, _motion(od, d))
        self.c.memo = {}
        self.th: Dict[str, np.ndarray] = {}
        self.c.base = lambda i, f: self._small(self.full.base(i, f))
        self.c.at = lambda i, f: self._small(self.th[i] if i in self.th else self.full.at(i, f))
        self.c.changed = lambda i, f: i in self.th or self.full.changed(i, f)
        src = None
        if d["mode"] != "curves":
            src = run_alpha_loader(Path(od), d["source"]["run"], w, h)(f)
            src = src if k == 1 else cv2.resize(src, size, interpolation=cv2.INTER_AREA)
        self.src = lambda _f: src

    def _small(self, th: Optional[np.ndarray]) -> Optional[np.ndarray]:
        return th if th is None or self.k == 1 else (th + 0.5) * self.k - 0.5

    def alpha(self, sid: str, spline: Dict[str, Any]) -> np.ndarray:
        s, b = _shape(self.full.d, sid), self.full.rest(sid, self.f)
        if b is None:
            raise ValueError(f"kształtu nie ma w klatce {self.f}")
        if s["lock"]:
            raise ValueError("kształt jest zablokowany")
        th = F.from_spline(spline)
        if th.shape != b.shape:
            raise ValueError(f"kształt ma {len(b)} punktów, nie {len(th)}")
        t = self.full.turn(sid, self.f)
        self.th = {sid: b + F.turn(np.array(_round(F.turn(th - b, 1 / t))), t)}      # rounded as the key will be
        return self.c.alpha(self.f, self.src)


_LIVE: List[Live] = []
_LIVE_LOCK = threading.Lock()


def live_alpha(od: Path, f: int, sid: str, spline: Dict[str, Any], k: float = 1.0) -> np.ndarray:
    """The matte of frame f as it would be with this curve of the shape (the drag before the key is written), at `k` of its size."""
    d = _need(od)
    with _LIVE_LOCK:
        if not _LIVE or _LIVE[0].key != (str(od), sig(d), f, k):
            _LIVE[:] = [Live(od, d, f, k)]
        return _LIVE[0].alpha(sid, spline)


def alpha_loader(od: Path, d: Optional[Dict[str, Any]] = None) -> Callable[[int], np.ndarray]:
    """f -> the matte of stage Roto as it is now (written or not)."""
    from engine.export import run_alpha_loader
    c = curves(od, d)
    return lambda f: c.alpha(f, run_alpha_loader(Path(od), c.d["source"]["run"], *c.d["size"]))


# ----------------------------------------------------------------------------- the version
def write_run(store: Any, name: str) -> str:
    """„▶ Zapisz wynik”: the matte of every frame as a version; the previous Roto version goes when nothing uses it."""
    from concurrent.futures import ThreadPoolExecutor
    from engine import deletion as DEL
    from engine.clearfix import _built_on, _point
    from engine.comfy_io import job_progress, job_thumb
    from engine.crop import CropSegment
    from engine.final_touch import base_run
    from engine.qa import default_workers
    from engine.refine import next_run_dir, write_alpha_exr, write_run_json
    od = store.dir(name)
    d = _need(od)
    w, h = d["size"]
    c = curves(od, d)
    frames = [f for a, b in d["coverage"] for f in range(a, b + 1)]
    reps = c.P.reps(frames)
    load_a = alpha_loader(od, d)
    s = max(w, h)
    seg = CropSegment(seg_id="seg01", first=frames[0], last=frames[-1], overlap_in=0, overlap_out=0, crop=[0, 0, s, s],
                      pad=[0, 0, s - w, s - h], scale_to_1008=1008.0 / s)
    was = ((store.get(name).get("tool") or {}).get("stage_runs") or {}).get("roto")
    rd = next_run_dir(od)
    (rd / "core" / seg.seg_id).mkdir(parents=True)

    def one(f: int) -> None:
        a = np.zeros((s, s), np.float32)
        a[:h, :w] = np.clip(load_a(f), 0, 1)
        write_alpha_exr(rd / "alpha" / seg.seg_id / f"a_{f:04d}.exr", a)
        cv2.imwrite(str(rd / "core" / seg.seg_id / f"c_{f:04d}.png"), (a > 0.5).astype(np.uint8) * 255)
        job_thumb(f, a, seg.crop)
    job_progress("Zapis maski z krzywych", 0, len(reps))
    try:
        with ThreadPoolExecutor(max_workers=max(1, min(6, default_workers()))) as ex:
            for i, _ in enumerate(ex.map(one, reps)):
                job_progress("Zapis maski z krzywych", i + 1, len(reps))
        b = base_run(d["source"]["run"])
        write_run_json(rd, {"schema": "matte_desk/run@1.0", "run": rd.name, "edge_mode": "roto", "stage": "roto",
                            "frames": [frames[0], frames[-1]], "coverage": d["coverage"], "segments_def": [seg.to_dict()],
                            "roto": {"source": d["source"]["source"], "run": d["source"]["run"], "sig": sig(d), "mode": d["mode"]},
                            **({"base_run": b} if b != "core" else {}), **({"held": d["held"]} if d["held"] else {}),
                            "created_at": datetime.now().isoformat(timespec="seconds")})
    except BaseException:                                 # „Przerwij”: no half version, the previous one stays
        DEL.remove(rd, inside=od / "runs")
        raise
    if was:
        _point(SimpleNamespace(store=store), name, was, rd.name)
    store.update(name, tool={"stage_runs": {**(store.get(name)["tool"].get("stage_runs") or {}), "roto": rd.name}})
    if was and (_run_json(od, was).get("stage") == "roto") and not _built_on(SimpleNamespace(store=store, work=Path(store.root).parent), name, was):
        DEL.remove(od / "runs" / was, inside=od / "runs")
    return rd.name


# ----------------------------------------------------------------------------- a shape cut in two
def _cut(d: Dict[str, Any], motion: Dict[str, Any], sid: str, a: int, b: int) -> str:
    """Splits the shape between its points a and b, the corrections and softness with it; the larger half keeps the id. -> the new id."""
    s = _shape(d, sid)
    P = int(s["points"])
    if s["hole"]:
        raise ValueError("otworu nie da się podzielić")
    if not (0 <= a < P and 0 <= b < P) or (a - b) % P < 2 or (b - a) % P < 2:
        raise ValueError("wybierz dwa punkty, które nie są sąsiadami")
    m = motion[sid]
    two = F.halves(m["theta"], a, b)
    size = [float(np.abs(cv2.contourArea(F.draw(h[len(h) // 2]).astype(np.float32)))) for _, h in two]
    if size[1] > size[0]:
        two, size = two[::-1], size[::-1]
    new = f"s{max(int(x['id'][1:]) for x in d['shapes']) + 1:02d}"
    at = d["shapes"].index(s)
    made = []
    for i, (idx, h) in enumerate(two):
        t = {**s, "points": len(idx), "area": round(size[i]), "keys": {}}
        for k in ("soft", "measured"):
            t[k] = [s[k][j] for j in idx] if s.get(k) else s.get(k)
        for f, key in s["keys"].items():
            off = np.array(key["off"], np.float64)[idx]
            off[-1, 2], off[0, 1] = off[-1, 0], off[0, 0]        # the new edge moves with its two points
            t["keys"][f] = {"t": key.get("t"), "off": _round(off)}
        t["spans"] = []
        for x in s.get("spans") or []:
            off = np.array(x["off"], np.float64)[idx]
            off[-1, 2], off[0, 1] = off[-1, 0], off[0, 0]
            t["spans"].append({**x, "off": _round(off)})
        if i:
            t.update(id=new, name="", color=COLORS[(int(new[1:]) - 1) % len(COLORS)])
            t.pop("part", None)
        motion[t["id"]] = {**m, "theta": h.astype(np.float32)}
        made.append(t)
    d["shapes"][at:at + 1] = made
    return new


def _cut_again(d: Dict[str, Any], motion: Dict[str, Any], q: Dict[str, Any]) -> bool:
    c = Curves(d, motion)
    best = None
    for s in d["shapes"]:
        b = c.base(s["id"], q["f"]) if not s["hole"] else None
        if b is not None:
            r = [np.linalg.norm(b[:, 0] - p, axis=1) for p in (q["a"], q["b"])]
            far = max(r[0].min(), r[1].min())
            if best is None or far < best[0]:
                best = (far, s["id"], int(r[0].argmin()), int(r[1].argmin()))
    if best is None or best[0] > 12 * d["tol"] + 10:
        return False
    try:
        _cut(d, motion, *best[1:])
    except ValueError:
        return False
    d.setdefault("cuts", []).append(q)
    return True


def split(od: Path, sid: str, a: int, b: int, f: int) -> str:
    """„✂ Podziel”: the shape becomes two between the points a and b, in every frame. The state before stays in roto/before_cut."""
    with _LOCK:
        d = _need(od)
        if _shape(d, sid)["lock"]:
            raise ValueError("kształt jest zablokowany")
        if len(d["shapes"]) >= MAX_SHAPES + 20:
            raise ValueError("za dużo kształtów")
        motion = dict(_motion(od, d))
        th = Curves(d, motion).base(sid, f)
        if th is None:
            raise ValueError(f"kształtu nie ma w klatce {f}")
        new = _cut(d, motion, sid, a, b)
        d.setdefault("cuts", []).append({"f": int(f), "a": _round(th[a, 0]), "b": _round(th[b, 0])})
        keep = _dir(od) / "before_cut"
        keep.mkdir(exist_ok=True)
        for n in ("roto.json", "motion.npz"):
            shutil.copy2(_dir(od) / n, keep / n)
        d["made"] = _stamp()
        d["cut_from"] = json.loads((keep / "roto.json").read_text(encoding="utf-8"))["made"]
        _save_motion(od, motion)
        _save(od, d)
        return new


def unsplit(od: Path) -> None:
    """Ctrl+Z of the last cut."""
    with _LOCK:
        d = _need(od)
        keep = _dir(od) / "before_cut"
        old = read_state(keep / "roto.json")
        if not old or not d.get("cut_from") or old["made"] != d["cut_from"]:
            raise ValueError("tego podziału nie da się już cofnąć")
        shutil.copy2(keep / "motion.npz", _dir(od) / "motion.npz")
        _save(od, old)


# ----------------------------------------------------------------------------- points added and taken out
UNDO_STEPS = 30


def edit_points(od: Path, sid: str, after: Optional[int] = None, t: float = 0.5, remove: Optional[int] = None) -> Dict[str, Any]:
    """A point added after point `after`, at the part `t` of its arc (the shape does not change), or point `remove` taken out -
    in every frame, with the corrections and the softness. -> {token for undo_points, point = the new one}."""
    with _LOCK:
        d = _need(od)
        s = _shape(d, sid)
        P, m = int(s["points"]), _motion(od, d)
        if s["lock"]:
            raise ValueError("kształt jest zablokowany")
        i = after if remove is None else remove
        if i is None or not 0 <= i < P:
            raise ValueError(f"kształt ma {P} punktów")
        if remove is None:
            t = float(np.clip(t, 0.02, 0.98))
            if P >= POINTS_MAX:
                raise ValueError(f"kształt ma już {P} punktów")
            go = lambda x: F.insert_point(np.asarray(x, np.float64), i, t)       # noqa: E731
            w = widths(s)
            mid = lambda v, own: [*v[:i + 1], own, *v[i + 1:]]       # noqa: E731
            mix = lambda v: round(float(v[i] + (v[(i + 1) % P] - v[i]) * t), 1)       # noqa: E731
            soft = s.get("soft") and mid(s["soft"], None if s["soft"][i] is None and s["soft"][(i + 1) % P] is None else mix(w))
            measured = s.get("measured") and mid(s["measured"], mix(s["measured"]))
        else:
            if P <= 3:
                raise ValueError("kształt musi mieć co najmniej 3 punkty")
            t = F.drop_part(m[sid]["theta"].astype(np.float64), i)
            go = lambda x: F.drop_point(np.asarray(x, np.float64), i, t)       # noqa: E731
            soft, measured = ([v for j, v in enumerate(s[k]) if j != i] if s.get(k) else s.get(k) for k in ("soft", "measured"))
        made = _stamp()
        token = hashlib.sha1(made.encode()).hexdigest()[:12]
        keep = _dir(od) / "undo"
        keep.mkdir(exist_ok=True)
        np.savez_compressed(keep / f"{token}.npz", theta=m[sid]["theta"], state=json.dumps(
            {"sid": sid, "before": d["made"], "after": made, **{k: s.get(k) for k in ("points", "keys", "spans", "soft", "measured")}}))
        for old in sorted(keep.glob("*.npz"), key=lambda p: p.stat().st_mtime_ns)[:-UNDO_STEPS]:
            old.unlink(missing_ok=True)
        s.update(points=P + (1 if remove is None else -1), soft=soft if soft and any(v is not None for v in soft) else None, measured=measured,
                 keys={f: {**k, "off": _round(go(k["off"]))} for f, k in s["keys"].items()}, spans=[{**x, "off": _round(go(x["off"]))} for x in s.get("spans") or []])
        d["made"] = made
        _save_motion(od, {**m, sid: {**m[sid], "theta": go(m[sid]["theta"]).astype(np.float32)}})
        _save(od, d)
        return {"token": token, "point": i + 1 if remove is None else None}


def undo_points(od: Path, token: str) -> None:
    """Ctrl+Z of edit_points: only while nothing after it changed the points again."""
    with _LOCK:
        d = _need(od)
        p = _dir(od) / "undo" / f"{token}.npz"
        if not str(token).isalnum() or not p.exists():
            raise ValueError("tej zmiany punktów nie da się już cofnąć")
        with np.load(p) as z:
            theta, was = z["theta"], json.loads(str(z["state"]))
        if was["after"] != d["made"]:
            raise ValueError("tej zmiany punktów nie da się już cofnąć")
        m, sid = _motion(od, d), was["sid"]
        s = _shape(d, sid)
        s.update({k: was[k] for k in ("points", "keys", "spans", "soft", "measured")})
        d["made"] = was["before"]
        _save_motion(od, {**m, sid: {**m[sid], "theta": theta}})
        _save(od, d)
        p.unlink(missing_ok=True)


# ----------------------------------------------------------------------------- edits
def set_options(od: Path, mode: Optional[str] = None, reach: Optional[int] = None) -> Dict[str, Any]:
    with _LOCK:
        d = _need(od)
        if mode is not None:
            if mode not in MODES:
                raise ValueError(f"mode: {' | '.join(MODES)}")
            d["mode"] = mode
        if reach is not None:
            d["reach"] = int(np.clip(reach, 0, REACH_MAX))
        _save(od, d)
        return d


def set_shape(od: Path, sid: str, name: Optional[str] = None, on: Optional[bool] = None, lock: Optional[bool] = None,
              feather: Optional[float] = None, soft: Optional[str] = None, points: Optional[Sequence[int]] = None,
              widths: Optional[List[Optional[float]]] = None) -> Dict[str, Any]:
    """`feather` with `points` = the softness of these points only; `soft`: "measured" = every point as wide as the matte's edge
    there, "same" = the points (without `points`: all of them) follow the shape's softness again; `widths` = all of them (undo)."""
    with _LOCK:
        d = _need(od)
        s = _shape(d, sid)
        if name is not None:
            s["name"] = " ".join(str(name).split())[:40]
        if on is not None:
            s["on"] = bool(on)
        if lock is not None:
            s["lock"] = bool(lock)
        n = int(s["points"])
        pts = sorted({int(i) for i in points or []})
        if pts and not (0 <= pts[0] and pts[-1] < n):
            raise ValueError(f"kształt ma {n} punktów")
        if widths is not None:
            if len(widths) not in (0, n):
                raise ValueError(f"kształt ma {n} punktów")
            s["soft"] = [None if v is None else round(float(np.clip(v, 0, FEATHER_MAX)), 1) for v in widths] or None
        elif soft == "measured":
            s["soft"] = list(s.get("measured") or [None] * n)
        elif soft == "same" or (feather is not None and pts):
            own = s.get("soft") or [None] * n
            v = None if soft == "same" else round(float(np.clip(feather, 0, FEATHER_MAX)), 1)
            own = [v if (i in pts or not pts) else x for i, x in enumerate(own)]
            s["soft"] = own if any(x is not None for x in own) else None
        elif soft is not None:
            raise ValueError("soft: measured | same")
        elif feather is not None:
            s["feather"] = round(float(np.clip(feather, 0, FEATHER_MAX)), 1)
            s["feather_set"] = True                       # the user's: a new conversion does not measure it again
        _save(od, d)
        return d


def set_span(od: Path, sid: str, f: int, spline: Dict[str, Any], a: Optional[int] = None, b: Optional[int] = None) -> List[Any]:
    """The correction of a range of frames (`a`-`b`, None = from the first / to the last one of the shape): what the drawn curve
    (`spline`, in frame f of the range) changes on the shape is added to all of them, the keys stay on top. The same range again
    adds to its correction. -> the shape's corrections before (undo: put_spans)."""
    with _LOCK:
        d = _need(od)
        s = _shape(d, sid)
        if s["lock"]:
            raise ValueError("kształt jest zablokowany")
        if a is not None and b is not None and a > b:
            a, b = b, a
        a, b = None if a is None or a <= s["first"] else int(a), None if b is None or b >= s["last"] else int(b)
        c = curves(od, d)
        now = c.at(sid, f)
        if now is None:
            raise ValueError(f"kształtu nie ma w klatce {f}")
        if c.weight(a, b, f) < 1:
            raise ValueError(f"klatka {f} jest poza zakresem")
        th = F.from_spline(spline)
        if th.shape != now.shape:
            raise ValueError(f"kształt ma {len(now)} punktów, nie {len(th)}")
        was = F.from_spline(F.to_spline(now))             # as the editor got it: a point nobody touched gets exactly nothing
        off = F.turn(np.where(np.abs(th - was) < 1e-6, 0.0, th - was), 1 / c.turn(sid, f))
        if np.abs(off).max() > 1e5:
            raise ValueError("poprawka zakresu: zły zapis punktów")
        prev = s.get("spans") or []
        same = next((x for x in prev if (x["a"], x["b"]) == (a, b)), None)
        rest = [x for x in prev if x is not same]
        off = off + (np.array(same["off"], np.float64) if same else 0.0)
        s["spans"] = rest + ([{"a": a, "b": b, "off": _round(off)}] if np.abs(off).max() > 5e-3 else [])
        _save(od, d)
        return prev


def put_spans(od: Path, sid: str, spans: Sequence[Dict[str, Any]]) -> List[Any]:
    """All the range corrections of a shape at once (undo, one of them taken away). -> the ones before."""
    with _LOCK:
        d = _need(od)
        s = _shape(d, sid)
        if s["lock"]:
            raise ValueError("kształt jest zablokowany")
        new = []
        for x in spans:
            off = np.array(x.get("off"), np.float64)
            if off.shape != (int(s["points"]), 3, 2) or not np.isfinite(off).all() or np.abs(off).max() > 1e5:
                raise ValueError("poprawka zakresu: zły zapis punktów")
            new.append({**{k: None if x.get(k) is None else int(x[k]) for k in ("a", "b")}, "off": _round(off)})
        prev, s["spans"] = s.get("spans") or [], new
        _save(od, d)
        return prev


def drop_span(od: Path, sid: str, i: int) -> List[Any]:
    spans = _shape(_need(od), sid).get("spans") or []
    if not 0 <= i < len(spans):
        raise ValueError("nie ma takiej poprawki zakresu")
    return put_spans(od, sid, [x for j, x in enumerate(spans) if j != i])


def set_key(od: Path, sid: str, f: int, spline: Optional[Dict[str, Any]] = None, off: Optional[Any] = None,
            copy_from: Optional[int] = None, as_shape: bool = False, zero: bool = False) -> Optional[Dict[str, Any]]:
    """A key of the shape in frame f - from the drawn curve (`spline`), a stored correction (`off`: undo), another key of the
    same shape (`copy_from`; `as_shape` = the curve stands where it stood in that frame, else the correction alone, moving
    with the shape), or no correction at all (`zero`). -> the key that was there ({frame, off}) or None."""
    with _LOCK:
        d = _need(od)
        s = _shape(d, sid)
        c = curves(od, d)
        b = c.rest(sid, f)
        if b is None:
            raise ValueError(f"kształtu nie ma w klatce {f}")
        if s["lock"]:
            raise ValueError("kształt jest zablokowany")
        if spline is not None:
            th = F.from_spline(spline)
            if th.shape != b.shape:
                raise ValueError(f"kształt ma {len(b)} punktów, nie {len(th)}")
            new = F.turn(th - b, 1 / c.turn(sid, f))
        elif copy_from is not None:
            src = c.at(sid, copy_from)
            if src is None:
                raise ValueError(f"kształtu nie ma w klatce {copy_from}")
            if as_shape:
                new = F.turn(src - b, 1 / c.turn(sid, f))
            else:
                o = c.offset(sid, copy_from)
                new = np.zeros_like(b) if o is None else o
        elif zero:
            new = np.zeros_like(b)
        elif off is not None:
            new = np.array(off, np.float64)
        else:
            raise ValueError("klucz: spline | off | copy_from | zero")
        if new.shape != b.shape or not np.isfinite(new).all() or np.abs(new).max() > 1e5:
            raise ValueError("klucz: zły zapis punktów")
        prev = _pop_keys(s, c.P, f)
        s["keys"][str(prev["frame"] if prev else int(f))] = {"t": datetime.now().isoformat(timespec="milliseconds"), "off": _round(new)}
        _save(od, d)
        return prev


def _pop_keys(s: Dict[str, Any], P: Pictures, f: int) -> Optional[Dict[str, Any]]:
    """Takes out the key of f's picture (one key per picture, whatever copy it was set on)."""
    got = [(str(s["keys"][str(k)].get("t") or ""), k) for k in P.frames_with(f) if str(k) in s["keys"]]
    if not got:
        return None
    k = max(got)[1]
    prev = {"frame": k, "off": s["keys"][str(k)]["off"]}
    for _, x in got:
        s["keys"].pop(str(x))
    return prev


def delete_key(od: Path, sid: str, f: int) -> Optional[Dict[str, Any]]:
    with _LOCK:
        d = _need(od)
        s = _shape(d, sid)
        if s["lock"]:
            raise ValueError("kształt jest zablokowany")
        prev = _pop_keys(s, Pictures(d["held"]), f)
        if prev:
            _save(od, d)
        return prev


# ----------------------------------------------------------------------------- for the UI
def info(store: Any, name: str, w: int, h: int) -> Dict[str, Any]:
    """Everything the palette needs, without the curves themselves."""
    from engine.sapiens2 import pose_cached
    od = store.dir(name)
    d = load(od)
    choice = {s: resolve(store, name, s) for s in SOURCES if s != "version"}
    out: Dict[str, Any] = {"sources": {s: {"run": r["run"], "ok": r["ok"]} for s, r in choice.items()},
                           "default": resolve(store, name, None)["source"], "tol_default": default_tol(w, h), "ready": d is not None,
                           "pose": pose_cached()}
    if d is None:
        return out
    run, ok, why = run_state(store, name)
    src_ok, src_why = source_state(store, name, d)
    out.update({k: d[k] for k in ("tol", "mode", "reach", "coverage", "skipped", "source")}, parts=bool(d.get("parts")), fingers=bool(d.get("fingers")), sig=sig(d), run=run, run_ok=ok, why=why,
               source_ok=src_ok, source_why=src_why,
               shapes=[{**{k: s[k] for k in ("id", "name", "color", "hole", "on", "lock", "feather", "area", "points", "first", "last", "err")},
                        "part": s.get("part"), "soft": s.get("soft"), "can_measure": bool(s.get("measured")), "spans": [[x["a"], x["b"]] for x in s.get("spans") or []],
                        "keys": sorted(int(f) for f in s["keys"]),
                        "zero": sorted(int(f) for f, k in s["keys"].items() if not np.any(k["off"]))} for s in d["shapes"]])
    return out


def shapes_at(od: Path, f: int) -> Dict[str, Any]:
    """The curves of frame f as the editor draws them (engine/curves.py format)."""
    c = curves(od)
    out = []
    for s in c.d["shapes"]:
        th = c.at(s["id"], f)
        if th is None:
            continue
        # a corner of the motion, unless its tangents were corrected here; a point without a tangent is one too
        own = np.abs(th - c.base(s["id"], f) - (th - c.base(s["id"], f))[:, :1]).max((1, 2)) > 0.05
        cusp = (F.corners(c.m[s["id"]]["theta"]) & ~own) | F.corners(th[None]) | (np.linalg.norm(th[:, 1:] - th[:, :1], axis=2).min(1) < 0.5)
        out.append({"id": s["id"], "spline": F.to_spline(th, cusp), "moved": c.changed(s["id"], f),
                    "key": c.key_frame(s["id"], f)})
    return {"frame": int(f), "sig": sig(c.d), "shapes": out}
