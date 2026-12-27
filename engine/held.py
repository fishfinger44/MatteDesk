# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""engine/held.py - held frames: the WHOLE picture stands for several frames (stop motion on twos, user 2026-12-26).

SAM 3.1 and the edge engines write a slightly different matte for every copy of the same picture, so the edge jitters
where nothing moves (docs/FUTURE_MODULES.md section 7). This module FINDS the groups, keeps them and numbers the different
pictures (`Pictures`): SAM 3.1 and the core stabilisation (engine/pipeline.py) compute each picture once, every frame of
the group gets that result. The later stages do not read the groups yet.

A frame belongs to the group while its LARGEST difference from the group's FIRST frame stays under LIMIT (1/4 size, log2
light): the largest, so a small moving part breaks the group; the first frame, so a slow move cannot add up to one group.
Measured 2026-12-26 on five SH180 shots: repeated frames <= 0.0011, the smallest real move 0.66; the files are not equal
byte for byte. Decoding is what takes the time (120 of 160 ms per 4K frame, the comparison 3 ms), so a GPU would not help;
thin strips of the frame first do: 1.6 s instead of 6-9 s for a shot without repeats. Read from the ORIGINAL beauty (a repair / denoise changes each copy differently).

The mode is the kind of footage the user picks with the plate: auto (look for it), on = stop motion, off = ordinary film (the
frames are never compared).

project.json `held_frames`: {"mode": "auto" | "on" | "off", "scan": {"pattern", "first", "last", "groups", "unread"},
"links": {"<frame>": true | false}} – links = the user's own join / cut of a frame with the one before it, over the scan.
"""
from __future__ import annotations

import json
import threading
import time
from bisect import bisect_right
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import cv2
import numpy as np

KEY = "held_frames"
MODES = ("auto", "on", "off")
LIMIT = 0.02            # largest log2 difference of two copies of one picture (see the measurement above)
SCALE = 4
FLOOR = 0.02            # log2(x + FLOOR): the compression noise of black pixels does not count as a move
STRIPS, STRIP_ROWS = 4, 32
STRIP_LIMIT = 0.05      # mean log2 difference of the strips: above it the pictures differ, below it the whole frame decides
AUTO_MIN_SHARE = 0.10   # auto = on from this share of repeated frames; a single duplicate in live action is a glitch


def small(path: Path) -> Optional[np.ndarray]:
    """1/4-size log picture of a frame; None = missing / unreadable (never part of a group)."""
    from engine.plate_qa import read_frame_linear
    if not Path(path).exists():
        return None
    x = read_frame_linear(Path(path))
    if x is None or not np.isfinite(x).all():
        return None
    h, w = x.shape[:2]
    x = cv2.resize(np.maximum(x, 0.0), (max(1, w // SCALE), max(1, h // SCALE)), interpolation=cv2.INTER_AREA)
    return np.log2(x + FLOOR).astype(np.float32)


def same(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> bool:
    return a is not None and b is not None and a.shape == b.shape and float(np.abs(a - b).max()) < LIMIT


def strips(path: Path) -> Optional[np.ndarray]:
    """STRIPS thin rows of an EXR frame (log light), read without decoding the rest; None = only the whole frame tells."""
    from engine.exr_io import read_half_rgb
    if Path(path).suffix.lower() != ".exr" or not Path(path).exists():
        return None
    import OpenEXR
    f = OpenEXR.InputFile(str(path))
    try:
        dw = f.header()["dataWindow"]
    finally:
        f.close()
    h = dw.max.y - dw.min.y + 1
    if h < 4 * STRIPS * STRIP_ROWS:
        return None
    out = []
    for i in range(STRIPS):
        y = h * (i + 1) // (STRIPS + 1)
        a = read_half_rgb(path, y, y + STRIP_ROWS)
        if a is None:
            return None
        out.append(a[..., :3])
    return np.log2(np.maximum(np.concatenate(out).astype(np.float32), 0.0) + FLOOR)


def _maybe(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> bool:
    """False only when the strips already show another picture."""
    return a is None or b is None or (a.shape == b.shape and not float(np.abs(a - b).mean()) >= STRIP_LIMIT)


def _ahead(pool: ThreadPoolExecutor, fn: Callable, items: Sequence[Any], keep: int):
    """fn over the items in order, only `keep` results waiting at a time; an error = None (one broken file never ends it)."""
    q: deque = deque()
    it = iter(items)
    try:
        for x in it:
            q.append(pool.submit(fn, x))
            if len(q) >= keep:
                break
        while q:
            job = q.popleft()
            for x in it:
                q.append(pool.submit(fn, x))
                break
            try:
                yield job.result()
            except Exception:
                yield None
    finally:
        for job in q:
            job.cancel()


def scan(pattern: str, first: int, last: int, workers: int = 4,
         step: Optional[Callable[[int, int], bool]] = None) -> Optional[Dict[str, Any]]:
    """Groups of the frames first..last. First thin strips of every frame (4K ZIPS EXR: 8 ms instead of 120), then the
    whole picture only where the strips of two neighbours agree. step(done, total) after every frame, False = stop (None)."""
    from engine.depth import frame_path
    frames = list(range(first, last + 1))
    path = {f: frame_path(pattern, f) for f in frames}
    groups: List[List[int]] = []
    unread = [f for f in frames if not path[f].exists()]
    total, done = len(frames), 0
    keep = max(1, workers) * 2

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        look, prev = set(), None                 # frames whose whole picture has to be compared
        for f, s in zip(frames, _ahead(pool, lambda f: strips(path[f]), frames, keep)):
            if f > first and _maybe(prev, s):
                look |= {f - 1, f}
            prev = s
            done += 1
            if step is not None and not step(done, total):
                return None
        todo = sorted(look)
        total += len(todo)
        ref, start, before = None, None, None
        for f, x in zip(todo, _ahead(pool, lambda f: small(path[f]), todo, keep)):
            if x is None and f not in unread:
                unread.append(f)
            if before == f - 1 and same(ref, x):
                if groups and groups[-1][0] == start:
                    groups[-1][1] = f
                else:
                    groups.append([start, f])
            else:
                ref, start = x, f
            before = f
            done += 1
            if step is not None and not step(done, total):
                return None
    return {"pattern": str(pattern).replace("\\", "/"), "first": int(first), "last": int(last), "groups": groups,
            "unread": sorted(unread)}


# ---------------------------------------------------------------------------------------------------- project.json
def source(data: Dict[str, Any], manifest: Dict[str, Any]) -> str:
    """Pattern of the original beauty: the source of MatteDesk's own `_fix` when that one is in use."""
    now = str((manifest.get("plates") or {}).get("beauty") or "")
    fix = (data.get("plate_fix") or {}).get("beauty") or {}
    if fix.get("source") and Path(str(fix.get("pattern") or "")) == Path(now):
        now = str(fix["source"])
    return now.replace("\\", "/")


def valid_scan(data: Dict[str, Any], manifest: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The stored scan while it is of today's beauty and range, else None."""
    s = (data.get(KEY) or {}).get("scan")
    if not isinstance(s, dict) or s.get("pattern") != source(data, manifest):
        return None
    return s if [s.get("first"), s.get("last")] == [int(manifest.get("first", 1)), int(manifest.get("last", 1))] else None


def groups_of(data: Dict[str, Any], manifest: Dict[str, Any]) -> List[List[int]]:
    """Groups [first, last] of the scan with the user's joins / cuts – whatever the switch says."""
    s = valid_scan(data, manifest)
    first, last = int(manifest.get("first", 1)), int(manifest.get("last", 1))
    link = {f for a, b in (s["groups"] if s else []) for f in range(int(a) + 1, int(b) + 1)}
    for k, on in ((data.get(KEY) or {}).get("links") or {}).items():
        (link.add if on else link.discard)(int(k))
    out: List[List[int]] = []
    for f in sorted(x for x in link if first < x <= last):
        if out and out[-1][1] == f - 1:
            out[-1][1] = f
        else:
            out.append([f - 1, f])
    return out


def repeats(groups: Sequence[Sequence[int]]) -> int:
    return sum(int(b) - int(a) for a, b in groups)


def summary(data: Dict[str, Any], manifest: Dict[str, Any]) -> Dict[str, Any]:
    """What the UI shows; `active` = the switch after `auto` is resolved."""
    d = data.get(KEY) or {}
    s = valid_scan(data, manifest)
    g = groups_of(data, manifest)
    n = int(manifest.get("last", 1)) - int(manifest.get("first", 1)) + 1
    found = repeats(s["groups"]) if s else 0
    auto = bool(s) and found >= max(1, AUTO_MIN_SHARE * n)
    mode = d.get("mode") if d.get("mode") in MODES else "auto"
    return {"mode": mode, "active": auto if mode == "auto" else mode == "on", "auto": auto, "scanned": s is not None,
            "frames": n, "groups": g, "repeats": repeats(g), "found": found, "edited": bool(d.get("links")),
            "unread": len(s["unread"]) if s else 0}


def group_at(groups: Sequence[Sequence[int]], f: int) -> Optional[List[int]]:
    return next(([int(a), int(b)] for a, b in groups if a <= f <= b), None)


class Pictures:
    """The shot as a row of DIFFERENT pictures: number of a frame's picture = the frame minus the repeats up to it, so
    neighbouring pictures are neighbouring numbers, gaps stay gaps and without groups number = frame. The picture itself
    is always read from the first frame of the group."""

    def __init__(self, groups: Sequence[Sequence[int]] = ()):
        self.groups = [[int(a), int(b)] for a, b in groups]
        self.repeats = sorted(f for a, b in self.groups for f in range(a + 1, b + 1))
        self._ends = [self.of(b) for _, b in self.groups]

    def __bool__(self) -> bool:
        return bool(self.repeats)

    def of(self, f: int) -> int:
        return int(f) - bisect_right(self.repeats, int(f))

    def frames(self, i: int) -> List[int]:
        """Every frame that shows picture i."""
        k = bisect_right(self._ends, int(i) - 1)              # groups wholly before the picture
        a = int(i) + sum(b - a for a, b in self.groups[:k])
        g = self.groups[k] if k < len(self.groups) and self.groups[k][0] == a else [a, a]
        return list(range(g[0], g[1] + 1))

    def frames_with(self, f: int) -> List[int]:
        """Every frame that shows the picture of frame f."""
        return self.frames(self.of(f))

    def first(self, i: int) -> int:
        return self.frames(i)[0]

    def numbers(self, frames: Sequence[int]) -> List[int]:
        return sorted({self.of(f) for f in frames})

    def keys(self, info: Dict[int, Dict[str, Any]]) -> Dict[int, int]:
        """{picture: its key frame}: a key stands for the whole group; of two keys in one group the newest."""
        out: Dict[int, int] = {}
        for f in sorted(info):
            i = self.of(f)
            if i not in out or str(info[f].get("t") or "") >= str(info[out[i]].get("t") or ""):
                out[i] = int(f)
        return out

    def source(self, f: int, frames: Optional[Sequence[int]] = None, keyed: Any = ()) -> int:
        """The frame whose result every copy of f's picture takes: the last one in the group with a drawing / key of the
        user (`keyed`; {frame: time} = the newest one), else the first of the group. `frames` = only among these (a work
        area may cut a group)."""
        g = self.frames_with(f)
        if frames is not None:
            g = [x for x in g if x in frames]
        if len(g) < 2 or int(f) not in g:
            return int(f)
        k = [x for x in g if x in keyed]
        return max(k, key=lambda x: (str(keyed[x] or "") if isinstance(keyed, dict) else "", x)) if k else g[0]

    def within(self, frames: Sequence[int]) -> List[List[int]]:
        """The groups cut to `frames`; a group with one frame left is none."""
        fs = set(frames)
        cut = [[f for f in range(a, b + 1) if f in fs] for a, b in self.groups]
        return [[g[0], g[-1]] for g in cut if len(g) > 1]

    def reps(self, frames: Sequence[int]) -> List[int]:
        """The first frame of every picture in `frames` – what the edge engines compute."""
        fs = set(frames)
        return [f for f in frames if self.source(f, fs) == f]

    def snap(self, segs: Sequence[Any], frames: Sequence[int]) -> List[Any]:
        """Crop segments (first, last) grown to whole groups: every copy of a picture lies in the same segments."""
        import copy
        gs = self.within(frames)
        out = []
        for s in segs:
            s = copy.copy(s)
            s.first = next((a for a, b in gs if a < s.first <= b), s.first)
            s.last = next((b for a, b in gs if a <= s.last < b), s.last)
            out.append(s)
        return out

    def interval(self, name: str) -> str:
        """Name of a key interval ("start-17", "17-24") in picture numbers."""
        return "-".join(x if x in ("start", "end") else str(self.of(int(x))) for x in name.split("-"))


def pictures(data: Dict[str, Any], manifest: Dict[str, Any]) -> Pictures:
    """Pictures of the shot; without groups in use every frame is its own."""
    s = summary(data, manifest)
    return Pictures(s["groups"] if s["active"] else ())


def pictures_at(work_dir: Any) -> Pictures:
    """The same, read from <work>/matte_desk/project.json (the stage list has no open project at hand)."""
    from engine.project import merged_manifest
    try:
        data = json.loads((Path(work_dir) / "project.json").read_text(encoding="utf-8"))
        if not data.get(KEY):
            return Pictures()
        man = json.loads(Path(data["manifest_path"]).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, KeyError):
        return Pictures()
    return pictures(data, merged_manifest(man, data))


def object_pictures(obj_dir: Any) -> Pictures:
    """The pictures for the finished mattes of one object / group on disk: only when its core (every member's core) was
    computed with today's groups – as pipeline.core_pictures, without an open project."""
    od = Path(obj_dir)
    P = pictures_at(od.parent.parent)
    if not P:
        return P
    from engine.objects import ObjectStore
    from engine.stages import _core_json, group_members
    try:
        names = group_members(ObjectStore(od.parent.parent), od.name) or [od.name]
    except Exception:
        names = [od.name]
    return P if all(_core_json(od.parent / n).get("held") == P.repeats for n in names) else Pictures()


def ensure(proj: Any, workers: int = 4, step: Optional[Callable[[int, int], bool]] = None) -> None:
    """The groups are known before SAM 3.1 starts: a shot not compared yet (auto / stop motion) is compared now."""
    m = proj.effective_manifest()
    if not source(proj.data, m) or summary(proj.data, m)["mode"] == "off" or valid_scan(proj.data, m) is not None:
        return
    res = scan(source(proj.data, m), int(m.get("first", 1)), int(m.get("last", 1)), workers, step=step)
    if res is not None:
        store_scan(proj.data, res)
        proj.save()


def core_changed(work_dir: Any, core_json: Dict[str, Any]) -> bool:
    """The core was computed with other groups than today's in the frames it covers. A core from before the groups were
    used (no `held`) stays as it is until the user recomputes it."""
    if "held" not in core_json:
        return False
    old, new = set(core_json["held"] or []), set(pictures_at(work_dir).repeats)
    cov = core_json.get("coverage") or [core_json.get("frames") or [0, 0]]
    return any(any(int(a) < f <= int(b) for a, b in cov) for f in old ^ new)


def edit(data: Dict[str, Any], manifest: Dict[str, Any], action: str, frame: int = 0) -> None:
    """The user's correction: join / cut (frame with the one before it), split (its whole group), reset (the scan again)."""
    d = data.setdefault(KEY, {})
    links = dict(d.get("links") or {})
    first, last = int(manifest.get("first", 1)), int(manifest.get("last", 1))
    if action == "reset":
        links = {}
    elif action in ("join", "cut"):
        if not first < frame <= last:
            raise ValueError(f"F{frame}: nie ma poprzedniej klatki")
        links[str(frame)] = action == "join"
    elif action == "split":
        g = group_at(groups_of(data, manifest), frame)
        if not g:
            raise ValueError(f"F{frame} nie jest w grupie")
        links.update({str(f): False for f in range(g[0] + 1, g[1] + 1)})
    else:
        raise ValueError("action = join | cut | split | reset")
    s = valid_scan(data, manifest)
    link = {f for a, b in (s["groups"] if s else []) for f in range(int(a) + 1, int(b) + 1)}
    links = {k: v for k, v in links.items() if v != (int(k) in link)}       # only what differs from the scan is stored
    d["links"] = links
    if not links:
        d.pop("links")


def store_scan(data: Dict[str, Any], res: Dict[str, Any]) -> None:
    """A scan of another picture drops the user's joins / cuts: they belonged to the old one."""
    d = data.setdefault(KEY, {})
    old = d.get("scan") or {}
    if old and [old.get(k) for k in ("pattern", "first", "last")] != [res[k] for k in ("pattern", "first", "last")]:
        d.pop("links", None)
    d["scan"] = res


# ---------------------------------------------------------------------------------------------------- background
class HeldScan:
    """One scan at a time in a thread: no job, nothing locked, waits while a job runs (as engine/proxy_background)."""

    def __init__(self, poll_s: float = 0.25):
        self._lock = threading.Lock()
        self._run: Optional[Dict[str, Any]] = None
        self._poll_s = poll_s

    def start(self, tag: Any, pattern: str, first: int, last: int, valid: Callable[[], bool], busy: Callable[[], bool],
              done: Callable[[Dict[str, Any]], None], workers: int = 4) -> None:
        """tag = what is scanned: the same one already running is kept, another replaces it. done(result) only when valid()."""
        with self._lock:
            if self._run and self._run["state"] == "running" and self._run["tag"] == tag:
                return
            if self._run:
                self._run["stop"].set()
            run = {"tag": tag, "state": "running", "done": 0, "total": last - first + 1, "stop": threading.Event(),
                   "error": None}
            self._run = run

        def step(n: int, total: int) -> bool:
            run["done"], run["total"] = n, total
            while busy() and not run["stop"].is_set():
                time.sleep(self._poll_s)
            return not run["stop"].is_set() and valid()

        def work():
            try:
                res = scan(pattern, first, last, workers, step=step)
                if res is not None and valid() and not run["stop"].is_set():
                    done(res)
            except Exception as e:
                run["error"] = str(e)
            run["state"] = "done"
        run["thread"] = threading.Thread(target=work, daemon=True, name="held-scan")
        run["thread"].start()

    def join(self, timeout: Optional[float] = None) -> None:
        if self._run:
            self._run["thread"].join(timeout)

    def snapshot(self, tag: Any) -> Optional[Dict[str, Any]]:
        run = self._run
        if not run or run["tag"] != tag:
            return None
        return {k: run[k] for k in ("state", "done", "total", "error")}


HELD_SCAN = HeldScan()
