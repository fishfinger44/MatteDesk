# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""MiniMax-H3 anchors of step C1 (user design 2026-11-11): a list of anchors on the timeline, each with the history
of its Qwen-Image-2.1 generations.

Kinds:
- main     – ONE: generated from the shared description; also the whole-clip reference <Picture 1> (shared style)
- linked   – follows the main one: Qwen-Image-2.1 gets its frame + the main anchor's chosen generation as Picture 2
- own      – detached: its own description (a morph step); detaching copies the generation it showed
- original – the plate frame itself (a transition from / to the original look)
- projection – the Cleanup 3D render (step C5, card projection) of its frame, copied in as a generation (no Qwen):
  the projection holds the static geometry, MiniMax-H3 adds what it cannot (waves, water). NOT a transition – the
  whole-clip reference and the shared prompt stay (user request 2026-11-12, sh060 test vs VOID)

Shared style (only main + linked) = one prompt for the anchors and MiniMax-H3, the look held as a state. Any own /
original anchor = a TRANSITION: MiniMax-H3 gets its own clip prompt (`h3_prompt`) and neither the "no change over
time" sentence nor the whole-clip reference (they would block the change).

„auto” (user decision 2026-12-26, simple Inpaint): an anchor the program placed and the user has not touched. The run
places them (`defaults`), makes them and makes them again when the description, the mode, the input plate or the mask
changed (`auto_stale`). Anything the user does to an anchor (picks / generates / imports an image, changes its kind)
clears the mark: that one is never replaced on its own. "image" = the picture is the program's, the LIST the user's (one
deleted): made again when out of date, nothing added or moved.

Storage: <inpaint>/anchors/<id>/g_###.png + g_###.json (prompt, seed, ref, frame, time); the anchor's `gen` names the
chosen generation. Deleting a generation / an anchor removes it from disk for good (user decision 2026-11-13)."""
from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

KINDS = ("main", "linked", "own", "original", "projection")
ID_RE = re.compile(r"^a[0-9a-f]{6}$")
GEN_RE = re.compile(r"^g_\d{3}$")


def new_id() -> str:
    return "a" + uuid.uuid4().hex[:6]


def normalize(items: Any) -> List[Dict[str, Any]]:
    """Valid anchors sorted by frame, one per frame, at most one main (the first main; none = the first linked one)."""
    out, seen = [], set()
    for a in items or []:
        if not isinstance(a, dict):
            continue
        try:
            f = int(a.get("frame"))
        except (TypeError, ValueError):
            continue
        aid = str(a.get("id") or "")
        if not ID_RE.match(aid) or f in seen:
            continue
        seen.add(f)
        kind = a.get("kind") if a.get("kind") in KINDS else "linked"
        gen = a.get("gen") if isinstance(a.get("gen"), str) and GEN_RE.match(a.get("gen")) else None
        out.append({"id": aid, "frame": f, "kind": kind, "prompt": str(a.get("prompt") or "")[:1000], "gen": gen,
                    **({"auto": a["auto"]} if a.get("auto") in (True, "image") and kind in ("main", "linked") else {})})
    out.sort(key=lambda a: a["frame"])
    mains = [a for a in out if a["kind"] == "main"]
    for a in mains[1:]:
        a["kind"] = "linked"
    if not mains:   # no main: the first linked one becomes main; own / original anchors keep what they are
        first = next((a for a in out if a["kind"] == "linked"), None)
        if first:
            first["kind"] = "main"
    return out


def main_of(anchors: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    return next((a for a in anchors if a["kind"] == "main"), None)


def all_auto(anchors: Optional[List[Dict[str, Any]]]) -> bool:
    """The whole list is the program's (an empty one too: the run places it)."""
    return all(a.get("auto") is True for a in anchors or [])


def keep_list(anchors: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The user shaped the list (deleted an anchor): the run adds nothing to it any more."""
    return [{**a, "auto": "image"} if a.get("auto") else a for a in anchors]


def mask_box(mask: Any) -> Optional[List[float]]:
    """[x0, y0, x1, y1, area] of a mask in shares of the frame, None = empty – what `auto_stale` compares."""
    import numpy as np
    m = np.asarray(mask) > 0.5
    ys, xs = np.flatnonzero(m.any(axis=1)), np.flatnonzero(m.any(axis=0))
    if not len(ys):
        return None
    h, w = m.shape[:2]
    return [round(float(v), 5) for v in (xs[0] / w, ys[0] / h, (xs[-1] + 1) / w, (ys[-1] + 1) / h, m.mean())]


def mask_shape(rmask: Any, f: int) -> Dict[str, Any]:
    """What an auto anchor remembers of the mask at frame `f`: {"shape": box of the removed thing itself, "cover": the
    share of it the model's mask holds} – the patch band is not in it. A mask without its object (the holes a clear plate
    leaves) = the box of the mask. {} = nothing there."""
    import numpy as np
    m = np.asarray(rmask(int(f)))
    of = getattr(rmask, "object_mask", None)
    if of is None:
        b = mask_box(m)
        return {"shape": b} if b else {}
    o = np.asarray(of(int(f))) > 0.5
    b = mask_box(o)
    return {"shape": b, "cover": round(float((m[o] > 0.5).mean()), 4)} if b else {}


COVER_MORE = 0.03          # the mask now holds this much more of the object: its rim is still in the anchor's picture


def _box_moved(a: List[float], b: List[float]) -> bool:
    """Another shape, not a nudge of the band: an edge moved by > 8 % of the box or the area changed by > 25 %."""
    side = max(a[2] - a[0], a[3] - a[1], 1e-6)
    return max(abs(a[i] - b[i]) for i in range(4)) > 0.08 * side or not 0.8 <= b[4] / max(a[4], 1e-9) <= 1.25


def auto_stale(a: Dict[str, Any], meta: Dict[str, Any], want: Dict[str, Any]) -> bool:
    """An AUTO anchor whose image was made for something else than `want` (prompt, mode, input, denoise; `mask` =
    mask_shape now, left out where it is not known). A linked one follows the main one's image, so only its mask counts here."""
    if not a.get("auto"):
        return False
    if a["kind"] == "main":
        if (meta.get("prompt") or "").strip() != (want.get("prompt") or "").strip() or (meta.get("mode") or "remove") != want.get("mode"):
            return True
        if (meta.get("input") or "") != (want.get("input") or ""):
            return True
        if abs(float(meta.get("denoise", 1.0)) - float(want.get("denoise", 1.0))) > 1e-6:
            return True
    now = want.get("mask") or {}
    if now.get("shape") and meta.get("shape") and _box_moved(meta["shape"], now["shape"]):
        return True
    return now.get("cover") is not None and meta.get("cover") is not None and now["cover"] - meta["cover"] > COVER_MORE


def usable_gen(root: Path, a: Dict[str, Any], main: Optional[Dict[str, Any]], want: Dict[str, Any]) -> Optional[str]:
    """`valid_gen`, and for an auto anchor also an EARLIER generation made for exactly this (the description put back):
    the newest of them. None = generate."""
    got = valid_gen(root, a, main, want)
    if got is not None or not a.get("auto"):
        return got
    for g in reversed(gens(root, a["id"])):
        if g["name"] != a.get("gen") and not g.get("imported") and valid_gen(root, {**a, "gen": g["name"]}, main, want):
            return g["name"]
    return None


def is_transition(anchors: List[Dict[str, Any]]) -> bool:
    return any(a["kind"] in ("own", "original") for a in anchors)


# MiniMax-H3 packs the clip's frames into latent tokens of 1, 4, 4, 4, 4 frames, repeated every 17 frames
# (FRAME_PER_TOKEN[k % 5] of comfy/ldm/minimax/model.py): frames 0 | 1-4 | 5-8 | 9-12 | 13-16 | 17 | 18-21 … of the
# range. An anchor is a conditioning image the
# model attends to (MiniMaxH3AddGuide), not pasted pixels – the 4 frames of a token come out of ONE latent, so two
# anchors in the same token cannot both hold: the model follows one, the other's frame is an in-between (user test
# 2026-11-16, a test shot, v004: F2 + F5 linked, the earring came back in F2 – |model − anchor| 18.3 vs 4.9 at F5).
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)   # comfy/ldm/minimax/model.py
CYCLE_FRAMES = sum(FRAME_PER_TOKEN)  # 17


def token_spans(length: int) -> List[Tuple[int, int]]:
    """[(first, last) clip frame index] of every latent token of a clip of `length` frames (17k + 5)."""
    out, i, k = [], 0, 0
    while i < int(length):
        n = FRAME_PER_TOKEN[k % 5]
        out.append((i, min(i + n, int(length)) - 1))
        i, k = i + n, k + 1
    return out


def h3_token(idx: int) -> int:
    """The latent token of the clip frame index `idx` (0 = the range's first frame, a token of its own)."""
    c, r = divmod(max(0, int(idx)), CYCLE_FRAMES)
    return 5 * c + (0 if r == 0 else (r - 1) // 4 + 1)


def h3_token_span(token: int, frames: List[int]) -> List[int]:
    """[first, last] plate frame of a token within the work range."""
    c, r = divmod(int(token), 5)
    lo = c * CYCLE_FRAMES + (0 if r == 0 else (r - 1) * 4 + 1)
    hi = lo if r == 0 else lo + 3
    return [frames[min(lo, len(frames) - 1)], frames[min(hi, len(frames) - 1)]]


def token_clashes(anchors: List[Dict[str, Any]], frames) -> List[Dict[str, Any]]:
    """Groups of 2+ anchors that fall into the same MiniMax-H3 token of the work range `frames` (sorted plate frames):
    [{token, frames: [F…], ids: [...], span: [Fa, Fb]}]. Anchors outside the range are ignored."""
    frames = [int(f) for f in frames]
    pos = {f: i for i, f in enumerate(frames)}
    by: Dict[int, List[Dict[str, Any]]] = {}
    for a in anchors or []:
        f = int(a.get("frame", -1))
        if f in pos:
            by.setdefault(h3_token(pos[f]), []).append(a)
    out = []
    for t in sorted(by):
        grp = sorted(by[t], key=lambda a: int(a["frame"]))
        if len(grp) > 1:
            out.append({"token": t, "frames": [int(a["frame"]) for a in grp], "ids": [a["id"] for a in grp],
                        "span": h3_token_span(t, frames)})
    return out


def clash_note(c: Dict[str, Any]) -> str:
    """The warning of one clash (run notes, palette)."""
    fs = ", ".join(f"F{f}" for f in c["frames"])
    return (f"Kotwice {fs} w jednym tokenie MiniMax-H3 (F{c['span'][0]}–F{c['span'][1]}): model utrzyma tylko jedną, "
            f"pozostałe klatki tego tokenu wyjdą pośrednie – zostaw jedną albo przesuń do innej czwórki klatek")


def morphs(s: Dict[str, Any], anchors: List[Dict[str, Any]]) -> bool:
    """„Przejście między kotwicami” (user 2026-11-15): linked anchors with different designs (Qwen draws each anew) –
    the video model morphs from one pinned keyframe to the next instead of holding the main one's design and jumping
    at every pinned frame. Needs the setting and at least two anchors with a linked one."""
    return bool(s.get("anchor_morph")) and len(anchors) > 1 and any(a.get("kind") == "linked" for a in anchors)


def transition_of(s: Dict[str, Any], anchors: List[Dict[str, Any]]) -> bool:
    """The clip is a transition (no single <Picture 1> look for the whole clip): own / original anchors or a morph."""
    return is_transition(anchors) or morphs(s, anchors)


def defaults(main_frame: Optional[int], derived: List[int]) -> List[Dict[str, Any]]:
    if main_frame is None:
        return []
    return normalize([{"id": new_id(), "frame": int(main_frame), "kind": "main", "auto": True}] +
                     [{"id": new_id(), "frame": int(f), "kind": "linked", "auto": True} for f in derived if int(f) != int(main_frame)])


# ----------------------------------------------------------------------------- generations
def anchor_dir(root: Path, aid: str) -> Path:
    if not ID_RE.match(aid or ""):
        raise ValueError("zły identyfikator kotwicy")
    return Path(root) / aid


def gens(root: Path, aid: str) -> List[Dict[str, Any]]:
    d = anchor_dir(root, aid)
    out = []
    for png in sorted(d.glob("g_*.png")) if d.exists() else []:
        if not GEN_RE.match(png.stem):
            continue
        try:
            meta = json.loads(png.with_suffix(".json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
        out.append({"name": png.stem, **meta})
    return out


def gen_file(root: Path, aid: str, name: str) -> Path:
    if not GEN_RE.match(name or ""):
        raise ValueError("zła nazwa generacji")
    return anchor_dir(root, aid) / f"{name}.png"


def add_gen(root: Path, aid: str, png_bytes: bytes, meta: Dict[str, Any]) -> str:
    d = anchor_dir(root, aid)
    d.mkdir(parents=True, exist_ok=True)
    nums = [int(p.stem[2:]) for p in d.glob("g_*.png") if GEN_RE.match(p.stem)]
    name = f"g_{(max(nums) + 1) if nums else 1:03d}"
    (d / f"{name}.png").write_bytes(png_bytes)
    (d / f"{name}.json").write_text(json.dumps({**meta, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False,
                                               indent=1), encoding="utf-8")
    return name


def delete(src: Path) -> int:
    """Delete a generation (its .png and .json) or an anchor folder from disk for good (user decision 2026-11-13).
    Returns the bytes freed (0 = nothing there)."""
    from engine import deletion as DEL
    src = Path(src)
    if src.is_dir():
        return DEL.remove(src)
    return DEL.remove(src, src.with_suffix(".json"))


def valid_gen(root: Path, a: Dict[str, Any], main: Optional[Dict[str, Any]], want: Optional[Dict[str, Any]] = None
              ) -> Optional[str]:
    """The chosen generation the run may use as is: made for this frame; a linked one also from the main anchor's
    CURRENT generation (the main one changed = the linked follow it again); an auto one also for the current
    description / mode / mask (`want`, auto_stale). None = generate."""
    if a["kind"] == "original" or not a.get("gen") or not gen_file(root, a["id"], a["gen"]).exists():
        return None
    meta = next((g for g in gens(root, a["id"]) if g["name"] == a["gen"]), {})
    if int(meta.get("frame", a["frame"])) != a["frame"]:
        return None
    if a["kind"] == "linked" and (not main or meta.get("ref") != f"{main['id']}/{main.get('gen')}"):
        return None
    if want is not None and auto_stale(a, meta, want):
        return None
    return a["gen"]


# ----------------------------------------------------------------------------- projection anchors (C5 render)
def projection_frames(work: Path, frames, step: int = 0) -> List[int]:
    """Frames for projection anchors inside `frames`: every frame where an active card key brings a new image
    (engine/cleanup3d/store.list_keys, all cards) + with `step` > 0 every step-th frame of the range (variant „denser”)."""
    from engine.cleanup3d import store
    fs = [int(f) for f in frames]
    have = set(fs)
    out = {k.frame for k in store.list_keys(work) if k.active and int(k.frame) in have}
    if step and step > 0 and fs:
        out |= set(range(fs[0], fs[-1] + 1, int(step))) & have
    return sorted(out)


def projection_version(work: Path) -> Dict[str, Any]:
    """The last Cleanup 3D render ({version, stale, ...}); ValueError when there is none."""
    from engine.cleanup3d import store
    rs = store.render_state(work)
    if not rs:
        raise ValueError("Brak renderu projekcji kart (Czyszczenie 3D, C5) – najpierw „Renderuj”")
    return rs


def projection_png(work: Path, version: str, frame: int, linear: bool = False) -> bytes:
    """The comp of `version` at `frame` as an 8-bit display PNG (what the video model gets)."""
    import cv2
    import numpy as np
    from engine import cleanup as cu
    from engine.cleanup3d.void_engine import to_display8
    d = cu.cleanup_dir(work) / str(version) / "comp"
    f = next((d / f"c_{int(frame):04d}{e}" for e in (".png", ".exr") if (d / f"c_{int(frame):04d}{e}").exists()), None)
    if f is None:
        raise ValueError(f"Render {version} nie ma klatki F{frame}")
    img = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Nie da się odczytać {f.name}")
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    ok, buf = cv2.imencode(".png", to_display8(img, linear or f.suffix == ".exr"))
    if not ok:
        raise ValueError("Błąd zapisu PNG")
    return np.asarray(buf).tobytes()


def snapshot_projection(work: Path, root: Path, a: Dict[str, Any], linear: bool = False) -> str:
    """A new generation of projection anchor `a` = the last C5 render of its frame; chosen at once. Returns its name."""
    rs = projection_version(work)
    name = add_gen(root, a["id"], projection_png(work, rs["version"], a["frame"], linear),
                   {"prompt": "", "frame": a["frame"], "kind": "projection", "ref": None,
                    "projection": rs["version"], "stale": bool(rs.get("stale"))})
    a["gen"] = name
    return name
