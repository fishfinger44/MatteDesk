# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""engine/picture.py - which plate the models of an object look at: the beauty or the backlit (user decision 2026-12-21).

„Rdzeń z:” / „Krawędź z:” next to the object: two choices per object, stored in object.json, both the beauty when absent
    core_from   SAM 3.1 (detect, crops, points on a frame, the core on the shot)
    edge_from   MatAnyone2, VideoMaMa, ViTMatte / BiRefNet zones
Always the beauty: CoTracker3 and the core stabilisation (they track texture, a silhouette has none), LTX-2.5, the clear
plate correction, the edge QA, Final Touch and the export (the alpha is laid on the beauty). The backlit is another
exposure of the same motion control pass, so a mask from it fits the beauty 1:1, without alignment.

Every result carries the tag of its picture in the `exposure` field of core.json / run.json (engine/exposure.py): "" =
the neutral beauty, "ev…" = the beauty with EV / gamma, "backlit" / "backlit_ev…" = the backlit. One comparison of that
tag says whether a result is current; objects that never used the backlit keep their signatures and caches.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

SOURCES = ("beauty", "backlit")
FIELDS = {"core": "core_from", "edge": "edge_from"}
LABEL = {"beauty": "Beauty", "backlit": "Backlit"}
EDGE_STAGES = ("matanyone", "videomama", "vitmatte")   # LTX-2.5 is not here: always the beauty


class BacklitMissing(ValueError):
    """The object is set to the backlit, but the shot has none (or of another resolution)."""


def source_of(obj: Dict[str, Any], phase: str) -> str:
    v = (obj or {}).get(FIELDS[phase])
    return v if v in SOURCES else "beauty"


def tag_of(source: str, exposure_tag: str) -> str:
    return exposure_tag if source != "backlit" else "backlit" + (f"_{exposure_tag}" if exposure_tag else "")


def split_tag(t: Optional[str]) -> str:
    """The plate of a result's tag."""
    return "backlit" if str(t or "").startswith("backlit") else "beauty"


def expected_tag(work_dir: Path, obj: Dict[str, Any], phase: Optional[str]) -> str:
    """The tag a result of this phase has when computed now (phase None = always the beauty)."""
    from engine.exposure import get, tag
    src = source_of(obj, phase) if phase else "beauty"
    try:
        data = json.loads((Path(work_dir) / "project.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    return tag_of(src, tag(get(data, src)))


def why_stale(have: Optional[str], want: str) -> str:
    """"" = the result was computed from the picture set now."""
    have = have or ""
    if have == want:
        return ""
    a, b = split_tag(have), split_tag(want)
    if a != b:
        return f"policzone z plate'u {LABEL[a]}, a ustawiony jest {LABEL[b]}"
    return "ekspozycja dla modeli (EV / gamma) zmieniona po ostatnim liczeniu"


def stale_objects(store: Any) -> List[str]:
    """Objects and groups with a core or a stage result made from another picture than the one set now."""
    from engine.stages import exposure_changed, exposure_stale, _run_json
    out = []
    for o in store.list(groups=True):
        name = o["name"]
        bad = o.get("kind") != "group" and exposure_changed(store, name)
        for key, run in ((o.get("tool") or {}).get("stage_runs") or {}).items():
            stage = key.split("@")[0]
            if bad or stage not in EDGE_STAGES + ("ltx",):
                continue
            rj = _run_json(store.dir(name), run)
            bad = rj is not None and bool(exposure_stale(store, rj, name, "edge" if stage in EDGE_STAGES else None))
        if bad:
            out.append(name)
    return out


def outline_visible(mask: Any, backlit: Any) -> float:
    """Share (0..1) of the object's outline where the backlit gets clearly brighter outside it: is this object a
    silhouette there at all? Measured on SH010 F99: trees 0.30-0.69 (the rest of their outline is ground or another
    tree), Figure and her dress, which are not on the backlit exposure, 0.00. `mask` bool, `backlit` scene-linear RGB of
    the same size. (edge_mode.backlit_cover takes the median at 5 px: 0 for a defocused tree - no use for this.)"""
    import cv2
    import numpy as np
    from engine.edge_mode import _LUM, _edge_samples
    m = np.asarray(mask).astype(np.uint8)
    h, w = m.shape
    lum = np.asarray(backlit, np.float32)[..., :3] @ _LUM
    wall = float(np.percentile(lum, 95))
    pts, nrm = _edge_samples(m, step=3)
    if wall <= 1e-4 or len(pts) < 10:
        return 0.0
    cov = cv2.blur(np.clip(1.0 - lum / wall, 0.0, 1.0).astype(np.float32), (5, 5))
    off = max(3.0, 0.006 * max(h, w))

    def at(q):
        return np.clip(np.round(q[:, 1]).astype(int), 0, h - 1), np.clip(np.round(q[:, 0]).astype(int), 0, w - 1)
    a, b = at(pts + nrm * off), at(pts - nrm * off)
    step = np.where(m[a] > 0, cov[a] - cov[b], cov[b] - cov[a])
    return float((step > 0.15).mean())
