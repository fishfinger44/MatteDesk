# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""engine/invert.py – „Odwróć”: SAM 3.1 selects the background, the object is the rest of the frame (user 2026-12-21).

On a backlit the white wall is one clean shape and the trees in front of it are many: selecting the wall and inverting it
gives the better mask. Object field `core_invert` (missing = off). Two spaces:
  * the SELECTION – what SAM 3.1 sees and tracks: keys/k_*_mask.png, preview/p_*.png, crops.json, the interval cache;
  * the OBJECT – everything after run_core: core/, core_soft/, `pipe.keys()`, so the brush, the edge engines, groups and
    the export read a finished mask and know nothing about the switch.
`to_object` is the only conversion (its own inverse). The switch changes no key: run_core takes the selection from the
interval cache, so inverting an already computed core costs no SAM 3.1 run. Objects in front are not cut out of an
inverted core (the rest of the frame contains all of them by definition – single trees in front would empty it).
An imported core (engine/core_import.py) has no run_core: `flip_imported_core` inverts its files when the switch moves.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Sequence

import cv2
import numpy as np

FLIP = {"add": "remove", "remove": "add"}


def inverted(obj: Dict[str, Any]) -> bool:
    return bool((obj or {}).get("core_invert"))


def to_object(obj: Dict[str, Any], mask: np.ndarray) -> np.ndarray:
    """Selection <-> object: a bool mask, an 8-bit map or a float alpha 0..1; unchanged when the switch is off."""
    if not inverted(obj):
        return mask
    if mask.dtype == bool:
        return ~mask
    return 255 - mask if mask.dtype == np.uint8 else 1.0 - mask


def mode_in_selection(obj: Dict[str, Any], mode: str) -> str:
    """A correction drawn on the shown mask (the object): "add" to the object = "remove" from the selection."""
    return FLIP.get(mode, mode) if inverted(obj) else mode


def drawn_in_selection(obj: Dict[str, Any], shapes: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Brush strokes / polygons of the shown mask, as stored with the key (the selection)."""
    return [{**s, "mode": mode_in_selection(obj, s.get("mode", "add"))} for s in shapes] if inverted(obj) else list(shapes)


def flip_imported_core(od: Path, on: bool) -> None:
    """core/ + core_soft/ of an imported core inverted on disk to match the switch. Only the frames of the object's life
    (= those with a soft map) change, the others stay empty. Everything is written next to the old files first."""
    from engine.jsonio import write_json
    cj = Path(od) / "core" / "core.json"
    info = json.loads(cj.read_text(encoding="utf-8"))
    if bool(info.get("invert")) == on:
        return
    soft = sorted((Path(od) / "core_soft").glob("p_*.png"))
    files = soft + [Path(od) / "core" / f"c_{p.stem[2:]}.png" for p in soft]

    def flip(p: Path) -> Path:
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        new = p.with_name(f"new_{p.name}")
        if m is None or not cv2.imwrite(str(new), 255 - m):
            raise OSError(f"nie da się odwrócić {p.name}")
        return new
    try:
        with ThreadPoolExecutor(max_workers=8) as ex:
            new = list(ex.map(flip, files))
    except OSError:
        for p in files:
            p.with_name(f"new_{p.name}").unlink(missing_ok=True)
        raise
    for n, p in zip(new, files):
        os.replace(n, p)
    info.pop("invert", None)
    write_json(cj, {**info, **({"invert": True} if on else {})}, indent=1)
