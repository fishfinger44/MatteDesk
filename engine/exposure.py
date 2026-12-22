# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""engine/exposure.py - EV + gamma of the picture the user AND the models see (user decision 2026-12-21).

The PlateToDisplay curve (engine/ingest.plate_to_display_float) clips everything above linear 1.0 to white. On a bright
scene-linear plate (SH010: 40 % of the beauty above 1.0, values up to 24) a lit edge and the wall behind it became the
same white – for the viewer, SAM 3.1 and every edge engine. Here, as the gain / gamma of the Nuke viewer:

    y = PlateToDisplay(x * 2^EV) ^ (1 / gamma)

One setting for the beauty and the clear plate (they are compared with each other), one for the backlit (the models of
the objects set to it, engine/picture.py; the backlit edge mode reads scene-linear values). Stored in project.json `plate_exposure` {"beauty": {"ev", "gamma"}, "backlit":
…}, never in the shot manifest; carried by ShotProject.effective_manifest(). Neutral (0 EV, gamma 1) = no key, the very
same functions, signatures and caches as before. The export is not touched: alpha only, RGB from the original plate.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

KEY = "plate_exposure"
EV_RANGE = (-8.0, 8.0)
GAMMA_RANGE = (0.2, 4.0)
NEUTRAL = (0.0, 1.0)
_NOT_EXPOSED = ("bg", "depth")       # the target background and the depth map are not pictures of the set


def group_of(plate: str) -> Optional[str]:
    """Which setting a plate uses: "backlit", "beauty" (beauty, clear plate, their repaired / cleaned versions), None."""
    p = str(plate or "beauty")
    if p.startswith(_NOT_EXPOSED):
        return None
    return "backlit" if p.startswith("backlit") else "beauty"


def clean(ev: Any, gamma: Any) -> Tuple[float, float]:
    """Rounded to 0.01 and held in range; ValueError for something that is not a finite number."""
    e, g = float(ev), float(gamma)
    if not (np.isfinite(e) and np.isfinite(g)):
        raise ValueError("EV i gamma muszą być liczbami")
    return (round(min(EV_RANGE[1], max(EV_RANGE[0], e)), 2) + 0.0,      # + 0.0: no "-0.0"
            round(min(GAMMA_RANGE[1], max(GAMMA_RANGE[0], g)), 2))


def get(data: Optional[Dict[str, Any]], plate: str = "beauty") -> Tuple[float, float]:
    """(ev, gamma) of a plate from project.json data or an effective manifest (both carry KEY)."""
    grp = group_of(plate)
    d = ((data or {}).get(KEY) or {}).get(grp) if grp else None
    if not isinstance(d, dict):
        return NEUTRAL
    try:
        return clean(d.get("ev", 0.0), d.get("gamma", 1.0))
    except (TypeError, ValueError):
        return NEUTRAL


def put(data: Dict[str, Any], plate: str, ev: float, gamma: float) -> Tuple[float, float]:
    """Write the setting into project.json data (neutral = the key removed)."""
    grp = group_of(plate)
    if grp is None:
        raise ValueError(f"plate „{plate}” nie ma ekspozycji")
    v = clean(ev, gamma)
    d = dict(data.get(KEY) or {})
    d.pop(grp, None)
    if v != NEUTRAL:
        d[grp] = {"ev": v[0], "gamma": v[1]}
    if d:
        data[KEY] = d
    else:
        data.pop(KEY, None)
    return v


def tag(v: Tuple[float, float]) -> str:
    """Signature text; "" = neutral, so everything computed before this setting existed stays valid."""
    return "" if tuple(v) == NEUTRAL else f"ev{v[0]:+.2f}_g{v[1]:.2f}"


def white(ev: float) -> float:
    """The linear value that becomes white."""
    return float(2.0 ** -float(ev))


@lru_cache(maxsize=32)
def _display(ev: float, gamma: float) -> Callable[[np.ndarray], np.ndarray]:
    from engine.ingest import plate_to_display_float

    def display(lin: np.ndarray) -> np.ndarray:
        return plate_to_display_float(lin, white(ev), gamma)
    display.__name__ = f"display_{tag((ev, gamma))}"
    display.elementwise = True
    display.lut_white, display.lut_gamma = white(ev), float(gamma)
    display.exposure_tag = tag((ev, gamma))
    return display


def display_for(v: Tuple[float, float], neutral: Callable[[np.ndarray], np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
    """Scene-linear -> the models' picture with this setting; `neutral` itself when nothing is set."""
    return neutral if tuple(v) == NEUTRAL else _display(*v)


def project_tag(work_dir: Path) -> str:
    """Tag of the beauty setting in <work>/project.json now (engine/stages.py compares results with it)."""
    try:
        return tag(get(json.loads((Path(work_dir) / "project.json").read_text(encoding="utf-8"))))
    except (OSError, ValueError):
        return ""


def source_ok(pattern: str, colorspace: str) -> bool:
    """Only scene-linear EXR data has anything above white; an 8-bit source goes to the models as it is."""
    return str(pattern or "").lower().endswith(".exr") and any(
        t in str(colorspace or "").upper() for t in ("ACES", "LINEAR", "RAW"))
