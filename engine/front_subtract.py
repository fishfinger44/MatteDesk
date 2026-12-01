# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
r"""engine/front_subtract.py - objects in front (smaller depth_order) subtracted from the SAM 3.1 core of an object
behind them (MatteSubtractFront on the core, spec 5.2 pkt 6), one frame at a time.

`subtract_front(core, front, soft=None, user_key=False)` -> (core, soft, flag):
- only the front object's interior (eroded 8 px) is removed: the back object stays continuous under the front edge
  band, so the export's MatteSubtractFront gives a seamless boundary (9: never max);
- where the front object touches this one (<= 3 px of its core), the back core continues under the front's 2-px soft
  edge (amodal within 8 px) – otherwise the modal SAM hole + the front's soft edge leave a seam;
- a frame with a user key is never cut (the user's mask is final);
- a front object that contains most of this core (>= SAME_OBJECT of its pixels) is the SAME object, not an occluder:
  SAM 3.1 masks are modal, so a real occluder overlaps the back core only at the contact. Two objects detected on
  the same thing (SD160_170 2026-11-25: five „black spike” objects on one spike) used to hollow every object behind
  the first into an 8-px outline, key frames included; now nothing is cut and the flag says why;
- `flag`: the tracker jumped onto the front object (IoU of the two cores > 0.3) -> message for the UI.
The soft map (SAM 3.1 probabilities, uint8) mirrors every change of the core.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

JUMP_IOU = 0.3          # IoU of the back core with the front core above which the tracker is taken to have jumped
SAME_OBJECT = 0.5       # share of the back core inside the front core above which both are the same object


def subtract_front(core: np.ndarray, front: np.ndarray, soft: Optional[np.ndarray] = None, user_key: bool = False,
                   front_name: str = "") -> Tuple[np.ndarray, Optional[np.ndarray], Optional[str]]:
    from engine.segment import iou as _iou
    core = core.astype(bool)
    fm = front.astype(bool)
    flag = None
    if _iou(core, fm) > JUMP_IOU:
        flag = f"tracker przeskoczył na obiekt z przodu ({front_name}) – dodaj klucz"
    if user_key:
        return core, soft, flag
    if core.any() and (core & fm).sum() >= SAME_OBJECT * core.sum():
        return core, soft, (f"obiekt z przodu „{front_name}” obejmuje ten sam obszar (ten sam obiekt?) – nie odjęto; "
                            f"usuń duplikat albo popraw klucz")
    inner = cv2.erode(fm.astype(np.uint8), np.ones((17, 17), np.uint8)).astype(bool)
    occl = cv2.dilate(fm.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if core.any():
        near = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 5) <= 3
        core = core | (occl & near)
        if soft is not None:
            soft = np.where(occl & near, 255, soft).astype(np.uint8)
    core = core & ~inner
    if soft is not None:
        soft = np.where(inner, 0, soft).astype(np.uint8)
    return core, soft, flag
