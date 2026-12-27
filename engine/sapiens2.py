# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
r"""engine/sapiens2.py - Sapiens2 body-part segmentation (Meta, `facebook/sapiens2-seg-0.4b`, Sapiens2 License –
commercial use allowed, no surveillance / biometrics / deepfakes) as the source of the automatic band proposal
(engine/bandseed.py, plan docs/PLAN_SAPIENS2.md point 1, tests local_results/sapiens2_band_2026-10-22 and
sapiens2_vitmatte_2026-10-22).

Runs only in ComfyUI's Python, one long-lived worker (engine/sapiens2_worker.py; same machinery as
`ComfyVitMatteRunner`). Only people: the model knows body parts, nothing else.
Weights: the user downloads them (Doctor rule): HF cache, `facebook/sapiens2-seg-0.4b` ~1.63 GB; 0.17 s / frame and
2.8 GB VRAM in fp16 on an RTX 3080 Ti (2026-10-22).
"""

from __future__ import annotations

import atexit
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from engine import vitmatte

WORKER = Path(__file__).resolve().parent / "sapiens2_worker.py"
DEFAULT_MODEL = "facebook/sapiens2-seg-0.4b"
LABEL = "Sapiens2-seg-0.4B"
INPUT_HW = (1024, 768)          # the model's training aspect (H x W): the person crop is grown to 4:3 portrait
CROP_MARGIN = 0.15              # around the outline bbox (the test 2026-10-22)


class ComfySapiens2Runner(vitmatte.ComfyVitMatteRunner):
    """Sapiens2 segmentation in ComfyUI's Python: `classes(img_bgr)` -> (H, W) uint8 class map 0..28."""

    label = LABEL
    doctor_item = "Model: Sapiens2-seg-0.4B"
    worker = WORKER
    tmp_prefix = "md_sapiens2_"

    def classes(self, img_bgr: np.ndarray) -> np.ndarray:
        rgb = np.ascontiguousarray(np.clip(img_bgr[..., ::-1], 0, 1), dtype=np.float32)
        return np.clip(np.rint(self.forward(rgb)), 0, 28).astype(np.uint8)


def person_crop(core: np.ndarray, h: int, w: int) -> Optional[Tuple[int, int, int, int]]:
    """(x, y, w, h) of the crop the model sees: the outline bbox + 15 %, grown to the model's 3:4 (W:H) aspect; may
    reach outside the frame (padded black). None = empty outline."""
    ys, xs = np.where(np.asarray(core) > 0.5)
    if not len(xs):
        return None
    x0, x1, y0, y1 = float(xs.min()), float(xs.max() + 1), float(ys.min()), float(ys.max() + 1)
    bw, bh = x1 - x0, y1 - y0
    x0, x1, y0, y1 = x0 - CROP_MARGIN * bw, x1 + CROP_MARGIN * bw, y0 - CROP_MARGIN * bh, y1 + CROP_MARGIN * bh
    cx, cy, bw, bh = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    ah, aw = INPUT_HW
    if bw / bh > aw / ah:
        bh = bw * ah / aw
    else:
        bw = bh * aw / ah
    return int(round(cx - bw / 2)), int(round(cy - bh / 2)), max(1, int(round(bw))), max(1, int(round(bh)))


def segment_object(runner: Any, img_bgr: np.ndarray, core: np.ndarray) -> np.ndarray:
    """Full-frame class map (uint8; 255 = outside the crop) of the person whose outline is `core`."""
    h, w = core.shape[:2]
    out = np.full((h, w), 255, np.uint8)
    box = person_crop(core, h, w)
    if box is None:
        return out
    bx, by, bw, bh = box
    pad = cv2.copyMakeBorder(np.asarray(img_bgr, np.float32), max(0, -by), max(0, by + bh - h), max(0, -bx),
                             max(0, bx + bw - w), cv2.BORDER_CONSTANT, value=0)
    ox, oy = max(0, -bx), max(0, -by)
    crop = pad[by + oy: by + oy + bh, bx + ox: bx + ox + bw]
    cls = runner.classes(crop)
    xa, ya, xb, yb = max(0, bx), max(0, by), min(w, bx + bw), min(h, by + bh)
    out[ya:yb, xa:xb] = cls[ya - by: yb - by, xa - bx: xb - bx]
    return out


POSE_MODEL = "facebook/sapiens2-pose-0.4b"
POSE_LABEL = "Sapiens2-pose-0.4B"


class ComfySapiens2PoseRunner(vitmatte.ComfyVitMatteRunner):
    """Sapiens2 pose in ComfyUI's Python (the same worker file): the 308 joints of the person in a box - body, feet, both hands.
    Weights 1.7 GB; 0.16 s / frame and 2.2 GB VRAM in fp16 on an RTX 4090 (2026-12-26). Used by engine/roto_parts.py."""

    label = POSE_LABEL
    doctor_item = "Model: Sapiens2-pose-0.4B"
    worker = WORKER
    tmp_prefix = "md_sapiens2_pose_"

    def joints(self, img_bgr: np.ndarray, core: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """(joints (308, 2) in pixels of the picture, scores (308,)) of the person whose outline is `core`; None = empty."""
        ys, xs = np.flatnonzero((np.asarray(core) > 0.5).any(axis=1)), np.flatnonzero((np.asarray(core) > 0.5).any(axis=0))
        if not len(ys):
            return None
        x0, x1, y0, y1 = int(xs[0]), int(xs[-1]) + 1, int(ys[0]), int(ys[-1]) + 1
        mx, my = int(0.35 * max(x1 - x0, (y1 - y0) * 0.75)), int(0.35 * max(y1 - y0, (x1 - x0) / 0.75))   # what the model sees around the box
        cx, cy = max(0, x0 - mx), max(0, y0 - my)
        crop = np.clip(img_bgr[cy:y1 + my, cx:x1 + mx, ::-1], 0, 1).astype(np.float32)
        k = min(1.0, 1.5 * INPUT_HW[0] / max(crop.shape[:2]))         # the model works at 1024 x 768: no need to pass 4K on
        if k < 1:
            crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        r = self.forward(np.ascontiguousarray(crop), box=[k * v for v in (x0 - cx, y0 - cy, x1 - x0, y1 - y0)])
        return r[:, :2] / k + [cx, cy], r[:, 2]


_RUNNERS: Dict[str, Any] = {}


def get_runner(model_id: str = DEFAULT_MODEL) -> ComfySapiens2Runner:
    """Process-wide runner (tests monkeypatch this to a mock)."""
    return vitmatte.pooled_comfy_runner(_RUNNERS, ComfySapiens2Runner, model_id)


def pose_runner(model_id: str = POSE_MODEL) -> ComfySapiens2PoseRunner:
    return vitmatte.pooled_comfy_runner(_RUNNERS, ComfySapiens2PoseRunner, model_id)


def pose_cached() -> bool:
    """The weights are on this disk (files only; the Doctor checks ComfyUI's Python)."""
    from engine.stage_models import hf_cached
    return hf_cached(POSE_MODEL)


def close_runners() -> None:
    vitmatte.close_pool(_RUNNERS)


atexit.register(close_runners)
