# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""tests/vmm_node_sim.py - A faithful in-process copy of the ComfyUI side of the VideoMaMa graph (engine/videomama.vmm_graph),
for bit-identity tests of the MatteDesk side (no ComfyUI, no GPU).

What it copies, step by step (read from ComfyUI-VideoMaMa nodes.py / pipeline_svd_mask.py, PlateMatte plate_io.py and
ComfyUI comfy_extras/nodes_images.py, 2026-11-30):
  PlateLoadEXR       – the float32 EXR values as stored (R, G, B channels; no clamp)
  ImageToMask        – the red channel
  VideoMaMaSampler   – (x * 255).astype(uint8) per frame, PIL LANCZOS to the target size (long side = max_resolution,
                       multiples of 8), the model (here `model`: a deterministic stand-in returning one grey uint8 image
                       per frame at the target size – the real pipeline means its channels and repeats them), PIL
                       LANCZOS back to the input size, / 255, mean of the channels
  MaskToImage        – the mask in three channels
  SaveImageAdvanced  – png 16-bit: (v * 65535).clamp(0, 65535) truncated to int
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional

import cv2
import numpy as np
from PIL import Image


def target_size(w: int, h: int, max_resolution: int):
    """VideoMaMaSampler._compute_target_size."""
    if w >= h:
        nw, nh = max_resolution, int(h * max_resolution / w)
    else:
        nh, nw = max_resolution, int(w * max_resolution / h)
    return max((nw // 8) * 8, 8), max((nh // 8) * 8, 8)


def default_model(cond: Image.Image, mask: Image.Image) -> np.ndarray:
    """Deterministic stand-in for the diffusion pass: a grey uint8 image at the target size that depends on both inputs
    (soft mask edge + a little of the image) – enough levels for the resampling to matter."""
    m = np.asarray(mask, np.float32)
    g = np.asarray(cond.convert("L"), np.float32)
    v = cv2.GaussianBlur(m, (0, 0), 1.5) * 0.85 + g * 0.15
    return np.clip(v, 0, 255).astype(np.uint8)


def sampler(images: np.ndarray, masks: np.ndarray, max_resolution: int,
            model: Callable[[Image.Image, Image.Image], np.ndarray] = default_model) -> np.ndarray:
    """images (N, H, W, 3) RGB float32, masks (N, H, W) float32 -> (N, H, W) float32 (VideoMaMaSampler.run_inference)."""
    n, h, w = images.shape[:3]
    tw, th = target_size(w, h, max_resolution)
    out = []
    for i in range(n):
        cond = Image.fromarray((images[i] * 255).astype(np.uint8), mode="RGB").resize((tw, th), Image.LANCZOS)
        mk = Image.fromarray((masks[i] * 255).astype(np.uint8), mode="L").resize((tw, th), Image.LANCZOS)
        grey = model(cond, mk)
        fr = Image.fromarray(np.repeat(grey[..., None], 3, axis=2), mode="RGB").resize((w, h), Image.LANCZOS)
        out.append((np.array(fr).astype(np.float32) / 255.0).mean(axis=-1))
    return np.stack(out, axis=0)


def png16(mask: np.ndarray) -> np.ndarray:
    """MaskToImage + SaveImageAdvanced png 16-bit: HxW float -> HxWx3 uint16 (truncated, as torch .to(int32))."""
    v = np.clip(mask.astype(np.float32) * np.float32(65535.0), 0, 65535).astype(np.int32).astype(np.uint16)
    return np.repeat(v[..., None], 3, axis=2)


def read_exr_rgb(path: Path) -> np.ndarray:
    """PlateLoadEXR of an EXR written by cv2 (BGR float32): the same float32 values, RGB order."""
    a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if a.ndim == 2:
        a = np.dstack([a, a, a])
    return np.ascontiguousarray(a[..., 2::-1].astype(np.float32))


def handler(out_root: Path, record: Optional[list] = None,
            model: Callable[[Image.Image, Image.Image], np.ndarray] = default_model):
    """MockComfyClient handler for "SaveImageAdvanced" running the whole VideoMaMa graph as ComfyUI would."""
    from engine.depth import frame_path
    out_root = Path(out_root)

    def h(graph):
        img, msk, sv = graph["1"]["inputs"], graph["2"]["inputs"], graph["7"]["inputs"]
        res = int(graph["5"]["inputs"]["max_resolution"])
        n = img["last_frame"] - img["first_frame"] + 1
        ims = np.stack([read_exr_rgb(frame_path(img["path_pattern"], img["first_frame"] + i)) for i in range(n)])
        mks = np.stack([read_exr_rgb(frame_path(msk["path_pattern"], msk["first_frame"] + i))[..., 0] for i in range(n)])
        if record is not None:
            record.append({"n": n, "res": res, "in_shape": tuple(ims.shape[1:3])})
        mattes = sampler(ims, mks, res, model)
        sub, stem = sv["filename_prefix"].rsplit("/", 1)
        (out_root / sub).mkdir(parents=True, exist_ok=True)
        images: List[dict] = []
        for i in range(n):
            name = f"{stem}_{i + 1:05d}_.png"
            cv2.imwrite(str(out_root / sub / name), png16(mattes[i]))
            images.append({"filename": name, "subfolder": sub, "type": "output"})
        return {"7": {"images": images}}
    return h
