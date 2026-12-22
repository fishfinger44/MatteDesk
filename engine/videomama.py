# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""engine/videomama.py - stage "VideoMaMa" between stage 3 (MatAnyone2) and stage 4 (ViTMatte) (user decision 2026-10-16,
after the A/B test local_results/videomama_m2/REPORT.md).

VideoMaMa (CVPR 2026, cvlab-kaist; Stable Video Diffusion prior, one diffusion step in the VAE latent) turns a video +
a binary guide mask into an alpha matte. It runs in ComfyUI through the community node ComfyUI-VideoMaMa (@okdalto:
VideoMaMaPipelineLoader + VideoMaMaSampler); the guide is ALWAYS the mask 1+2 (SAM 3.1 core + brush corrections, a group =
its whole), the image the plate-to-mask crop.
Its matte is then put over a BASE chosen by the user (setting `base`):
  "core"      – the mask 1+2 (default; with it VideoMaMa makes the whole edge – on CLIP2_A the calmest hard edge),
  "matanyone" – the stage-3 result.
Composition = the one band of every stage (engine/bandsys.py, user decision 2026-10-24): VideoMaMa decides in the band
`reach_px` outside .. `inset_px` inside the base edge (band points shape it), blended into the base over `feather_px`
from the inner edge and `outer_feather_px` from the outer one; beyond the band = the base (strays / islands cut off).
(The former „protect” composition – max(base, matte) outside the base with a protect ramp – is gone.)
The node runs every frame it gets in ONE UNet pass, so frames go in batches (separate prompts); batches overlap and are
crossfaded – without the overlap every batch start jumps (CLIP2_A: hard-edge flicker x1.9, hair x2.8 on the boundaries;
24 / overlap 8 -> +4 %).
Measured on SH050 (RTX 4090, Comfy 0.40): full 1280 x 720 frames, batches of 24 = 0.73 s / frame (with overlap 8:
1.14 s), 16.2 GB VRAM peak (whole GPU); a 448 px crop: 0.16 s / frame, 8.1 GB.
Resolution, batch and overlap default to "auto" (user 2026-12-15, `resolve_auto`): the resolution follows the GPU's
memory; the batch does not, because the peak does not depend on it (engine/vram_table.json: 12 = 24 frames).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from engine.ltx_alpha import batches, crossfade_weight, sdf_px

NODE_PACK = "ComfyUI-VideoMaMa"
NODE_REPO = "https://github.com/okdalto/ComfyUI-VideoMaMa"
VMM_NODES = ("VideoMaMaPipelineLoader", "VideoMaMaSampler", "PlateLoadEXR", "ImageToMask", "MaskToImage",
             "SaveImageAdvanced")
MODELS_SUBDIR = "videomama"
# files the node loads (models_dir/videomama/...): repo, path in the repo, GB. Only these parts of SVD-xt (the node
# loads feature_extractor, image_encoder fp16, vae fp16 from the base; the UNet comes from VideoMaMa) – 7.1 GB in all
# instead of the 32.6 GB of the whole SVD-xt repo.
SVD_DIR, UNET_DIR = "stable-video-diffusion-img2vid-xt", "VideoMaMa"
VMM_FILES = [
    (SVD_DIR, "stabilityai/stable-video-diffusion-img2vid-xt", "model_index.json", 0.0),
    (SVD_DIR, "stabilityai/stable-video-diffusion-img2vid-xt", "feature_extractor/preprocessor_config.json", 0.0),
    (SVD_DIR, "stabilityai/stable-video-diffusion-img2vid-xt", "scheduler/scheduler_config.json", 0.0),
    (SVD_DIR, "stabilityai/stable-video-diffusion-img2vid-xt", "image_encoder/config.json", 0.0),
    (SVD_DIR, "stabilityai/stable-video-diffusion-img2vid-xt", "image_encoder/model.fp16.safetensors", 1.26),
    (SVD_DIR, "stabilityai/stable-video-diffusion-img2vid-xt", "vae/config.json", 0.0),
    (SVD_DIR, "stabilityai/stable-video-diffusion-img2vid-xt", "vae/diffusion_pytorch_model.fp16.safetensors", 0.2),
    (UNET_DIR, "SammyLim/VideoMaMa", "unet/config.json", 0.0),
    (UNET_DIR, "SammyLim/VideoMaMa", "unet/diffusion_pytorch_model.safetensors", 6.1),
]
BASES = ("core", "matanyone")
OFFLOADS = ("auto", "on", "off")
VMM_DEFAULTS: Dict[str, Any] = {
    "base": "core",           # core = mask 1+2 | matanyone = stage-3 result (CLIP2_A: the MA base keeps MA's boiling edge)
    # the band (engine/bandsys.py BAND_DEFAULTS – one set of defaults for every stage, 2026-10-24): VideoMaMa REPLACES
    # the base from reach_px outside to inset_px inside its edge, blended over the two feathers; band control points
    # shape the band (engine/bandmap.py; [] = constant band), the sliders' reference scales them
    "reach_px": 40.0,
    "inset_px": 2.0,
    "feather_px": 2.0,
    "outer_feather_px": 8.0,
    "band_points": [],
    "band_ref_out": None,
    "band_ref_in": None,
    "max_side": "auto",       # long side VideoMaMa works at (the crop is scaled DOWN only; multiples of 8) | auto
    "batch": "auto",          # frames per UNet pass | auto
    "overlap": "auto",        # frames shared by neighbouring batches (linear crossfade) | auto
    "seed": 42,
    "offload": "auto",        # model CPU offload: auto = on when the Comfy GPU has < 20 GB (16 GB peak at 1280 px)
}
# the band values FROM BAND_DEFAULTS, as LTX-2.5 does (the inset feather stayed 8 here when 166fa62 made it 2)
from engine.bandsys import BAND_DEFAULTS as _BD  # noqa: E402
VMM_DEFAULTS.update(reach_px=_BD["out_px"], inset_px=_BD["in_px"], feather_px=_BD["inset_feather_px"],
                    outer_feather_px=_BD["outer_feather_px"])
SETTING_KEYS = tuple(VMM_DEFAULTS)
AUTO_KEYS = ("max_side", "batch", "overlap")
AUTO_FULL = {"max_side": 1280, "batch": 24, "overlap": 8}   # auto on a card where everything fits = the fixed defaults until 2026-12-15
AUTO_MIN_SIDE = 320       # auto never goes lower (a smaller card: the forecast window warns)
AUTO_HOLD_GB = 0.2        # the card's own auto side is kept while its peak still fits next to the other programs


def vmm_settings(obj: Optional[Dict[str, Any]] = None, defaults: Optional[Dict[str, Any]] = None,
                 overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """VMM_DEFAULTS <- defaults.json "videomama" <- object field `videomama` (known keys, validated). The band:
    `s["band"]` = engine/objband.band_for(obj, "videomama", own=the validated stage fields, overrides) – the shared
    object band unless the stage is detached; the legacy keys reach_px / inset_px / feather_px / outer_feather_px /
    band_points / band_ref_* / band_owner are its thin mapping for old readers. `overrides` = palette values not saved
    yet (canonical or legacy names)."""
    s = dict(VMM_DEFAULTS)
    for src in (defaults or {}, (obj or {}).get("videomama") or {}):
        s.update({k: v for k, v in src.items() if k in VMM_DEFAULTS and (v is not None or k in ("band_ref_out", "band_ref_in"))})
    s["base"] = s["base"] if s["base"] in BASES else "core"
    s["offload"] = s["offload"] if s["offload"] in OFFLOADS else "auto"
    s["reach_px"] = float(min(400.0, max(0.0, float(s["reach_px"]))))
    s["inset_px"] = float(min(200.0, max(0.0, float(s["inset_px"]))))
    s["feather_px"] = float(min(64.0, max(0.0, float(s["feather_px"] or 0.0))))
    s["outer_feather_px"] = float(min(200.0, max(0.0, float(s["outer_feather_px"] or 0.0))))
    from engine.bandmap import band_points
    s["band_points"] = band_points({"band_points": s.get("band_points")}) if s.get("band_points") else []
    if s["max_side"] != "auto":
        s["max_side"] = int(min(2048, max(256, int(s["max_side"]) // 8 * 8)))
    if s["batch"] != "auto":
        s["batch"] = int(min(64, max(4, int(s["batch"]))))
    if s["overlap"] != "auto":
        nb = AUTO_FULL["batch"] if s["batch"] == "auto" else s["batch"]
        s["overlap"] = int(max(0, min(int(s["overlap"]), nb // 2)))
    s["seed"] = int(s["seed"])
    from engine.objband import band_for   # the one band settings model (2026-10-24)
    b = band_for(obj, "videomama", own=s, overrides=overrides)
    s.update(b.legacy())
    s["band"] = b
    return s


def object_settings(obj: Optional[Dict[str, Any]] = None, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """vmm_settings with defaults.json "videomama" (project-wide defaults) under the object's own `videomama`."""
    try:
        d = json.loads((Path(__file__).resolve().parent.parent / "defaults.json").read_text(encoding="utf-8")).get("videomama")
    except (OSError, ValueError):
        d = None
    return vmm_settings(obj, d or {}, overrides)


def resolve_auto(s: Dict[str, Any], card: Optional[float] = None, others_gb: Optional[float] = None,
                 offload: bool = False, table: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """`s` with numbers in place of "auto" (user 2026-12-15: "dopasowywaly do kompa"). Numbers chosen by hand stay.
      max_side – the largest side (64 px steps, at most 1280 = the measured range) whose forecast peak
                 (engine/vram_forecast) fits the card; `others_gb` = what other programs hold now (None = not known:
                 the desktop's usual share). Unknown card = 1280.
      batch    – 24 on every card: the peak does not depend on it, a shorter batch only adds flicker at the seams.
      overlap  – a third of the batch (24 -> 8, 12 -> 4)."""
    out = dict(s)
    if s["max_side"] == "auto":
        out["max_side"] = AUTO_FULL["max_side"]
        if card:
            from engine import vram_forecast as vf
            from engine.vram_fit import DESKTOP_GB
            var = "offload" if offload else "default"

            def largest(budget):
                return vf.side_for("videomama", 0, budget, var, table, lo=AUTO_MIN_SIDE, hi=AUTO_FULL["max_side"]) or AUTO_MIN_SIDE
            if vf.fit(vf.points("videomama", var, table)) is not None:
                side = largest(card - vf.MARGIN_GB - DESKTOP_GB)
                if others_gb is not None and vf.predict("videomama", vf.mpx(side, side), var, table) > card - others_gb - AUTO_HOLD_GB:
                    side = min(side, largest(card - vf.MARGIN_GB - others_gb))
                out["max_side"] = side
    if s["batch"] == "auto":
        out["batch"] = AUTO_FULL["batch"]
    if s["overlap"] == "auto":
        out["overlap"] = out["batch"] // 3
    return out


def sig_matches(fn: Callable[[Dict[str, Any]], str], s: Dict[str, Any], recorded: Optional[str]) -> bool:
    """Is a version's recorded signature (`fn` = model_sig | settings_sig) the one of the settings `s`? "auto" is signed
    as auto, so a result does not go stale when the GPU memory changes; versions computed before 2026-12-15 carry the
    fixed defaults of that time, which the same settings now call auto."""
    if recorded == fn(s):
        return True
    auto = [k for k in AUTO_KEYS if s.get(k) == "auto"]
    return bool(auto) and recorded == fn({**s, **{k: AUTO_FULL[k] for k in auto}})


def model_sig(s: Dict[str, Any]) -> str:
    """What the RAW VideoMaMa matte depends on (a change = run the model again)."""
    d = {k: s.get(k) for k in ("max_side", "batch", "overlap", "seed")}
    return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def settings_sig(s: Dict[str, Any]) -> str:
    """The whole stage result: the model run + the band composition (2026-10-24: one signature, the band always in it –
    versions computed before that day show „↻ do przeliczenia” once)."""
    d = {k: s.get(k) for k in ("base", "reach_px", "inset_px", "feather_px", "outer_feather_px", "max_side", "batch",
                               "overlap", "seed")}
    d.update(band_points=s.get("band_points") or [], band_ref=[s.get("band_ref_out"), s.get("band_ref_in")])
    if s.get("whole_core"):   # „cały rdzeń” – only when on (results computed before keep their signature)
        d["whole_core"] = True
    return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


# ----------------------------------------------------------------------------- models / nodes
def models_root(models_dir: Optional[Path]) -> Optional[Path]:
    return Path(models_dir) / MODELS_SUBDIR if models_dir else None


def models_status(models_dir: Optional[Path]) -> List[Dict[str, Any]]:
    """Every file the node loads: {dir, repo, file, gb, present}."""
    root = models_root(models_dir)
    out = []
    for sub, repo, fn, gb in VMM_FILES:
        p = root / sub / fn if root else None
        ok = bool(p and p.exists() and p.stat().st_size > (0.9 * gb * 1e9 if gb else 0))
        out.append({"dir": sub, "repo": repo, "file": fn, "gb": gb, "present": ok})
    return out


def missing_nodes(object_info: Optional[Dict[str, Any]]) -> List[str]:
    return [n for n in VMM_NODES if not object_info or n not in object_info]


def offload_on(s: Dict[str, Any], system_stats: Optional[Dict[str, Any]]) -> bool:
    if s["offload"] != "auto":
        return s["offload"] == "on"
    try:
        vram = float(((system_stats or {}).get("devices") or [{}])[0].get("vram_total") or 0)
    except (TypeError, ValueError, IndexError):
        vram = 0.0
    return 0 < vram < 20e9


def work_side(w: int, h: int, max_side: int) -> int:
    """`max_resolution` of the node (long side, multiple of 8): the crop's own size, never upscaled."""
    return int(max(64, min(max_side, max(w, h)) // 8 * 8))


# ----------------------------------------------------------------------------- composition
def inset_w(s: Dict[str, Any]) -> float:
    """The inset width of the band geometry: inf with „Wcięcie: cały rdzeń” (engine/bandsys `whole`), else inset_px."""
    return float("inf") if s.get("whole_core") else s["inset_px"]


def compose(base: np.ndarray, vmm: np.ndarray, reach: float, inset: float, feather: float = 0.0,
            outer_feather: float = 0.0, pts=None, in_unit: float = 0.0) -> np.ndarray:
    """Base (0..1, the mask 1+2 or the stage-3 alpha) + VideoMaMa matte -> the stage alpha through the one band of every
    stage (engine/bandsys.compose): VideoMaMa in the band `reach` px outside .. `inset` px inside the base edge, blended
    into the base over `feather` px from the inner band edge and `outer_feather` px from the outer one; band points
    (x, y, out, in in the crop's pixels) shape the band; beyond the band = the base. Composed in the box the band can
    reach (engine/bandsys.in_band_box – the same values as on the whole crop)."""
    from engine.bandsys import band_widths, in_band_box
    from engine.bandsys import compose as band_compose
    def one(box, p):            # clip(base) > 0 where base > 0: the box is found on the base as given, clipped inside it
        bb = np.clip(base[box].astype(np.float32), 0, 1)
        o, i = band_widths(bb, reach, inset, p)
        fe = feather
        if np.isinf(i).all():   # „cały rdzeń”: the points' inner whiskers shape the feather (in_unit = the inset slider)
            from engine.bandsys import whole_feather
            fe = whole_feather(bb, feather, p, in_unit)
        return band_compose(bb, np.clip(vmm[box].astype(np.float32), 0, 1), sdf_px(bb), o, i, fe, outer_feather)
    return in_band_box(base, one, reach, inset, feather, outer_feather, pts, in_unit)


def band_u8(base: np.ndarray, s: Dict[str, Any], pts=None) -> np.ndarray:
    """Band preview of the palette (PNG fallback of an old page): 128 = the band (VideoMaMa decides), 255 = the base
    deeper inside."""
    from engine.bandsys import band_area, band_widths
    b = np.clip(base.astype(np.float32), 0, 1)
    d = sdf_px(b)
    o, i = band_widths(b, s["reach_px"], inset_w(s), pts)
    out = np.zeros(d.shape, np.uint8)
    out[band_area(d, o, i)] = 128
    out[d > np.asarray(i, np.float32)] = 255
    return out


# ----------------------------------------------------------------------------- Comfy graph
def vmm_graph(img_pattern: str, mask_pattern: str, n_frames: int, max_res: int, out_prefix: str, models_root_: str,
              seed: int = 42, offload: bool = False) -> Dict[str, Any]:
    """API graph: PlateLoadEXR (crops 0..n-1, display 0..1) + guide masks -> VideoMaMa -> 16-bit PNG mattes."""
    L = lambda nid, slot=0: [str(nid), slot]
    ld = lambda pat: {"class_type": "PlateLoadEXR", "inputs": {"path_pattern": pat, "first_frame": 0, "last_frame": n_frames - 1,
                                                               "crop_x": 0, "crop_y": 0, "crop_w": 0, "crop_h": 0}}
    root = models_root_.replace("\\", "/").rstrip("/")
    return {
        "1": ld(img_pattern),
        "2": ld(mask_pattern),
        "3": {"class_type": "ImageToMask", "inputs": {"image": L(2), "channel": "red"}},
        "4": {"class_type": "VideoMaMaPipelineLoader",
              "inputs": {"base_model_path": f"{root}/{SVD_DIR}", "unet_checkpoint_path": f"{root}/{UNET_DIR}",
                         "precision": "fp16", "enable_model_cpu_offload": bool(offload), "vae_encode_chunk_size": 4,
                         "attention_mode": "auto", "enable_vae_tiling": False, "enable_vae_slicing": True}},
        "5": {"class_type": "VideoMaMaSampler",
              "inputs": {"pipeline": L(4), "images": L(1), "masks": L(3), "seed": int(seed), "max_resolution": int(max_res),
                         "fps": 7, "motion_bucket_id": 127, "noise_aug_strength": 0.0}},
        "6": {"class_type": "MaskToImage", "inputs": {"mask": L(5)}},
        "7": {"class_type": "SaveImageAdvanced", "inputs": {"images": L(6), "filename_prefix": out_prefix, "format": "png",
                                                            "format.bit_depth": "16-bit", "format.input_color_space": "sRGB"}},
    }


# ----------------------------------------------------------------------------- the ComfyUI side, at the model's size
# Until 2026-11-30 the graph got the whole crop (float32 EXR, a 6880 px group crop = 2 x 570 MB per frame) and the node
# itself shrank it to max_resolution and blew its matte back up to the crop (16-bit PNG of the crop): ~45 s of ComfyUI
# I/O and ~2 min of MatteDesk writing / reading per segment around a 17 s model pass (SH160_170 pajak_grupa). Now the
# node's own resampling is done here, step for step (ComfyUI-VideoMaMa nodes.py VideoMaMaSampler, read 2026-11-30):
#   in:  (x * 255).astype(uint8) per frame, PIL LANCZOS to the target size (long side = max_resolution, multiples of 8);
#        the mask the same way from its red channel (0 / 255);
#   out: the model's grey frame (uint8 at the target size), PIL LANCZOS back to the input size, / 255, mean of the three
#        identical channels; MaskToImage + SaveImageAdvanced png 16-bit = (v * 65535) truncated.
# The graph gets the frames already at the target size (the node's resize is then a copy) as float32 (k + 0.5) / 255
# (its uint8 cast gives k back), returns the matte at that size, and the resampling back + the 16-bit quantisation run
# here – the same values bit for bit (tests/test_vmm_model_size.py with tests/vmm_node_sim.py, a copy of the node).
def node_target(w: int, h: int, max_res: int) -> Tuple[int, int]:
    """(tw, th): VideoMaMaSampler._compute_target_size (long side = max_res, aspect kept, multiples of 8)."""
    if w >= h:
        nw, nh = max_res, int(h * max_res / w)
    else:
        nh, nw = max_res, int(w * max_res / h)
    return max((nw // 8) * 8, 8), max((nh // 8) * 8, 8)


def node_image_u8(img: np.ndarray, tw: int, th: int) -> np.ndarray:
    """A plate-to-mask crop (float BGR 0..1) as the node sees it at the target size: RGB uint8 (th, tw, 3)."""
    from PIL import Image
    rgb = np.ascontiguousarray(np.clip(img, 0, 1), np.float32)[..., 2::-1]
    u8 = np.ascontiguousarray((rgb * 255).astype(np.uint8))
    return np.asarray(Image.fromarray(u8, mode="RGB").resize((tw, th), Image.LANCZOS))


def node_mask_u8(mask: np.ndarray, tw: int, th: int) -> np.ndarray:
    """A guide mask (> 0.5 = 1) as the node sees it at the target size: uint8 (th, tw)."""
    from PIL import Image
    u8 = ((np.asarray(mask) > 0.5).astype(np.float32) * 255).astype(np.uint8)
    return np.asarray(Image.fromarray(u8, mode="L").resize((tw, th), Image.LANCZOS))


def u8_to_node(u8: np.ndarray) -> np.ndarray:
    """uint8 -> the float32 that the node's `(x * 255).astype(uint8)` turns back into the same uint8: (k + 0.5) / 255."""
    return ((u8.astype(np.float32) + np.float32(0.5)) / np.float32(255.0)).astype(np.float32)


def _out_tables() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(png16, value, level_of): for every uint8 level k of the model's grey frame – the 16-bit PNG value the graph
    saves (node: / 255, mean of 3 channels; SaveImageAdvanced: * 65535 truncated), the float32 decode_matte gives for
    that PNG, and the inverse map PNG value -> k (-1 = never saved)."""
    k = np.arange(256)
    v = (np.repeat(k.astype(np.uint8)[:, None], 3, axis=1).astype(np.float32) / 255.0).mean(axis=-1)
    png = np.clip(v.astype(np.float32) * np.float32(65535.0), 0, 65535).astype(np.int32).astype(np.uint16)
    val = (np.repeat(png[:, None], 3, axis=1).astype(np.float32) / 65535.0).mean(axis=1).astype(np.float32)
    inv = np.full(65536, -1, np.int32)
    inv[png] = k
    return png, val, inv


_PNG16, _VAL, _LEVEL = _out_tables()


def node_levels(png_bytes: bytes) -> Tuple[np.ndarray, int]:
    """The graph's 16-bit PNG at the target size -> (the model's uint8 levels, pixels whose value no level saves – 0
    with the node as read 2026-11-30; those take the nearest level)."""
    a = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise ValueError("VideoMaMa: nieczytelny PNG wyniku")
    if a.ndim == 3:
        a = a[..., 0]
    if a.dtype != np.uint16:   # an 8-bit PNG: the levels as they are
        return a.astype(np.uint8), 0
    k = _LEVEL[a]
    bad = k < 0
    nbad = int(bad.sum())
    if nbad:
        k = np.where(bad, np.clip(np.rint(a.astype(np.float32) / 257.0), 0, 255), k)
    return k.astype(np.uint8), nbad


def node_upsample(levels: np.ndarray, w: int, h: int) -> np.ndarray:
    """The model's uint8 levels (target size) -> the matte at the crop size (w, h) exactly as the old graph returned it
    (node: PIL LANCZOS up; then the 16-bit PNG of the crop decoded by decode_matte)."""
    from PIL import Image
    if levels.shape != (h, w):
        levels = np.asarray(Image.fromarray(np.ascontiguousarray(levels), mode="L").resize((w, h), Image.LANCZOS))
    return _VAL[levels]


def assemble(entries: Sequence[Tuple[np.ndarray, float]], w: int, h: int) -> np.ndarray:
    """One frame's matte from its batches [(levels, crossfade weight), …] in batch order – the arithmetic of the former
    accumulation (acc += m · w; acc / max(Σw, 1e-6))."""
    acc = np.zeros((h, w), np.float32)
    wsum = 0.0
    for lv, wgt in entries:
        acc += node_upsample(lv, w, h) * wgt
        wsum += wgt
    return acc / max(wsum, 1e-6)


class VideoMaMa:
    """Runs VideoMaMa on one crop segment. `client` = ComfyClient (queue_prompt / wait_for_prompt / download_output).
    Three steps, so a stage can overlap them (engine/comfy_io.pipelined): `prepare` (CPU: the frames at the model's
    size), `run_prepared` (the ComfyUI prompts = the GPU), `assemble` (CPU: one frame's matte at the crop size);
    `run` = the three in a row."""

    PREP_WORKERS = 4   # frames resampled at once (PIL releases the GIL; a 6880 px crop is ~570 MB of float32)

    def __init__(self, client: Any, io_dir: Path, settings: Dict[str, Any], models_dir: Optional[Path],
                 progress: Optional[Callable[[str, int, int], None]] = None):
        self.client = client
        self.io = Path(io_dir)
        self.root = str(models_root(models_dir) or "")
        self.progress = progress or (lambda *a: None)
        self.log: List[Dict[str, Any]] = []
        try:
            stats = client.get_system_stats()
        except Exception:
            stats = None
        self.offload = offload_on(settings, stats)
        self.auto_side = settings["max_side"] == "auto"
        from engine import vram_forecast as vf
        card = vf.card_gb(stats)      # None (ComfyUI not answering) = the full defaults
        self.s = resolve_auto(settings, card, vf.others_gb(stats, card) if card and self.auto_side else None, self.offload)

    def _run(self, g: Dict[str, Any]) -> Dict[str, Any]:
        busy = self.client.busy_error()
        if busy:
            raise RuntimeError(busy)
        from engine.gpu_manager import comfy_lease
        with comfy_lease(self.client, "VideoMaMa"):
            sub = self.client.queue_prompt(g)
            if not sub.get("success"):
                raise RuntimeError(f"Comfy odrzucił graf VideoMaMa: {sub.get('error')}")
            res = self.client.wait_for_prompt(sub["prompt_id"], timeout_sec=2 * 3600)
        if not res.get("success"):
            raise RuntimeError(f"VideoMaMa nie powiódł się: {res.get('error')}")
        return res

    def prepare(self, images: Sequence[Any], masks: Sequence[Any], size: Optional[Tuple[int, int]] = None
                ) -> Dict[str, Any]:
        """images: plate-to-mask crops (float32 HxWx3 BGR 0..1), masks: guide masks (HxW 0/1), one per frame – arrays or
        callables returning them (called in the worker threads); `size` = (w, h) of the crops (read from the first
        image when None) -> the node's inputs at the target size (uint8)."""
        from concurrent.futures import ThreadPoolExecutor
        n = len(images)
        get = lambda x: x() if callable(x) else x
        if size is None:
            H, W = get(images[0]).shape[:2]
        else:
            W, H = size
        res = work_side(W, H, self.s["max_side"])
        tw, th = node_target(W, H, res)

        def one(i):
            return node_image_u8(get(images[i]), tw, th), node_mask_u8(get(masks[i]), tw, th)
        with ThreadPoolExecutor(max_workers=max(1, min(self.PREP_WORKERS, n))) as ex:
            pairs = list(ex.map(one, range(n)))
        return {"src": (images, masks), "n": n, "W": W, "H": H, "res": res, "tw": tw, "th": th,
                "img": [p[0] for p in pairs], "msk": [p[1] for p in pairs]}

    def run_prepared(self, tag: str, prep: Dict[str, Any]) -> List[List[Tuple[np.ndarray, float]]]:
        """The ComfyUI prompts (batches crossfaded over the overlap) -> per frame [(model levels uint8, weight), …].
        Resolution auto: out of GPU memory (after the client's own free + retry) -> this segment again at a quarter less,
        and so the next ones."""
        while True:
            if prep["res"] > self.s["max_side"]:      # prepared ahead, before the resolution went down
                prep = self.prepare(*prep["src"], size=(prep["W"], prep["H"]))
            try:
                return self._run_batches(tag, prep)
            except RuntimeError as e:
                lower = max(AUTO_MIN_SIDE, int(prep["res"] * 0.75) // 64 * 64)
                if not self.auto_side or "Brak pamięci GPU" not in str(e) or lower >= prep["res"]:
                    raise
                self.log.append({"oom_at": prep["res"], "side": lower})
                self.progress(f"VideoMaMa: brak pamięci GPU przy {prep['res']} px – liczę w {lower} px", 0, 1)
                self.s["max_side"] = lower

    def _run_batches(self, tag: str, prep: Dict[str, Any]) -> List[List[Tuple[np.ndarray, float]]]:
        import time
        from engine.comfy_io import write_input_exr
        n, res, tw, th = prep["n"], prep["res"], prep["tw"], prep["th"]
        out: List[List[Tuple[np.ndarray, float]]] = [[] for _ in range(n)]
        bl = batches(n, self.s["batch"], self.s["overlap"])
        for bi, (a, b) in enumerate(bl):
            nb = b - a + 1
            job = (self.io / f"vmm_{tag}_{bi:02d}").resolve()   # Comfy reads it: absolute path (other cwd)
            job.mkdir(parents=True, exist_ok=True)
            for i in range(nb):
                write_input_exr(job / f"g_{i:04d}.exr", u8_to_node(prep["img"][a + i])[..., ::-1])
                m = u8_to_node(prep["msk"][a + i])
                write_input_exr(job / f"m_{i:04d}.exr", np.dstack([m, m, m]))
            self.progress(f"VideoMaMa: paczka {bi + 1}/{len(bl)} ({nb} kl., {res} px)", bi, len(bl))
            t0 = time.time()
            # under output/matte_desk/<run id>/: ComfyClient.discard_output deletes each result once downloaded
            # (2026-12-14: output/matte_desk_ltx + _vmm were never cleaned, 2.8 GB); the id also keeps Comfy from
            # replaying a cached identical graph's file names
            prefix = f"matte_desk/vmm_{uuid.uuid4().hex[:8]}/{tag}_{bi:02d}"
            r = self._run(vmm_graph(str(job / "g_####.exr").replace("\\", "/"), str(job / "m_####.exr").replace("\\", "/"),
                                    nb, res, prefix, self.root, self.s["seed"], self.offload))
            files = sorted(r.get("outputs", {}).get("7", {}).get("images", []), key=lambda i: i["filename"])
            if len(files) < nb:
                raise RuntimeError(f"VideoMaMa: paczka {bi + 1} zwróciła {len(files)} klatek z {nb}")
            bad = 0
            for i in range(nb):
                lv, nbad = node_levels(self.client.download_output(files[i]))
                bad += nbad
                if lv.shape != (th, tw):   # a node that answers at another size: back to the target size
                    lv = cv2.resize(lv, (tw, th), interpolation=cv2.INTER_AREA)
                out[a + i].append((lv, crossfade_weight(i, nb, bi == 0, bi == len(bl) - 1, self.s["overlap"])))
            self.log.append({"batch": bi, "frames": [a, b], "side": res, "size": [tw, th], "offload": self.offload,
                             "seconds": round(time.time() - t0, 1), **({"levels_off": bad} if bad else {})})
            shutil.rmtree(job, ignore_errors=True)    # Comfy's input only (a failed batch keeps it for diagnosis)
        return out

    def run(self, tag: str, images: Sequence[np.ndarray], masks: Sequence[np.ndarray]) -> List[np.ndarray]:
        """images: plate-to-mask crops (float32 HxWx3 BGR 0..1), masks: guide masks (HxW 0/1), one per frame ->
        mattes at the crop size, same order (batches crossfaded over the overlap)."""
        prep = self.prepare(images, masks)
        ent = self.run_prepared(tag, prep)
        return [assemble(e, prep["W"], prep["H"]) for e in ent]
