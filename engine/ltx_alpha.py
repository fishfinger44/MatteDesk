# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""engine/ltx_alpha.py - stage "LTX-2.5 Alpha-Gen" (user decision 2026-10-16: its own stage before the export, taken out of
the experiments' edge modes).

LTX-2.5 22B + IC-LoRA Alpha-Gen (Lightricks) turns a plain RGB video into a grey alpha matte. The model takes NO mask
and no prompt – it picks the foreground itself. The masks of the tool (SAM 3.1 core + brush = mask 1+2) steer it the way
dughogan/nuke-alphagen-ofx (MIT) does ("isolate then matte"):
  guide "plain"   – the crop of the plate-to-mask as it is;
  guide "isolate" – the OTHER objects of the project painted out of the crop (fill from the plate around them, solved
                    without the target and the others, so the fill never looks like either of them);
  guide "steer"   – isolate + everything outside the (grown) object defocused – for objects that are not the
                    foreground of the crop (the model mattes the sharp, near thing).
The grey matte comes back as 16-bit PNG (SaveImageAdvanced, downloaded over /view – also works with a remote Comfy),
is put over the mask 1+2 through the one band of every stage (`combine: band`, engine/bandsys.py – `region_px` outside /
`core_erode_px` inside the edge, feathers `feather_px` / `region_soft_px`, band points), or kept as the model made it
(`combine: raw` – the model alone decides what it cuts out). User decision 2026-10-24: the former modes „region” and
„+ wnętrze” (max_core) are gone, objects that had them read „pas”.

Graph = the OFX `addAlphaGen` recipe on core nodes (Comfy >= 0.39): UNETLoader (distilled int8) -> LoraLoaderModelOnly
(Alpha-Gen 1.0) -> GetICLoRAParameters; CLIPLoader ltxv, prompt "" / negative " "; LTXVConditioning 24 fps;
EmptyLTXVLatentVideo; LTXVAddGuide (the guide frames, frame_idx 0, strength 1); empty audio latent; CFGGuider cfg 1;
euler_ancestral with the 8 distilled sigmas; LTXVCropGuides; VAEDecodeTiled. Batches of 8k+1 frames (<= 145, model
card), crossfaded over the overlap; the guide scaled down only (long side <= max_side, short <= 1088 – model limit
1920 x 1088) and mirror-padded to multiples of 32.
Measured on SH050 (RTX 4090 24 GB, 128 GB RAM, Comfy 0.40, int8 transformer + int8 Gemma, 2026-10-16): 97 frames x
1280 x 736 in one batch = 1.14 s / frame, 22.5 GB VRAM peak (dynamic loading), ~33 GB RAM; first batch +~45 s (load).
Quality (local_results/ltx_alpha/RAPORT.md): best on real hair / motion blur / defocus with a clear foreground (CLIP2_A,
CLIP3_A – finer strands than MatAnyone2, less flicker); on SH010 (puppet in front of a textured set) plain picks the whole
set – "steer" is needed and the edge stays soft; "isolate" fails for occluders lying ON the target.
"""

from __future__ import annotations

import hashlib
import shutil
import json
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import re

import cv2
import numpy as np

# model files (Lightricks/LTX-2.5 and Lightricks/LTX-2.5-22b-IC-LoRA-Alpha-Gen, both gated on Hugging Face: the user
# accepts the LTX-2.x Community License with their account; the Doctor downloads with their HF login)
LTX_MODELS = {      # small files first (an interrupted install still leaves the quick ones)
    "lora": ("loras", "ltx-2.5-22b-ic-lora-alpha-gen-0.9.safetensors", "Lightricks/LTX-2.5-22b-IC-LoRA-Alpha-Gen", 1.31),
    "video_vae": ("vae", "ltx-2.5-video-vae-bf16.safetensors", "Lightricks/LTX-2.5", 1.47),
    "audio_vae": ("vae", "ltx-2.5-audio-vae-bf16.safetensors", "Lightricks/LTX-2.5", 0.36),
    "text_encoder": ("text_encoders", "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors", "Lightricks/LTX-2.5", 15.4),
    "unet": ("diffusion_models", "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors", "Lightricks/LTX-2.5", 21.5),
}
# path of a file inside its HF repo (the base repo keeps the files in folders named like Comfy's)
HF_PATH = {"unet": "diffusion_models/", "text_encoder": "text_encoders/", "video_vae": "vae/", "audio_vae": "vae/", "lora": ""}
LTX_NODES = ("UNETLoader", "LoraLoaderModelOnly", "GetICLoRAParameters", "CLIPLoader", "LTXVConditioning",
             "EmptyLTXVLatentVideo", "LTXVAddGuide", "LTXVEmptyLatentAudio", "LTXVConcatAVLatent", "CFGGuider",
             "ManualSigmas", "SamplerCustomAdvanced", "LTXVSeparateAVLatent", "LTXVCropGuides", "VAEDecodeTiled",
             "SaveImageAdvanced", "PlateLoadEXR")
# the empty prompt encoded once (2026-11-06): Gemma runs on the first batch, the pair ("" / " ") is saved by our
# PlateMatte node next to the models, later graphs load it instead of CLIPLoader + CLIPTextEncode
COND_DIR = "ltx_conditioning"
COND_NODES = ("ConditioningPairSave", "ConditioningPairLoad")
SIGMAS = "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"
GUIDES = ("plain", "isolate", "steer")
COMBINES = ("band", "raw")   # band = the one band of every stage (engine/bandsys.py); raw = no band (user decision 2026-10-24)
LEGACY_COMBINES = ("region", "max_core")   # read as "band" (2026-10-24)
# which mask limits / guides LTX (user request 2026-10-16): the mask 1+2 (default), or the result of stage 3 / 4 (> 0.5)
MASK_SOURCES = ("core", "matanyone", "vitmatte")
LTX_DEFAULTS: Dict[str, Any] = {
    "guide": "plain",         # plain | isolate | steer (isolate fails for occluders ON the target: the painted blob is matted as foreground – CLIP2_A 2026-10-16)
    "max_side": 1280,         # long side of the LTX input (<= 1920, short side <= 1088); scaled DOWN only, then padded to %32
    "max_frames": 97,         # batch length (8k+1, <= 145 – model card); 97 x 1280x736 = 22.5 GB VRAM peak on a 4090 (dynamic loading)
    "overlap": 16,            # batch overlap, linear crossfade (8 left a visible seam, CLIP2_A 2026-10-16)
    "seed": 1234,
    "region_px": 40,          # the band outside the mask 1+2 edge – engine/bandsys.BAND_DEFAULTS (set below)
    "region_soft_px": 8,      # the outer feather (from the outer band edge inwards) – BAND_DEFAULTS
    "combine": "band",        # band (the one band of every stage) | raw (the model's matte as it is)
    "core_erode_px": 2,       # the band inside the edge – BAND_DEFAULTS
    "mask_source": "core",    # core = mask 1+2 | matanyone = stage 3 result | vitmatte = stage 4 result (alpha > 0.5)
    # combine "band" (one band system, user decision 2026-10-22): the band region_px outside .. core_erode_px inside the
    # mask edge; the matte blends into the core over feather_px from the inner edge and region_soft_px from the outer
    # one; band points shape it (the sliders' reference band_ref_out / _in)
    "feather_px": 8.0,        # the inset feather – BAND_DEFAULTS
    "band_points": [],
    "band_ref_out": None,
    "band_ref_in": None,
}
from engine.bandsys import BAND_DEFAULTS as _BD  # noqa: E402
LTX_DEFAULTS.update(region_px=_BD["out_px"], core_erode_px=int(_BD["in_px"]), feather_px=_BD["inset_feather_px"],
                    region_soft_px=_BD["outer_feather_px"])
SETTING_KEYS = tuple(LTX_DEFAULTS)
BAND_KEYS = ("feather_px", "band_points", "band_ref_out", "band_ref_in")   # in the signature only in the band mode


def ltx_settings(obj: Optional[Dict[str, Any]] = None, defaults: Optional[Dict[str, Any]] = None,
                 overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """LTX_DEFAULTS <- defaults.json "ltx" <- object field `ltx` (only known keys, validated). The band: `s["band"]` =
    engine/objband.band_for(obj, "ltx", own=the validated stage fields, overrides) – the shared object band unless the
    stage is detached, `active` only in the band mode („surowy” = no band); the legacy keys region_px / core_erode_px /
    feather_px / region_soft_px / band_points / band_ref_* / band_owner are its thin mapping for old readers.
    `overrides` = palette values not saved yet (canonical or legacy names)."""
    s = dict(LTX_DEFAULTS)
    for src in (defaults or {}, (obj or {}).get("ltx") or {}):
        s.update({k: v for k, v in src.items() if k in LTX_DEFAULTS and v is not None})
    s["guide"] = s["guide"] if s["guide"] in GUIDES else "plain"
    s["combine"] = s["combine"] if s["combine"] in COMBINES else "band"
    ms = str(s["mask_source"])
    # a stage name, or a version of stage Eksperymenty ("v###", 2026-10-16 – origin kept in run.json)
    s["mask_source"] = ms if (ms in MASK_SOURCES or re.fullmatch(r"v\d{3,}", ms)) else "core"
    s["max_side"] = int(min(1920, max(256, int(s["max_side"]) // 32 * 32)))   # long side; short side <= 1088 (work_size)
    s["max_frames"] = int(min(145, max(9, (int(s["max_frames"]) - 1) // 8 * 8 + 1)))
    s["overlap"] = int(max(0, min(int(s["overlap"]), s["max_frames"] // 2)))
    for k in ("seed", "core_erode_px"):
        s[k] = int(s[k])
    for k in ("region_px", "region_soft_px"):
        s[k] = float(s[k])
    s["feather_px"] = float(min(200.0, max(0.0, float(s.get("feather_px") or 0.0))))
    from engine.objband import band_for   # the one band settings model (2026-10-24)
    b = band_for(obj, "ltx", own=s, overrides=overrides)
    b.active = s["combine"] == "band"
    s.update(b.legacy())
    s["band"] = b
    return s


def object_settings(obj: Optional[Dict[str, Any]] = None, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """ltx_settings with defaults.json "ltx" (the project-wide defaults) under the object's own `ltx`."""
    try:
        d = json.loads((Path(__file__).resolve().parent.parent / "defaults.json").read_text(encoding="utf-8")).get("ltx")
    except (OSError, ValueError):
        d = None
    return ltx_settings(obj, d or {}, overrides)


def settings_sig(s: Dict[str, Any]) -> str:
    d = {k: s.get(k) for k in SETTING_KEYS if k not in BAND_KEYS or s.get("combine") == "band"}
    if d.get("mask_source", "core") == "core":   # the default: absent from the signature (older runs stay current)
        d.pop("mask_source", None)
    if s.get("whole_core") and s.get("combine") == "band":   # „cały rdzeń” – only when on
        d["whole_core"] = True
    return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def inset_w(s: Dict[str, Any]) -> float:
    """The inset width of the band geometry: inf with „Wcięcie: cały rdzeń” (engine/bandsys `whole`), else core_erode_px."""
    return float("inf") if s.get("whole_core") else s["core_erode_px"]


def band_u8(mask: np.ndarray, s: Dict[str, Any], pts=None) -> np.ndarray:
    """Band preview of the LTX-2.5 palette: 128 = the band (the LTX-2.5 matte), 255 = the core inside it (forced 1);
    raw = the whole frame 128 (no band)."""
    if s["combine"] == "raw":
        return np.full(mask.shape, 128, np.uint8)
    from engine.bandsys import band_area, band_widths
    d = sdf_px(mask)
    o, i = band_widths(mask, s["region_px"], inset_w(s), pts)
    out = np.zeros(mask.shape, np.uint8)
    out[band_area(d, o, i)] = 128
    out[d > np.asarray(i, np.float32)] = 255
    return out


def models_status(models_dir: Optional[Path]) -> List[Dict[str, Any]]:
    """Every LTX-2.5 model file: {key, folder, file, repo, gb, present, needed}. The text encoder (Gemma) is not needed
    once the empty prompt it encodes is saved (cond_file, 2026-11-06: the file = Gemma bit for bit on CLIP2_A)."""
    cf = cond_file(models_dir)
    have_cond = bool(cf and cf.exists())
    out = []
    for key, (folder, fn, repo, gb) in LTX_MODELS.items():
        p = Path(models_dir) / folder / fn if models_dir else None
        out.append({"key": key, "folder": folder, "file": fn, "repo": repo, "gb": gb,
                    "present": bool(p and p.exists() and p.stat().st_size > 0.9 * gb * 1e9),
                    "needed": not (key == "text_encoder" and have_cond)})
    return out


def missing_models(models_dir: Optional[Path]) -> List[Dict[str, Any]]:
    """The model files the stage still needs and does not have."""
    return [m for m in models_status(models_dir) if m["needed"] and not m["present"]]


def missing_nodes(object_info: Optional[Dict[str, Any]]) -> List[str]:
    return [n for n in LTX_NODES if not object_info or n not in object_info]


def cond_file(models_dir: Optional[Path], text_encoder: Optional[str] = None) -> Optional[Path]:
    """Where the empty-prompt conditioning of this text encoder lives (one file per encoder: another Gemma = another
    file, never a stale one)."""
    if not models_dir:
        return None
    te = text_encoder or LTX_MODELS["text_encoder"][1]
    return Path(models_dir) / COND_DIR / f"{Path(te).stem}.empty_prompt.safetensors"


# ----------------------------------------------------------------------------- batching
def batch_length(n: int) -> int:
    """Frames LTX-2.5 gets for a batch of n: the next 8k+1 (the last frame repeated)."""
    return max(9, ((max(1, n) - 1 + 7) // 8) * 8 + 1)


def batches(n: int, max_len: int = 49, overlap: int = 8) -> List[Tuple[int, int]]:
    """Index ranges [a, b] covering 0..n-1, each <= max_len frames, consecutive ones overlapping by `overlap`.
    Lengths need not be 8k+1 – `batch_length` pads each to it."""
    if n <= 0:
        return []
    if n <= max_len:
        return [(0, n - 1)]
    k = -(-(n - overlap) // (max_len - overlap))           # batches needed
    total = n + (k - 1) * overlap                          # even lengths (differ by <= 1, no short tail batch)
    out, a = [], 0
    for i in range(k):
        ln = total // k + (1 if i < total % k else 0)
        out.append((a, a + ln - 1))
        a += ln - overlap
    return out


def crossfade_weight(i: int, n: int, first: bool, last: bool, overlap: int) -> float:
    """Weight of frame i of an n-frame batch: linear ramp over `overlap` frames at a batch end that meets another
    batch (never at the shot's own ends)."""
    if overlap <= 0:
        return 1.0
    w = 1.0
    if not first:
        w = min(w, (i + 1) / (overlap + 1))
    if not last:
        w = min(w, (n - i) / (overlap + 1))
    return max(w, 1e-3)


def work_size(w: int, h: int, max_side: int = 1024) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """((sw, sh), (pw, ph)): the guide scaled DOWN only (long side <= max_side, short side <= 1088 – model limit
    1920 x 1088), then padded (mirror, model card: padding, not stretching) up to multiples of 32."""
    sc = min(1.0, float(max_side) / max(w, h), 1088.0 / min(w, h))
    sw, sh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
    return (sw, sh), (-(-sw // 32) * 32, -(-sh // 32) * 32)


# ----------------------------------------------------------------------------- guide (isolate / steer)
def _grow(m: np.ndarray, px: int) -> np.ndarray:
    m = m.astype(np.float32)
    if px <= 0:
        return m
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(m, k)


def _blur(img: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(img, (0, 0), sigma) if sigma > 0 else img


def isolate_guide(img: np.ndarray, sel: np.ndarray, others: Optional[np.ndarray], steer: bool = False) -> np.ndarray:
    """numpy port of the OFX `isolatedGuide`: the other objects (grown a little, never over the target) painted with a
    fill solved at 1/4 resolution from the plate with the target AND the others removed; `steer` also defocuses
    everything outside the grown target. img: float32 HxWx3 0..1; sel / others: masks HxW (0..1)."""
    H, W = img.shape[:2]
    sel = np.clip(sel.astype(np.float32), 0, 1)
    oth = np.zeros_like(sel) if others is None else np.clip(others.astype(np.float32), 0, 1)
    paint = np.clip(_grow(oth, max(2, W // 320)) * (1 - sel), 0, 1)
    if paint.max() <= 0 and not steer:
        return img.astype(np.float32)
    k = 4
    w, h = max(1, W // k), max(1, H // k)
    small = cv2.resize(img.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    paint_s = cv2.resize(_grow(paint, 2), (w, h), interpolation=cv2.INTER_AREA)
    sel_s = cv2.resize(_grow(sel, 2), (w, h), interpolation=cv2.INTER_AREA)
    unknown = ((paint_s > 0.02) | (sel_s > 0.02)).astype(np.uint8) * 255
    if unknown.all():
        fill = np.repeat(small.reshape(-1, 3).mean(0)[None, None], h, 0).repeat(w, 1).astype(np.float32)
    else:
        src = np.clip(small * 65535.0, 0, 65535).astype(np.uint16)
        # cv2.inpaint takes 8-bit 3-channel only: inpaint each channel as 16-bit 1-channel (Telea accepts CV_16UC1)
        fill = np.dstack([cv2.inpaint(src[..., c], unknown, 5, cv2.INPAINT_TELEA) for c in range(3)]).astype(np.float32) / 65535.0
    fill = _blur(fill, 1.5)
    up = lambda a: cv2.resize(a, (W, H), interpolation=cv2.INTER_LINEAR)
    hm = (_blur(paint, 1.0) * (1 - sel))[..., None]
    out = img.astype(np.float32) * (1 - hm) + up(fill) * hm
    if steer:
        base = np.where((paint_s > 0.02)[..., None], fill, small)
        sel_g = cv2.resize(_grow(sel, 6), (w, h), interpolation=cv2.INTER_AREA)
        den = 1.0 - np.minimum(1.0, sel_g * 2.0)
        num = _blur(base * den[..., None], 10.0)
        den_b = _blur(den, 10.0)
        defocus = np.where(den_b[..., None] > 1e-3, num / np.maximum(den_b[..., None], 1e-3), base)
        om = (1.0 - _blur(_grow(sel, 10), 4.0))[..., None]
        out = out * (1 - om) + up(defocus.astype(np.float32)) * om
    return np.clip(out, 0, 1).astype(np.float32)


# ----------------------------------------------------------------------------- result -> object alpha
def sdf_px(core: np.ndarray) -> np.ndarray:
    """Signed distance (px), > 0 inside the mask."""
    m = (core > 0.5).astype(np.uint8)
    inside = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    outside = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    return (inside - outside).astype(np.float32)


def finish(alpha: np.ndarray, core: np.ndarray, s: Dict[str, Any], pts=None) -> np.ndarray:
    """LTX-2.5 matte (crop) -> the object's alpha: `band` = the one band of every stage (engine/bandsys.py; band points
    (x, y, out, in) in the crop's pixels shape it); `raw` = untouched (the model decides)."""
    a = np.clip(alpha.astype(np.float32), 0, 1)
    if s["combine"] == "raw":
        return a
    from engine.bandsys import band_widths, compose, in_band_box
    c = (np.asarray(core) > 0.5).astype(np.float32)

    def one(box, p):   # the box the band can reach (engine/bandsys.in_band_box – the same values as the whole crop)
        cc = c[box]
        o, i = band_widths(cc, s["region_px"], inset_w(s), p)
        fe = s.get("feather_px", 0.0)
        if s.get("whole_core"):   # „cały rdzeń”: the points' inner whiskers shape the feather
            from engine.bandsys import whole_feather
            fe = whole_feather(cc, fe, p, s["core_erode_px"])
        return compose(cc, a[box], sdf_px(cc), o, i, fe, s["region_soft_px"])
    return in_band_box(c, one, s["region_px"], inset_w(s), s.get("feather_px", 0.0), s["region_soft_px"], pts,
                       s["core_erode_px"] if s.get("whole_core") else 0.0)


# ----------------------------------------------------------------------------- Comfy graph
def alphagen_graph(load_pattern: str, n_frames: int, side_w: int, side_h: int, out_prefix: str, seed: int = 1234,
                   models: Optional[Dict[str, str]] = None, cond_load: Optional[str] = None,
                   cond_save: Optional[str] = None) -> Dict[str, Any]:
    """API graph: PlateLoadEXR (guide frames 0..n-1, display 0..1) -> Alpha-Gen (OFX recipe) -> 16-bit PNG.
    cond_load = the saved empty-prompt pair replaces CLIPLoader + both CLIPTextEncode (no Gemma); cond_save = Gemma
    encodes as usual and the pair is also written to that file."""
    m = {k: v[1] for k, v in LTX_MODELS.items()}
    m.update(models or {})
    L = lambda nid, slot=0: [str(nid), slot]
    g: Dict[str, Any] = {
        "2": {"class_type": "PlateLoadEXR", "inputs": {"path_pattern": load_pattern, "first_frame": 0,
                                                        "last_frame": n_frames - 1, "crop_x": 0, "crop_y": 0,
                                                        "crop_w": 0, "crop_h": 0}},
        "30": {"class_type": "UNETLoader", "inputs": {"unet_name": m["unet"], "weight_dtype": "default"}},
        "31": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": L(30), "lora_name": m["lora"], "strength_model": 1.0}},
        "51": {"class_type": "GetICLoRAParameters", "inputs": {"iclora_model": L(31)}},
        "32": {"class_type": "CLIPLoader", "inputs": {"clip_name": m["text_encoder"], "type": "ltxv", "device": "default"}},
        "33": {"class_type": "VAELoader", "inputs": {"vae_name": m["video_vae"]}},
        "34": {"class_type": "VAELoader", "inputs": {"vae_name": m["audio_vae"]}},
        "35": {"class_type": "CLIPTextEncode", "inputs": {"clip": L(32), "text": ""}},
        "36": {"class_type": "CLIPTextEncode", "inputs": {"clip": L(32), "text": " "}},   # "" negative crashes the tokenizer
        "37": {"class_type": "LTXVConditioning", "inputs": {"positive": L(35), "negative": L(36), "frame_rate": 24.0}},
        "38": {"class_type": "EmptyLTXVLatentVideo", "inputs": {"width": int(side_w), "height": int(side_h),
                                                                "length": int(n_frames), "batch_size": 1}},
        "39": {"class_type": "LTXVAddGuide", "inputs": {"positive": L(37, 0), "negative": L(37, 1), "vae": L(33),
                                                        "latent": L(38), "image": L(2, 0), "frame_idx": 0, "strength": 1.0,
                                                        "iclora_parameters": L(51)}},
        "40": {"class_type": "LTXVEmptyLatentAudio", "inputs": {"frames_number": int(n_frames), "frame_rate": 24,
                                                                "batch_size": 1, "audio_vae": L(34)}},
        "41": {"class_type": "LTXVConcatAVLatent", "inputs": {"video_latent": L(39, 2), "audio_latent": L(40)}},
        "42": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
        "43": {"class_type": "CFGGuider", "inputs": {"model": L(31), "positive": L(39, 0), "negative": L(39, 1), "cfg": 1.0}},
        "44": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler_ancestral"}},
        "45": {"class_type": "ManualSigmas", "inputs": {"sigmas": SIGMAS}},
        "46": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": L(42), "guider": L(43), "sampler": L(44),
                                                                 "sigmas": L(45), "latent_image": L(41)}},
        "47": {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": L(46)}},
        "48": {"class_type": "LTXVCropGuides", "inputs": {"positive": L(39, 0), "negative": L(39, 1), "latent": L(47, 0)}},
        "49": {"class_type": "VAEDecodeTiled", "inputs": {"samples": L(48, 2), "vae": L(33), "tile_size": 768,
                                                          "overlap": 128, "temporal_size": 128, "temporal_overlap": 16}},
        "50": {"class_type": "SaveImageAdvanced", "inputs": {"images": L(49), "filename_prefix": out_prefix,
                                                             "format": "png", "format.bit_depth": "16-bit",
                                                             "format.input_color_space": "sRGB"}},
    }
    if cond_load:
        for nid in ("32", "35", "36"):
            del g[nid]
        g["52"] = {"class_type": "ConditioningPairLoad", "inputs": {"path": cond_load}}
        g["37"]["inputs"].update(positive=L(52, 0), negative=L(52, 1))
    elif cond_save:
        g["52"] = {"class_type": "ConditioningPairSave", "inputs": {"positive": L(35), "negative": L(36), "path": cond_save}}
    return g


def decode_matte(png_bytes: bytes) -> np.ndarray:
    """16-bit (or 8-bit) grey / RGB PNG -> float32 0..1 (mean of the channels: the model's matte is grey)."""
    a = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise ValueError("LTX-2.5: nieczytelny PNG wyniku")
    scale = 65535.0 if a.dtype == np.uint16 else 255.0
    a = a.astype(np.float32) / scale
    if a.ndim == 3:
        a = a[..., :3].mean(axis=2)
    return a


class AlphaGen:
    """Runs Alpha-Gen on one crop segment. `client` = ComfyClient (queue_prompt / wait_for_prompt / download_output).
    cond_path = the empty-prompt conditioning file (cond_file): loaded when it exists, otherwise Gemma encodes and the
    first batch writes it; None = Gemma on every batch (the graph before 2026-11-06)."""

    def __init__(self, client: Any, io_dir: Path, settings: Dict[str, Any], models: Optional[Dict[str, str]] = None,
                 progress: Optional[Callable[[str, int, int], None]] = None, cancelled: Optional[Callable[[], bool]] = None,
                 cond_path: Optional[Path] = None):
        self.client = client
        self.io = Path(io_dir)
        self.s = settings
        self.models = models
        self.cond_path = Path(cond_path).resolve() if cond_path else None
        self.progress = progress or (lambda *a: None)
        self.log: List[Dict[str, Any]] = []

    def _run(self, g: Dict[str, Any]) -> Dict[str, Any]:
        busy = self.client.busy_error()
        if busy:
            raise RuntimeError(busy)
        from engine.gpu_manager import comfy_lease
        with comfy_lease(self.client, "LTX-2.5 Alpha-Gen"):
            sub = self.client.queue_prompt(g)
            if not sub.get("success"):
                raise RuntimeError(f"Comfy odrzucił graf LTX-2.5 Alpha-Gen: {sub.get('error')}")
            res = self.client.wait_for_prompt(sub["prompt_id"], timeout_sec=4 * 3600)
        if not res.get("success"):
            raise RuntimeError(f"LTX-2.5 Alpha-Gen nie powiódł się: {res.get('error')}")
        return res

    PREP_WORKERS = 4   # guides resized at once (cv2 releases the GIL; a 6880 px crop is ~570 MB of float32)

    def prepare(self, guides: Sequence[Any], size: Optional[Tuple[int, int]] = None) -> Dict[str, Any]:
        """guides: display crops (float32 HxWx3 BGR 0..1) or callables returning them (called in the worker threads);
        `size` = (w, h) of the crops (read from the first one when None) -> each guide at the model's size (scaled DOWN,
        mirror-padded to multiples of 32) – the work `run` did per batch, once per frame (2026-11-30: one segment is
        prepared while ComfyUI computes the previous one, engine/comfy_io.pipelined)."""
        from concurrent.futures import ThreadPoolExecutor
        get = lambda x: x() if callable(x) else x   # noqa: E731
        if size is None:
            H, W = get(guides[0]).shape[:2]
        else:
            W, H = size
        (sw, sh), (side_w, side_h) = work_size(W, H, self.s["max_side"])

        def one(g):
            img = get(g)
            if (sw, sh) != (W, H):
                img = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
            return np.ascontiguousarray(cv2.copyMakeBorder(img, 0, side_h - sh, 0, side_w - sw, cv2.BORDER_REFLECT_101),
                                        np.float32)
        with ThreadPoolExecutor(max_workers=max(1, min(self.PREP_WORKERS, len(guides)))) as ex:
            imgs = list(ex.map(one, guides))
        return {"n": len(guides), "W": W, "H": H, "sw": sw, "sh": sh, "side_w": side_w, "side_h": side_h, "img": imgs}

    @staticmethod
    def assemble(entries: Sequence[Tuple[np.ndarray, float]], out_size: Tuple[int, int]) -> np.ndarray:
        """One frame's matte at `out_size` (w, h) from its batches [(matte at the model's size, weight), …] in batch
        order – the arithmetic `run` always used (resize, acc += m · w, acc / max(Σw, 1e-6))."""
        acc = np.zeros((out_size[1], out_size[0]), np.float32)
        wsum = 0.0
        for m, wgt in entries:
            acc += cv2.resize(m, out_size, interpolation=cv2.INTER_LINEAR) * wgt
            wsum += wgt
        return acc / max(wsum, 1e-6)

    def run(self, tag: str, guides: Sequence[np.ndarray], out_size: Tuple[int, int]) -> List[np.ndarray]:
        """guides: display crops (float32 HxWx3 BGR 0..1, one per frame) -> mattes at `out_size` (w, h), same order."""
        ent = self.run_prepared(tag, self.prepare(guides))
        return [self.assemble(e, out_size) for e in ent]

    def run_prepared(self, tag: str, prep: Dict[str, Any]) -> List[List[Tuple[np.ndarray, float]]]:
        """The ComfyUI prompts (batches crossfaded over the overlap) -> per frame [(matte at the model's size without the
        padding, weight), …]."""
        import time
        from engine.comfy_io import write_input_exr
        n, sw, sh, side_w, side_h = prep["n"], prep["sw"], prep["sh"], prep["side_w"], prep["side_h"]
        out: List[List[Tuple[np.ndarray, float]]] = [[] for _ in range(n)]
        bl = batches(n, self.s["max_frames"], self.s["overlap"])
        for bi, (a, b) in enumerate(bl):
            nb = b - a + 1
            length = batch_length(nb)
            job = (self.io / f"ltx_{tag}_{bi:02d}").resolve()   # Comfy reads it: absolute path (other cwd)
            job.mkdir(parents=True, exist_ok=True)
            for i in range(length):
                write_input_exr(job / f"g_{i:04d}.exr", prep["img"][a + min(i, nb - 1)])
            self.progress(f"LTX-2.5: paczka {bi + 1}/{len(bl)} ({nb} kl., {side_w}×{side_h})", bi, len(bl))
            t0 = time.time()
            # under output/matte_desk/<run id>/: ComfyClient.discard_output deletes each result once downloaded
            # (2026-12-14: output/matte_desk_ltx + _vmm were never cleaned, 2.8 GB); the id also keeps Comfy from
            # replaying a cached identical graph's file names
            prefix = f"matte_desk/ltx_{uuid.uuid4().hex[:8]}/{tag}_{bi:02d}"
            cond = self.cond_path.as_posix() if self.cond_path else None
            have = bool(cond) and self.cond_path.exists()
            res = self._run(alphagen_graph(str(job / "g_####.exr").replace("\\", "/"), length, side_w, side_h,
                                           prefix, self.s["seed"], self.models,
                                           cond_load=cond if have else None, cond_save=cond if cond and not have else None))
            files = sorted(res.get("outputs", {}).get("50", {}).get("images", []), key=lambda i: i["filename"])
            if len(files) < nb:
                raise RuntimeError(f"LTX-2.5: paczka {bi + 1} zwróciła {len(files)} klatek z {nb}")
            self.log.append({"batch": bi, "frames": [a, b], "length": length, "side": [side_w, side_h],
                             "seconds": round(time.time() - t0, 1),
                             "prompt": "file" if have else ("gemma+save" if cond else "gemma")})
            for i in range(nb):
                m = decode_matte(self.client.download_output(files[i]))[:sh, :sw]   # padding off
                out[a + i].append((np.ascontiguousarray(m), crossfade_weight(i, nb, bi == 0, bi == len(bl) - 1,
                                                                             self.s["overlap"])))
            # the batch's guide EXRs (up to ~1 GB at 97 x 1280 x 736 float32) are only Comfy's input: removed after a
            # successful batch (a failed one keeps them for diagnosis)
            shutil.rmtree(job, ignore_errors=True)
        return out
