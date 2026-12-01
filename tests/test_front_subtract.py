# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""Front-object subtraction from the core (engine/front_subtract.py).

Bug SD160_170 (2026-11-25): five objects „black spike” detected the same spike; the one with the smallest depth_order
(`kolce`) was subtracted from every other one, whose core became an 8-px outline even in its key frame (`kolec_lot`
F10: key 296k px, core 40k px, IoU 0.10). Contract: a full key => the core of the key frame contains the key (minus
its edge); a front object that claims most of the core is the same object, not an occluder.
"""

import cv2
import numpy as np

from engine.crop import choose_instance, run_crop_engine, save_crops
from engine.front_subtract import subtract_front
from engine.pipeline import ObjectPipeline
from mock_comfy import MockComfyClient, MockOutputs
from synth import display, make_shot, sam3_handlers


def _spike(h=400, w=600, x0=120, x1=480, y0=60, y1=340, thick=26):
    """Black, uniform, elongated spike (diagonal bar) on a bright background – as a mask."""
    m = np.zeros((h, w), np.uint8)
    cv2.line(m, (x0, y0), (x1, y1), 1, thick)
    return m.astype(bool)


def _er(m, px=3):
    return cv2.erode(m.astype(np.uint8), np.ones((2 * px + 1, 2 * px + 1), np.uint8)).astype(bool)


def _fill_ratio(m):
    from scipy import ndimage as nd
    return nd.binary_fill_holes(m).sum() / max(1, m.sum())


def test_duplicate_front_object_does_not_hollow_the_core():
    spike = _spike()
    soft = np.where(spike, 250, 0).astype(np.uint8)
    dup = cv2.dilate(spike.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)   # same spike, a bit wider
    core, soft2, flag = subtract_front(spike, dup, soft, front_name="kolce")
    assert (core | ~_er(spike)).all(), "the key area must stay in the core"
    assert _fill_ratio(core) < 1.05
    assert (soft2[_er(spike)] >= 128).all()
    assert flag and "kolce" in flag


def test_real_occluder_is_still_subtracted():
    spike = _spike()
    occ = np.zeros_like(spike)
    occ[150:260, 250:360] = True                      # a front object over the middle of the spike
    core, _, _ = subtract_front(spike, occ)
    inner = _er(occ, 8)
    assert not (core & inner).any()
    assert (core | ~_er(spike & ~cv2.dilate(occ.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool))).all()


def test_user_key_frame_is_never_cut():
    spike = _spike()
    core, _, _ = subtract_front(spike, spike, user_key=True)
    assert (core == spike).all()


class _Client(MockComfyClient):
    def get_system_stats(self):
        return {"devices": [{"torch_vram_total": 12 * 2 ** 30, "torch_vram_free": 6 * 2 ** 30}]}


def test_core_contains_auto_key_when_a_duplicate_object_is_in_front(tmp_path):
    """Pipeline contract: two objects detect the same tree trunk (an elongated uniform object); the one behind keeps a
    full core in its key frame and in every other frame (before the fix: an 8-px outline)."""
    shot = make_shot(tmp_path, n=8, tree_x=330)
    outs = MockOutputs(tmp_path / "comfy_out")
    client = _Client(handlers=sam3_handlers(outs))
    client.output_root = outs.root
    frames = list(range(shot.first, shot.last + 1))
    pipe = ObjectPipeline(tmp_path / "work" / "matte_desk", shot.plate_pattern, shot.w, shot.h, client,
                          display=display, sam3_ckpt="sam3.st", use_mplate=False, frames=frames)
    start = frames[len(frames) // 2]
    for name, order in (("kolce", 1), ("kolec_lot", 3)):
        pipe.store.create(name, ["tree trunk"], depth_order=order, flags=["rigid"])
        cands = choose_instance(pipe.runner, pipe.loader.frame(start), prompt="tree trunk")
        pipe.store.save_key(name, start, cands[0] > 0.5, author="auto")       # as REST `choose` does
        pipe.store.update(name, tool={"start_frame": start})
        res = run_crop_engine(pipe.runner, pipe.loader.frame, frames, start, cands[0], 1.0, shot.w, shot.h)
        save_crops(pipe.store.dir(name) / "crops.json", res.segments)
        pipe.run_core(name, frames)
    key = cv2.imread(str(pipe.store.dir("kolec_lot") / "keys" / f"k_{start:04d}_mask.png"), 0) > 127
    core = pipe.load_core("kolec_lot", frames)
    assert key.sum() > 1000
    assert (core[start] | ~_er(key)).all(), f"key frame core {core[start].sum()} px vs key {key.sum()} px"
    for f in frames:
        assert _fill_ratio(core[f]) < 1.05, f
        assert core[f].sum() > 0.8 * key.sum(), f
