# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""The band composed in the box it can reach (engine/bandsys.in_band_box, 2026-11-30) = the band on the whole crop,
bit for bit – stage 4 (videomama.compose) and stage 7 (ltx_alpha.finish), with band points, „cały rdzeń”, a soft
base and objects touching the crop edge."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from engine import bandsys
from engine.ltx_alpha import finish, sdf_px
from engine.videomama import compose


def _vmm_whole_crop(base, vmm, reach, inset, feather=0.0, outer_feather=0.0, pts=None, in_unit=0.0):
    """videomama.compose before 2026-11-30 (the whole crop)."""
    b = np.clip(base.astype(np.float32), 0, 1)
    v = np.clip(vmm.astype(np.float32), 0, 1)
    o, i = bandsys.band_widths(b, reach, inset, pts)
    if np.isinf(i).all():
        feather = bandsys.whole_feather(b, feather, pts, in_unit)
    return bandsys.compose(b, v, sdf_px(b), o, i, feather, outer_feather)


def _ltx_whole_crop(alpha, core, s, pts=None):
    """ltx_alpha.finish (combine "band") before 2026-11-30."""
    from engine.ltx_alpha import inset_w
    a = np.clip(alpha.astype(np.float32), 0, 1)
    c = (np.asarray(core) > 0.5).astype(np.float32)
    o, i = bandsys.band_widths(c, s["region_px"], inset_w(s), pts)
    fe = s.get("feather_px", 0.0)
    if s.get("whole_core"):
        fe = bandsys.whole_feather(c, fe, pts, s["core_erode_px"])
    return bandsys.compose(c, a, sdf_px(core), o, i, fe, s["region_soft_px"])


def _scene(side=600, seed=0, touch=False, soft=False):
    """A spider-like base: a body + thin legs (one leaving the crop when `touch`), and a model matte with noise."""
    rs = np.random.RandomState(seed)
    m = np.zeros((side, side), np.uint8)
    cx, cy = side // 2 + 40, side // 2 - 30
    cv2.circle(m, (cx, cy), 38, 1, -1)
    for k in range(8):
        a = k * np.pi / 4 + 0.2
        ex, ey = int(cx + 150 * np.cos(a)), int(cy + 120 * np.sin(a))
        cv2.line(m, (cx, cy), (ex, ey), 1, 2 + k % 3)
    if touch:
        cv2.line(m, (cx, cy), (side - 1, cy + 60), 1, 3)
    base = m.astype(np.float32)
    if soft:
        base = np.clip(cv2.GaussianBlur(base, (0, 0), 1.2) * 1.1, 0, 1)
    model = np.clip(cv2.GaussianBlur(base, (0, 0), 3.0) + rs.normal(0, 0.1, base.shape).astype(np.float32), 0, 1)
    return base, model


PTS = [(372, 270, 30.0, 4.0), (300, 160, 12.0, 1.0), (455, 330, 60.0, 0.0, 35.0)]   # one tilted pair


@pytest.mark.parametrize("touch", [False, True])
@pytest.mark.parametrize("soft", [False, True])
@pytest.mark.parametrize("pts", [None, PTS])
@pytest.mark.parametrize("inset", [2.0, float("inf")])
def test_vmm_compose_box_bit_identical(touch, soft, pts, inset):
    base, model = _scene(touch=touch, soft=soft)
    box = bandsys.band_box(base, 40, inset, 2.0, 8.0, pts, 2.0)
    assert box is not None                                     # the test exercises the box
    a = compose(base, model, 40, inset, 2.0, 8.0, pts, in_unit=2.0)
    b = _vmm_whole_crop(base, model, 40, inset, 2.0, 8.0, pts, in_unit=2.0)
    assert a.dtype == b.dtype == np.float32 and np.array_equal(a, b)


@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize("pts", [None, PTS])
def test_ltx_finish_box_bit_identical(whole, pts):
    from engine.ltx_alpha import ltx_settings
    base, model = _scene(touch=True)
    s = ltx_settings({"ltx": {"combine": "band", "whole_core": whole}})
    assert np.array_equal(finish(model, base, s, pts), _ltx_whole_crop(model, base, s, pts))


def test_box_gives_way_when_no_gain():
    big = np.ones((100, 100), np.float32)
    assert bandsys.band_box(big, 40, 2, 2, 8) is None                 # the base fills the crop
    assert bandsys.band_box(np.zeros((100, 100), np.float32), 40, 2, 2, 8) is None
    base, model = _scene(side=300)
    assert bandsys.band_box(base, 40, 2, 2, 8) is None                # the band reaches most of a small crop
    assert np.array_equal(compose(base, model, 40, 2, 2, 8), _vmm_whole_crop(base, model, 40, 2, 2, 8))
