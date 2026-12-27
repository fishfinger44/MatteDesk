# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""Deflicker stage 1 on a strongly flickering plate (2026-12-22, SH010 panel 04: R 12.0 % left, the v10 script 4.9 %).

The motion guards (2 % limit on the gain's structure, content check) threw the real correction away there. Places whose
own flicker is above STRONG_FLICKER are computed like the v10 script; everything else stays bit for bit as before."""
import cv2
import numpy as np

import engine.clean as ec
from engine.clean import PlateCleaner
from tests.test_e1c_acceptance import _synthetic_flicker_sequence

OFF = (1e6, 2e6)   # the threshold never reached = the engine before the change


def _run(frames, **kw):
    out, _, rep, _ = PlateCleaner.process_sequence(frames, enable_stage3=False, target_reduction=2.0, **kw)
    return [out[i] for i in range(len(frames))], rep


def _trail(result, clean, masks):
    """Worst imprint of the moving object against the clean scene where it was in the neighbouring frames."""
    worst, n = 0.0, len(result)
    for i in range(n):
        t = np.any(masks[max(0, i - 6):i + 7], axis=0)
        t &= ~cv2.dilate(masks[i].astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        e = np.log((result[i] + 1e-3) / (clean[i] + 1e-3)).mean(axis=2)
        worst = max(worst, float(np.abs(e - cv2.GaussianBlur(e, (0, 0), 8.0))[t].mean()))
    return worst


def test_ordinary_flicker_is_unchanged_bit_for_bit(monkeypatch):
    flick, clean, _ = _synthetic_flicker_sequence(n=9)
    weak = [(c * (np.clip((f + 1e-6) / (c + 1e-6), 0.01, 9.0) ** 0.3)).astype(np.float32) for f, c in zip(flick, clean)]
    new, _ = _run(weak)
    monkeypatch.setattr(ec, "STRONG_FLICKER", OFF)
    old, _ = _run(weak)
    assert all(np.array_equal(a, b) for a, b in zip(new, old))


def test_strong_flicker_is_removed_better_and_leaves_no_more_trail_than_v10(monkeypatch):
    flick, clean, masks = _synthetic_flicker_sequence(n=21)
    strong = [(c * np.clip((f + 1e-6) / (c + 1e-6), 0.01, 9.0) ** 4).astype(np.float32) for f, c in zip(flick, clean)]
    new, rep = _run(strong)
    monkeypatch.setattr(ec, "STRONG_FLICKER", OFF)
    _, rep_old = _run(strong)
    assert rep.flicker_before.mean > 50.0
    assert rep.flicker_after.mean < 0.75 * rep_old.flicker_after.mean, (rep.flicker_after.mean, rep_old.flicker_after.mean)
    assert _trail(new, clean, masks) < 0.008      # measured 0.0075 = the v10 settings on this scene
