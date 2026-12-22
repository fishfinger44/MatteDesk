# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""User report 2026-12-21 (SH010, UI answering in 1-7 s): three background batches of the mask 1+2 of ONE object ran
at once after the settings of other objects changed. One batch at a time, a superseded one stops – unless the newer
one stabilises the same input. Plus: the cropped seam union = the full-frame one, bit for bit."""

import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_soft_start import CC_NEW, _prep  # noqa: E402

import engine.corestab as corestab  # noqa: E402
import engine.pipeline as pl  # noqa: E402
from engine.export import seamless_union  # noqa: E402


@pytest.mark.parametrize("same_input", [True, False])
def test_newer_signature_never_runs_beside_the_older(tmp_path, monkeypatch, same_input):
    pipe, frames, _ = _prep(tmp_path / "a", True, CC_NEW)
    import shutil
    shutil.rmtree(pipe._corestab_dir("obj"), ignore_errors=True)
    pipe.work_frames = list(frames)
    version = ["A"]
    monkeypatch.setattr(type(pipe), "_mask12_area_sig", lambda self, n, fr: version[0])
    real_sig = type(pipe)._corestab_sig
    monkeypatch.setattr(type(pipe), "_corestab_sig",
                        lambda self, *a: real_sig(self, *a) + ("" if same_input else version[0]))
    real, gate, started = corestab.stabilize_core, threading.Event(), threading.Event()
    log, live, peak, lock = [], [0], [0], threading.Lock()

    def spy(*a, **k):
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        started.set()
        gate.wait(30)
        try:
            r = real(*a, **k)
            log.append("done")
            return r
        except pl._Mask12Superseded:
            log.append("stopped")
            raise
        finally:
            with lock:
                live[0] -= 1
    monkeypatch.setattr(corestab, "stabilize_core", spy)
    assert pipe.mask12_warm("obj") and started.wait(30)
    version[0] = "B"
    assert pipe.mask12_warm("obj")      # queued, superseded by C before it starts
    version[0] = "C"
    assert pipe.mask12_warm("obj")
    gate.set()
    t0 = time.time()
    while not pipe.mask12_status("obj")["ready"] and time.time() - t0 < 60:
        time.sleep(0.05)
    assert pipe.mask12_status("obj")["ready"]
    assert peak[0] == 1
    assert log == (["done"] if same_input else ["stopped", "done"])


def _old_union(alphas, cores, gaps):
    u = np.max(np.stack([a.astype(np.float32) for a in alphas]), axis=0)
    cs = [c.astype(bool) for c in cores]
    g = max(gaps)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1, 2 * g + 1))
    dist = [cv2.distanceTransform((~c).astype(np.uint8), cv2.DIST_L2, 5) for c in cs]
    contact = np.zeros_like(cs[0])
    for i in range(len(cs)):
        for j in range(i + 1, len(cs)):
            if gaps[i] + gaps[j] > 0:
                contact |= (dist[i] + dist[j]) <= gaps[i] + gaps[j] + 1
    closed = cv2.morphologyEx(np.logical_or.reduce(cs).astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool)
    u[closed & contact] = 1.0
    return u


def test_cropped_seam_union_is_bit_identical():
    rng = np.random.default_rng(3)
    for _ in range(60):
        cores = []
        for _ in range(int(rng.integers(2, 5))):
            c = np.zeros((220, 300), np.uint8)
            for _ in range(int(rng.integers(0, 4))):      # 0 = an empty core
                cv2.ellipse(c, (int(rng.integers(0, 300)), int(rng.integers(0, 220))),
                            (int(rng.integers(2, 50)), int(rng.integers(2, 40))), float(rng.integers(0, 180)), 0, 360, 1, -1)
            cores.append(c > 0)
        alphas = [cv2.GaussianBlur(c.astype(np.float32), (0, 0), 2) for c in cores]
        keep = [a.copy() for a in alphas]
        gaps = [int(rng.integers(0, 21)) for _ in cores]
        got = seamless_union(alphas, cores, gaps=gaps)
        assert np.array_equal(got, _old_union(alphas, cores, gaps) if max(gaps) else np.max(np.stack(alphas), axis=0))
        assert all(np.array_equal(a, b) for a, b in zip(alphas, keep))
