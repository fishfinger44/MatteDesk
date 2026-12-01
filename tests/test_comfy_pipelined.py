# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""engine/comfy_io.pipelined (2026-11-30): the segment loop of the ComfyUI stages with the next segment's inputs
prepared and the previous one's outputs finished in helper threads while the current prompt runs."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from engine.comfy_io import _STEP_PREFIX, pipelined, progress_prefix


def test_order_overlap_and_context():
    log, lock = [], threading.Lock()
    main = threading.get_ident()

    def rec(*a):
        with lock:
            log.append(a)

    def prepare(i):
        rec("prep", i, threading.get_ident() != main, _STEP_PREFIX.get())
        time.sleep(0.02)
        return i * 10

    def run(i, p):
        assert threading.get_ident() == main and p == i * 10
        rec("run", i)
        time.sleep(0.05)
        return p + 1

    def finish(i, r):
        rec("fin", i, threading.get_ident() != main)
        time.sleep(0.03)
        return (i, r)

    tm = {}
    with progress_prefix("X"):
        out = pipelined([0, 1, 2, 3], prepare, run, finish, timings=tm)
    assert out == [(0, 1), (1, 11), (2, 21), (3, 31)]
    assert [x[1] for x in log if x[0] == "run"] == [0, 1, 2, 3]
    assert all(x[2] and x[3] == "X" for x in log if x[0] == "prep")      # helper thread, caller's context
    assert all(x[2] for x in log if x[0] == "fin")
    # the next item is prepared before the current run ends, and an item is finished while the next one runs
    i_prep1, i_run0_end = log.index(("prep", 1, True, "X")), log.index(("run", 1))
    assert i_prep1 < i_run0_end
    assert set(tm) == {"wait_prepare", "wait_finish"}


def test_without_finish_returns_run_results():
    assert pipelined([1, 2, 3], lambda i: i, lambda i, p: p * 2) == [2, 4, 6]
    assert pipelined([], lambda i: i, lambda i, p: p) == []


@pytest.mark.parametrize("where", ["prepare", "run", "finish"])
def test_error_stops_the_loop_after_the_helpers(where):
    done = []

    def prepare(i):
        if where == "prepare" and i == 2:
            raise ValueError("prep 2")
        return i

    def run(i, p):
        if where == "run" and i == 1:
            raise ValueError("run 1")
        return p

    def finish(i, r):
        if where == "finish" and i == 0:
            raise ValueError("fin 0")
        time.sleep(0.02)
        done.append(i)

    with pytest.raises(ValueError):
        pipelined(list(range(5)), prepare, run, finish)
    n = len(done)
    time.sleep(0.1)
    assert len(done) == n                   # nothing keeps running after the error was raised
    assert max(done, default=-1) <= 2


def test_sam_track_prefetch_same_masks(tmp_path):
    """CorePropagator._track_run prepares the next crop's frames ahead (runner.prepare_frames) – the masks are those of
    the plain run, every crop's frames are prepared once, the prefetched job is the one tracked."""
    from engine.crop import CropSegment
    from engine.segment import CorePropagator

    class Runner:
        def __init__(self, prep):
            self.calls, self.prepared = [], []
            if prep:
                self.prepare_frames = self._prepare

        def _prepare(self, frames):
            fr = [np.asarray(f) for f in frames]
            self.prepared.append(len(fr))
            return {"frames": fr}

        def track(self, frames, init, soft=False, prepared=None):
            fr = prepared["frames"] if prepared else [np.asarray(f) for f in frames]
            self.calls.append((len(fr), prepared is not None))
            out, m = [], init > 0.5
            for f in fr:    # "tracks": the mask moves by the frame's own shift
                m = np.roll(m, int(f[0, 0, 0] * 10), axis=1)
                out.append(m.astype(np.float32))
            return out

    W = H = 64
    segs = [CropSegment("s00", 0, 9, 0, 3, [0, 0, 64, 64], [0, 0, 0, 0], 1.0),
            CropSegment("s01", 7, 19, 3, 3, [0, 0, 64, 64], [0, 0, 0, 0], 1.0),
            CropSegment("s02", 16, 29, 3, 0, [0, 0, 64, 64], [0, 0, 0, 0], 1.0)]
    load = lambda f, seg: np.full((64, 64, 3), (f % 3) / 10.0, np.float32)   # noqa: E731
    init = np.zeros((H, W), np.float32)
    init[20:40, 10:20] = 1
    res = {}
    for prep in (False, True):
        r = Runner(prep)
        cp = CorePropagator(r, segs, W, H, load)
        res[prep] = (cp._track_run(0, 29, init), r)
    plain, pre = res[False][0], res[True][0]
    assert sorted(plain) == sorted(pre) == list(range(30))
    assert all(len(plain[f]) == len(pre[f]) and all(np.array_equal(a, b) for a, b in zip(plain[f], pre[f]))
               for f in plain)
    runner = res[True][1]
    assert [c[1] for c in runner.calls] == [False, True, True]      # the first crop in place, the next ones ahead
    assert runner.prepared == [c[0] for c in runner.calls[1:]]
