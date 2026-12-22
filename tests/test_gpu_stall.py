# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""Jammed-card watchdog (engine/gpu_stall.py, 2026-12-14): SH180 monster – MatAnyone2 filled the 24 GB card and stood
still for 45 min (0 % memory load); the wait now gives up after STALL_S and names a lower scale."""

import types

from engine import gpu_stall, refine

JAM = (0.0, 23600.0, 24564.0)      # memory load %, used MB, total MB – the measured jam
WORK = (35.0, 23600.0, 24564.0)    # full card, but computing
LIGHT = (0.0, 2000.0, 24564.0)     # idle card


def _watch(samples, step=5.0):
    t = {"v": 0.0}
    it = iter(samples)

    def clock():
        return t["v"]
    w = gpu_stall.StallWatch(read=lambda: next(it), clock=clock, stall_s=120.0, every_s=5.0)

    def tick():
        r = w.check()
        t["v"] += step
        return r
    return tick


def test_jam_reported_after_two_minutes():
    tick = _watch([JAM] * 40)
    out = [tick() for _ in range(30)]
    assert out[:24] == [None] * 24 and out[24] and "karta zapchana" in out[24] and "2 min" in out[24]


def test_computing_or_idle_card_is_never_a_jam():
    tick = _watch([WORK, LIGHT] * 40)
    assert all(tick() is None for _ in range(60))
    tick = _watch(([JAM] * 20 + [WORK]) * 4)          # a short jam ends -> the clock starts again
    assert all(tick() is None for _ in range(80))
    tick = _watch([None] * 50)                         # no nvidia-smi
    assert all(tick() is None for _ in range(50))


def test_reads_are_throttled():
    n = {"v": 0}

    def read():
        n["v"] += 1
        return JAM
    w = gpu_stall.StallWatch(read=read, clock=lambda: 0.0, every_s=5.0)
    for _ in range(10):
        w.check()
    assert n["v"] == 1


def test_watching_is_per_block_and_env_off(monkeypatch):
    monkeypatch.setenv("MD_GPU_STALL", "1")
    assert gpu_stall.current() is None
    with gpu_stall.watching() as w:
        assert gpu_stall.current() is w and w is not None
    assert gpu_stall.current() is None
    monkeypatch.setenv("MD_GPU_STALL", "0")
    with gpu_stall.watching() as w:
        assert w is None and gpu_stall.current() is None


def test_wait_loop_gives_up_on_a_jammed_card(monkeypatch):
    """Our prompt runs, the card is jammed -> the prompt is cancelled and the wait fails with kind gpu_stall."""
    import comfy_client
    from engine.jobs import JOBS
    monkeypatch.setenv("MD_GPU_STALL", "1")
    c = comfy_client.ComfyClient.__new__(comfy_client.ComfyClient)
    t = {"v": 0.0}
    c._clock = lambda: t["v"]
    c._sleep = lambda s: t.__setitem__("v", t["v"] + s)
    c.our_prompts = set()
    cancelled = []
    c.cancel_prompt = lambda pid: cancelled.append(pid)
    c._request = lambda path, **k: (200, {})
    c._queue_info = lambda pid, el: (f"Comfy liczy · {el:.0f}s", {"state": "ours", "prompt": pid})
    monkeypatch.setattr(JOBS, "update", lambda **k: None)
    monkeypatch.setattr(JOBS, "cancelled", lambda: False)
    with gpu_stall.watching(lambda: gpu_stall.StallWatch(read=lambda: JAM, clock=c._clock)):
        res = c._wait_loop("p1", 7200, 5.0, None, None)
    assert res["kind"] == "gpu_stall" and cancelled == ["p1"] and t["v"] < 200
    hint = refine.comfy_failure_hint(res["error"], 4128, 0.5)
    assert "ustaw MatAnyone2 scale 0.35 / 0.25" in hint


def test_matanyone_prompt_runs_under_the_watch(monkeypatch):
    monkeypatch.setenv("MD_GPU_STALL", "1")
    seen = []
    fin = object.__new__(refine.Finalizer)

    class Client:
        def busy_error(self):
            return None

        def queue_prompt(self, g):
            return {"success": True, "prompt_id": "p"}

        def wait_for_prompt(self, pid, timeout_sec=0):
            seen.append(gpu_stall.current())
            return {"success": True}
    fin.client = Client()
    import engine.gpu_manager as gm
    import contextlib
    monkeypatch.setattr(gm, "comfy_lease", lambda *a, **k: contextlib.nullcontext())
    fin._run_graph({})
    assert seen and isinstance(seen[0], gpu_stall.StallWatch) and gpu_stall.current() is None
