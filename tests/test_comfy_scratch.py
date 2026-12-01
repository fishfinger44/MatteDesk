# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""comfy_io clean-up (engine/comfy_scratch.py, user decision 2026-11-24): temporary ComfyUI inputs go once idle;
entries in use (fresh, or while a job / GPU lease runs) stay; nothing outside a folder named comfy_io is touched;
every heavy job schedules a sweep and opening a project sweeps the left-overs."""
import os
import time

import pytest

from engine import comfy_scratch as cs


def _entry(d, name, age_s, now):
    p = d / name
    (p / "img").mkdir(parents=True)
    f = p / "img" / "f_0000.exr"
    f.write_bytes(b"x" * 1000)
    for q in (f, p / "img", p):
        os.utime(q, (now - age_s, now - age_s))
    return p


def test_sweep_removes_old_keeps_fresh(tmp_path):
    io = tmp_path / "matte_desk" / "comfy_io"
    now = time.time()
    old = _entry(io, "track_aaaa", 3600, now)
    fresh = _entry(io, "track_bbbb", 5, now)
    r = cs.sweep(io, busy=lambda: False, now=now)
    assert r == {"removed": 1, "kept": 1, "freed": 1000}
    assert not old.exists() and fresh.exists()


def test_fresh_file_deep_inside_keeps_the_folder(tmp_path):
    io = tmp_path / "comfy_io"
    now = time.time()
    p = _entry(io, "detect_cccc", 3600, now)
    os.utime(p / "img" / "f_0000.exr", (now, now))       # being written right now
    assert cs.sweep(io, busy=lambda: False, now=now)["removed"] == 0 and p.exists()


def test_busy_stops_the_sweep(tmp_path):
    io = tmp_path / "comfy_io"
    now = time.time()
    a = _entry(io, "ma_s00_final", 3600, now)
    assert cs.sweep(io, busy=lambda: True, now=now)["removed"] == 0 and a.exists()


def test_only_a_comfy_io_folder(tmp_path):
    other = tmp_path / "objects"
    now = time.time()
    p = _entry(other, "core", 3600, now)
    assert cs.sweep(other, busy=lambda: False, now=now)["removed"] == 0 and p.exists()


def test_default_busy_follows_jobs_and_gpu(monkeypatch):
    from engine.gpu_manager import GPU
    from engine.jobs import JOBS
    monkeypatch.setattr(JOBS, "running", lambda: [{"label": "x"}])
    assert cs.default_busy()
    monkeypatch.setattr(JOBS, "running", lambda: [])
    monkeypatch.setattr(GPU, "held", lambda: True)
    assert cs.default_busy()
    monkeypatch.setattr(GPU, "held", lambda: False)
    assert not cs.default_busy()


def test_disabled_in_config_or_env(monkeypatch, tmp_path):
    monkeypatch.setenv("MD_COMFY_IO_CLEANUP", "0")
    assert not cs.enabled()
    cs.schedule(tmp_path / "comfy_io")                   # no timer when disabled
    assert str(tmp_path / "comfy_io") not in cs._timers
    monkeypatch.delenv("MD_COMFY_IO_CLEANUP")
    monkeypatch.setattr("engine.config.load_config", lambda *a, **k: {"comfy_io_cleanup": False})
    assert not cs.enabled()


def test_long_job_and_project_open_trigger_a_sweep():
    src = open(os.path.join(os.path.dirname(cs.__file__), "..", "app.py"), encoding="utf-8").read()
    body = src.split("def long_job(", 1)[1].split("\ndef ", 1)[0]
    assert "_comfy_io_sweep_later()" in body
    act = src.split("def _activate_project(", 1)[1].split("\ndef ", 1)[0]
    assert "_comfy_io_sweep_later(now=True)" in act
