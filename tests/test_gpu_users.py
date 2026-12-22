# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""Other programs on the GPU (user request 2026-12-14, engine/gpu_users.py): LTX-2.5 took 3 h instead of 2 min next to
test processes computing on CUDA. The job that takes the GPU lists them from the start; the Doctor shows them too."""
import json
import threading
import types
from pathlib import Path

from fastapi.testclient import TestClient

import doctor
from engine import gpu_users as gu
from engine.gpu_manager import GpuManager
from engine.jobs import Jobs

ROOT = Path(__file__).resolve().parents[1]

PROCS = [
    {"pid": 10, "name": "python", "gb": 4.7, "compute": 90.0},     # our ComfyUI
    {"pid": 11, "name": "python", "gb": 1.3, "compute": 40.0},     # a test run on CUDA
    {"pid": 12, "name": "Nuke", "gb": 2.1, "compute": 0.0},
    {"pid": 13, "name": "dwm", "gb": 1.8, "compute": 0.0},         # desktop compositor
    {"pid": 14, "name": "chrome", "gb": 0.5, "compute": 0.0},      # browser below BROWSER_GB
    {"pid": 15, "name": "msedge", "gb": 2.4, "compute": 0.0},      # browser with a lot of textures
    {"pid": 16, "name": "notepad", "gb": 0.1, "compute": 0.0},
    {"pid": 17, "name": "blender", "gb": 0.2, "compute": 30.0},    # little memory, but computing
]


def test_only_other_programs_worth_closing_are_listed():
    f = gu.foreign(PROCS, own={10})
    assert [p["pid"] for p in f] == [15, 12, 11, 17]
    assert "dwm" not in gu.describe(f)


def test_description_names_memory_and_compute():
    t = gu.describe([{"name": "Nuke", "gb": 2.1, "compute": 0.0}, {"name": "python (pytest)", "gb": 1.3, "compute": 40.0}])
    assert t == "Nuke 2,1 GB, python (pytest) 1,3 GB (liczy 40 %)"


def test_reader_parses_the_counter_json_and_handles_missing_counters():
    out = types.SimpleNamespace(stdout=json.dumps([{"pid": 5, "name": "Nuke", "bytes": 2 * 2 ** 30, "compute": 3.0}]))
    assert gu.read_processes(run=lambda *a, **k: out) == [{"pid": 5, "name": "Nuke", "gb": 2.0, "compute": 3.0}]
    one = types.SimpleNamespace(stdout=json.dumps({"pid": 6, "name": "x", "bytes": 0, "compute": 0}))
    assert gu.read_processes(run=lambda *a, **k: one)[0]["pid"] == 6
    assert gu.read_processes(run=lambda *a, **k: types.SimpleNamespace(stdout="")) is None


def test_current_without_counters_says_nothing():
    r = gu.current(read=lambda: None, own=set())
    assert r["available"] is False and r["foreign"] == []
    r = gu.current(read=lambda: PROCS, own={10})
    assert r["available"] and r["text"].startswith("msedge 2,4 GB")


def test_a_job_that_takes_the_gpu_is_watched():
    jobs = Jobs()
    g = GpuManager(idle_s=60.0, reaper=False, jobs=jobs)
    jid = jobs.start("ltx_compute", "LTX-2.5")
    other = jobs.start("plate_qa", "QA")           # no GPU: never checked
    done = threading.Event()

    def run():
        jobs.bind(jid)
        with g.use("comfy", "ComfyUI: LTX-2.5"):
            done.set()
    threading.Thread(target=run).start()
    assert done.wait(5)
    snap = {j["id"]: j for j in jobs.snapshot()}
    assert snap[jid]["gpu"] is True and snap[other]["gpu"] is False
    r = gu.watch_tick(jobs, check=lambda: gu.current(read=lambda: PROCS, own={10}))
    snap = {j["id"]: j for j in jobs.snapshot()}
    assert [p["pid"] for p in snap[jid]["gpu_foreign"]] == [15, 12, 11, 17] and snap[other]["gpu_foreign"] is None
    gu.watch_tick(jobs, check=lambda: gu.current(read=lambda: PROCS[:1], own={10}))   # closed -> the warning goes
    assert {j["id"]: j for j in jobs.snapshot()}[jid]["gpu_foreign"] == []
    assert r["available"]


def test_api_route_and_fresh_check_updates_the_job():
    from fastapi import FastAPI
    from api.gpu_users import make
    seen = []
    fake = types.SimpleNamespace(current=lambda fresh=False: {"available": True, "foreign": [], "text": "", "t": 0},
                                 watch_tick=lambda check=None: seen.append(check()))
    app = FastAPI()
    app.include_router(make(users=fake)[0])
    c = TestClient(app)
    assert c.get("/api/gpu/users").json()["available"] is True and not seen
    c.get("/api/gpu/users?fresh=1")
    assert seen and seen[0]["foreign"] == []


def test_doctor_row_in_the_gpu_block(monkeypatch):
    names = next(g[4] for g in doctor.DOCTOR_GROUPS if g[1] == "tools")
    assert doctor.GPU_USERS_ITEM in names
    monkeypatch.setattr(gu, "current", lambda fresh=False: {"available": True, "foreign": [PROCS[2]], "text": "Nuke 2,1 GB"})
    it = doctor.EnvironmentDoctor.check_gpu_users(None)
    assert it.status == "warning" and "Nuke 2,1 GB" in it.message
    monkeypatch.setattr(gu, "current", lambda fresh=False: {"available": False, "foreign": [], "text": ""})
    assert doctor.EnvironmentDoctor.check_gpu_users(None).status == "info"


def test_progress_window_shows_them():
    js = (ROOT / "static" / "jobs.js").read_text(encoding="utf-8")
    for s in ("gpu_foreign", "jmForeign", "/api/gpu/users?fresh=1", "Sprawdź ponownie"):
        assert s in js, s
