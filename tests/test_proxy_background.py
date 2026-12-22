# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""New project order (user 2026-12-15): the first frame on demand -> „＋ Nowy obiekt” (floating palette) -> SAM 3.1 ->
the rest of the proxies in the background. engine/proxy_background.py: no job, waits for jobs, ends with its project."""
import threading
import time
from pathlib import Path

from engine.proxy_background import ProxyBackground

STATIC = Path(__file__).resolve().parents[1] / "static"


def _src(name):
    return (STATIC / name).read_text(encoding="utf-8")


def test_all_frames_once_and_a_bad_frame_does_not_stop_it():
    seen, lock = [], threading.Lock()

    def render(f):
        with lock:
            seen.append(f)
        if f == 3:
            raise OSError("unreadable")
        return f
    bg = ProxyBackground(0.01)
    bg.start("beauty", range(1, 21), render, valid=lambda: True, busy=lambda: False, workers=4)
    bg.join(10)
    assert sorted(seen) == list(range(1, 21)) and bg.snapshot() is None
    assert bg._run["state"] == "done" and bg._run["failed"] == 1 and bg._run["done"] == 20


def test_waits_while_a_job_runs():
    busy, seen = threading.Event(), []
    busy.set()
    bg = ProxyBackground(0.01)
    bg.start("beauty", range(5), lambda f: seen.append(f) or True, valid=lambda: True, busy=busy.is_set)
    time.sleep(0.15)
    assert not seen and bg.snapshot()["waiting"] is True
    busy.clear()
    bg.join(10)
    assert len(seen) == 5


def test_another_project_ends_the_run():
    ok, seen = [True], []

    def render(f):
        seen.append(f)
        ok[0] = len(seen) < 3
        return f
    bg = ProxyBackground(0.01)
    bg.start("beauty", range(100), render, valid=lambda: ok[0], busy=lambda: False, workers=1)
    bg.join(10)
    assert seen == [0, 1, 2] and bg._run["state"] == "stopped"


def test_order_in_the_ui():
    obj, rep, menu, jobs = (_src(f) for f in ("objects.js", "plate_repair.js", "project_menu.js", "jobs.js"))
    dlg = obj.split("function newObjectDialog() {", 1)[1].split("  // Groups (PLAN_GROUP_COMPOSE)", 1)[0]
    assert "UI.form" not in dlg and "makeFloating(box, w, '.pp-head', pos)" in dlg
    # always in the middle of the window, no remembered place (user 2026-12-15)
    assert "const pos = centredPos(box, w);" in dlg and "md_newobj_palette" not in obj
    assert "try { await objectAdded(name, prompt); } finally { releaseProxies(); }" in dlg
    assert "await computePoints(V().currentFrame);" in dlg and "return flushPoints(f);" in obj
    assert "if (c.repair) { runChain(null); return; }" in rep and "/api/project/proxy_background?plate=beauty" in rep
    assert menu.count("release()") == 3 and "proxyBg = r.proxy || null;" in jobs
