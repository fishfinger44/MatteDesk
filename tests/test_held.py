# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""Held frames (stop motion, user 2026-12-26, engine/held.py): groups of frames where the WHOLE picture stands; a small
moving part, a slow move or an unreadable frame breaks a group; the user's joins / cuts; one background scan per beauty."""
import threading
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from engine import held
from engine.exr_io import write_float_exr

ROOT = Path(__file__).resolve().parents[1]


def _img(seed=0, h=96, w=160):
    return np.random.default_rng(seed).uniform(0.05, 3.0, (h, w, 3)).astype(np.float32)


def _shot(tmp, pictures):
    for i, x in enumerate(pictures):
        if x is not None:
            write_float_exr(tmp / f"p_{i + 1:04d}.exr", x)
    return str(tmp / "p_####.exr").replace("\\", "/")


def _groups(tmp, pictures, **k):
    return held.scan(_shot(tmp, pictures), 1, len(pictures), workers=3, **k)


def test_twos_threes_and_compression_noise(tmp_path):
    a, b, c = _img(1), _img(2), _img(3)
    noise = np.random.default_rng(9).uniform(-5e-4, 5e-4, a.shape).astype(np.float32)
    r = _groups(tmp_path, [a, a + noise, b, c, c, c - noise, a])
    assert r["groups"] == [[1, 2], [4, 6]] and r["unread"] == []


def test_a_small_moving_part_is_a_move(tmp_path):
    a = _img(1)
    b = a.copy()
    b[40:46, 80:86] = 2.5 - b[40:46, 80:86]            # 0.2 % of the picture
    assert _groups(tmp_path, [a, b, b])["groups"] == [[2, 3]]


def test_a_slow_change_never_adds_up_to_one_group(tmp_path):
    x = np.full((64, 64, 3), 1.0, np.float32)
    pics = [x * 2 ** (0.008 * i) for i in range(8)]     # every neighbour is under the limit, the first and the last are not
    g = _groups(tmp_path, pics)["groups"]
    assert g and all(0.008 * (b - a) < held.LIMIT for a, b in g)


def test_missing_and_broken_frames_break_a_group(tmp_path):
    a = _img(1)
    nan = a.copy()
    nan[0, 0, 0] = np.nan
    r = _groups(tmp_path, [a, None, a, nan, a, a])
    assert r["groups"] == [[5, 6]] and r["unread"] == [2, 4]


def test_eight_bit_plate(tmp_path):
    rng = np.random.default_rng(0)
    x, y = (rng.integers(0, 255, (64, 64, 3), np.uint8) for _ in range(2))
    for i, p in enumerate([x, x, y, y]):
        cv2.imwrite(str(tmp_path / f"q_{i + 1:04d}.png"), p)
    assert held.scan(str(tmp_path / "q_####.png"), 1, 4)["groups"] == [[1, 2], [3, 4]]


def _man(pattern="a_####.exr", first=1, last=10, **d):
    return {"plates": {"beauty": pattern}, "first": first, "last": last, **d}


def _data(groups, pattern="a_####.exr", first=1, last=10):
    return {held.KEY: {"scan": {"pattern": pattern, "first": first, "last": last, "groups": groups, "unread": []}}}


def test_strips_spare_the_whole_picture_but_never_decide(tmp_path, monkeypatch):
    """Ordinary film: no frame is read whole; pictures that differ only outside the strips are still told apart."""
    big = lambda s: _img(s, 640, 64)                          # tall enough for the strips
    asked = []
    real = held.small
    monkeypatch.setattr(held, "small", lambda p: asked.append(Path(p).name) or real(p))
    assert _groups(tmp_path, [big(i) for i in range(6)])["groups"] == [] and asked == []
    a = big(1)
    assert held.strips(tmp_path / "p_0001.exr").shape[0] == held.STRIPS * held.STRIP_ROWS
    b = a.copy()
    b[2:8, 10:16] = 3.0 - b[2:8, 10:16]                      # rows no strip covers
    d = tmp_path / "b"
    d.mkdir()
    assert _groups(d, [a, b, b, big(5), big(6)])["groups"] == [[2, 3]]
    assert sorted(asked) == ["p_0001.exr", "p_0002.exr", "p_0003.exr"]


def test_ordinary_film_is_never_compared(tmp_path, monkeypatch):
    a = _img(1)
    _, _, c = _api(monkeypatch, _Proj(_shot(tmp_path, [a, a, a]), 3))
    c.put("/api/project/held", json={"mode": "off"})
    assert c.post("/api/project/held/scan").json()["scan"] is None
    c.put("/api/project/held", json={"mode": "on"})
    c.post("/api/project/held/scan")
    held.HELD_SCAN.join(20)
    assert c.get("/api/project/held").json()["groups"] == [[1, 3]]


def test_auto_switch():
    m = _man(last=40)
    assert not held.summary(_data([[5, 6]], last=40), m)["active"]          # one duplicate in live action = a glitch
    d = _data([[1, 2], [3, 4], [5, 7]], last=40)
    s = held.summary(d, m)
    assert s["active"] and s["repeats"] == 4 and s["scanned"]
    d[held.KEY]["mode"] = "off"
    assert not held.summary(d, m)["active"]
    assert held.summary({held.KEY: {"mode": "on"}}, m)["active"]


def test_joins_and_cuts():
    d, m = _data([[1, 2], [4, 6]]), _man()
    held.edit(d, m, "join", 3)
    assert held.groups_of(d, m) == [[1, 3], [4, 6]]
    held.edit(d, m, "join", 4)
    assert held.groups_of(d, m) == [[1, 6]]
    held.edit(d, m, "cut", 5)
    assert held.groups_of(d, m) == [[1, 4], [5, 6]]
    held.edit(d, m, "split", 2)
    assert held.groups_of(d, m) == [[5, 6]]
    held.edit(d, m, "reset")
    assert held.groups_of(d, m) == [[1, 2], [4, 6]] and "links" not in d[held.KEY]
    held.edit(d, m, "cut", 5), held.edit(d, m, "join", 5)
    assert "links" not in d[held.KEY]                                      # back at the scan = nothing stored
    for a, f in (("join", 1), ("cut", 11), ("split", 8), ("x", 2)):
        with pytest.raises(ValueError):
            held.edit(d, m, a, f)


def test_another_beauty_or_range_makes_the_scan_invalid():
    d, m = _data([[1, 2]]), _man()
    held.edit(d, m, "join", 5)
    assert held.valid_scan(d, m) and not held.valid_scan(d, _man("b_####.exr")) and not held.valid_scan(d, _man(last=9))
    held.store_scan(d, {"pattern": "a_####.exr", "first": 1, "last": 10, "groups": [[1, 2]], "unread": []})
    assert d[held.KEY]["links"]                                            # the same picture again keeps the corrections
    held.store_scan(d, {"pattern": "b_####.exr", "first": 1, "last": 10, "groups": [], "unread": []})
    assert "links" not in d[held.KEY]


def test_the_original_beauty_is_compared_not_the_repaired_one():
    d = {"plate_fix": {"beauty": {"source": "a_####.exr", "pattern": "a_fix_####.exr"}}}
    assert held.source(d, _man("a_fix_####.exr")) == "a_####.exr"
    assert held.source(d, _man("other_####.exr")) == "other_####.exr"


class _Proj:
    def __init__(self, pattern, last, work="w"):
        self.data, self._m, self.work_dir, self.saved = {}, _man(pattern, last=last), work, 0

    def effective_manifest(self):
        return dict(self._m)

    def save(self):
        self.saved += 1


def _api(monkeypatch, proj):
    import api.held as ah
    monkeypatch.setattr(held, "HELD_SCAN", held.HeldScan(0.01))
    state = {"shot_project": proj}
    app = FastAPI()
    app.include_router(ah.make(STATE=state)[0])
    return ah, state, TestClient(app)


def test_api_scan_then_edit(tmp_path, monkeypatch):
    a, b = _img(1), _img(2)
    proj = _Proj(_shot(tmp_path, [a, a, b, b, b]), 5)
    _, state, c = _api(monkeypatch, proj)
    assert not c.get("/api/project/held").json()["scanned"]
    c.post("/api/project/held/scan")
    state["shot_project"] = again = _Proj(proj._m["plates"]["beauty"], 5)      # the shot opened again during the scan
    held.HELD_SCAN.join(20)
    r = c.get("/api/project/held").json()
    assert r["scanned"] and r["active"] and r["groups"] == [[1, 2], [3, 5]] and r["repeats"] == 3
    assert again.saved == 1 and proj.saved == 0
    r = c.put("/api/project/held", json={"action": "cut", "frame": 5}).json()
    assert r["groups"] == [[1, 2], [3, 4]] and r["edited"]
    assert not c.put("/api/project/held", json={"mode": "off"}).json()["active"]
    assert c.put("/api/project/held", json={"mode": "x"}).status_code == 400
    assert c.put("/api/project/held", json={"action": "join", "frame": 1}).status_code == 400
    state["shot_project"] = None
    assert c.get("/api/project/held").status_code == 400


def test_a_scan_of_a_closed_project_is_dropped_and_a_job_makes_it_wait(tmp_path, monkeypatch):
    a = _img(1)
    pat = _shot(tmp_path, [a] * 6)
    hs, gate, got, ok = held.HeldScan(0.01), threading.Event(), [], {"v": True}
    hs.start("t", pat, 1, 6, lambda: ok["v"], lambda: not gate.is_set(), got.append, workers=2)
    hs.join(0.4)
    assert hs.snapshot("t")["state"] == "running" and hs.snapshot("t")["done"] <= 1 and not got
    ok["v"] = False
    gate.set()
    hs.join(10)
    assert hs.snapshot("t")["state"] == "done" and got == [] and hs.snapshot("other") is None


def test_ui_is_wired():
    s = lambda n: (ROOT / "static" / n).read_text(encoding="utf-8")
    html, js = s("index.html"), s("held.js")
    assert 'id="timelineHeld"' in html and html.index("/static/ui.js") < html.index("/static/held.js")
    assert s("plate_repair.js").count("MD_HELD.row(open)") == 2 and "MD_HELD.wireRow" in s("plate_repair.js")
    # a project without objects: loadStages() must not read its own promise before it has it (found 2026-12-26)
    assert "else await null;" in s("objects.js").split("async function readStages", 1)[1][:900]
    assert "/api/project/held/scan" in js and "H.active" in js
