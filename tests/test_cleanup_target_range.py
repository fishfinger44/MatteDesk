# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""Inpaint computes the frames of the removed object, not the whole work area (user 2026-12-16): its life range from
Cut-out ∩ the work area – a group = the union of its members', a gap inside stays in (one continuous clip)."""
import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.cleanup as AC
from engine import groups
from engine.objects import ObjectStore
from test_group_compose import H, W, _masks, _object


@pytest.fixture
def ctx(tmp_path):
    s = ObjectStore(tmp_path / "shot" / "matte_desk")
    ms = _masks()
    for i, n in enumerate(("head", "torso", "legs")):
        _object(s, n, ms[n], i)
    groups.create_group(s, "body", ["head", "torso"])
    work = {"frames": list(range(1, 48))}
    state = {"work_dir": str(s.root), "manifest": {"plates": {"beauty": str(tmp_path / "b_####.png")}}}
    router, ex = AC.make(STATE=state, objects=lambda: s, plate_size=lambda: (W, H), work_frames=lambda: work["frames"],
                         proxy_scale=lambda: 1.0, comfy_client=lambda: None, long_job=lambda t: (lambda f: f),
                         refresh_manifest=lambda: state["manifest"])
    app = FastAPI()
    app.include_router(router)
    return s, work, ex["work_frames"], TestClient(app)


def _life(store, name, life):
    p = Path(store.dir(name)) / "object.json"
    o = json.loads(p.read_text(encoding="utf-8"))
    o["life"] = life
    p.write_text(json.dumps(o), encoding="utf-8")


def test_object_life_cut_to_the_work_area(ctx):
    s, work, frames, _ = ctx
    tgt = {"remove": ["legs"]}
    assert frames(tgt) == list(range(1, 48))                    # no life range = the work area
    assert frames({"remove": []}) == list(range(1, 48))
    _life(s, "legs", [[24, 35]])
    assert frames(tgt) == list(range(24, 36))
    work["frames"] = list(range(30, 48))
    assert frames(tgt) == list(range(30, 36))
    work["frames"] = list(range(1, 48))
    _life(s, "legs", [[5, 8], [20, 22]])                        # leaves and comes back: one clip
    assert frames(tgt) == list(range(5, 23))


def test_group_is_the_union_of_its_members(ctx):
    s, _, frames, _ = ctx
    _life(s, "head", [[10, 14]])
    assert frames({"remove": ["body"]}) == list(range(1, 48))   # torso lives in the whole shot
    _life(s, "torso", [[12, 20]])
    assert frames({"remove": ["body"]}) == list(range(10, 21))


def test_api_reports_the_range_and_refuses_an_invisible_object(ctx):
    s, work, _, c = ctx
    _life(s, "legs", [[24, 35]])
    c.put("/api/cleanup", json={"remove": ["legs"]})
    assert c.get("/api/cleanup").json()["range"] == [24, 35]
    work["frames"] = list(range(1, 10))
    assert c.get("/api/cleanup").json()["range"] is None
    r = c.post("/api/cleanup/run")
    assert r.status_code == 409 and "nie jest widoczny" in r.json()["detail"]


def test_timeline_shows_the_cleaned_thing():
    """A pick in Cleanup moves the timeline to the cleaned thing; whose range it is = decided in life.js only."""
    st = Path(__file__).resolve().parent.parent / "static"
    life = (st / "life.js").read_text(encoding="utf-8")
    cu = (st / "cleanup.js").read_text(encoding="utf-8")
    assert "inClean() ? window.MD_CLEANUP.target : sel" in life and "classList.toggle('cu-other-obj'" in life
    assert cu.count("window.MD_LIFE.sync();") == 2 and "cu-other-obj" not in cu      # the mode switch + every render
    assert "body.cu-other-obj #timelineKeys" in (st / "index.css").read_text(encoding="utf-8")
