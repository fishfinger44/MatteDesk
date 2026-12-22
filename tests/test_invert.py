# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""„Odwróć maskę” (user decision 2026-12-21, engine/invert.py): SAM 3.1 selects the background, every stage after the
core gets the rest of the frame."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from engine import invert as iv  # noqa: E402


@pytest.fixture
def proj(tmp_path, monkeypatch):
    from test_zone_matte import _api_project
    app_module, api, shot, pipe, frames, start = _api_project(tmp_path, monkeypatch, n=4)
    return app_module, api, frames, start


def _set(api, on):
    return api.put("/api/object/obj/settings", json={"core_invert": on})


def _core_stage(app_module):
    from engine.stages import object_stages
    st = object_stages(app_module._objects(), "obj", Path(app_module.STATE["work_dir"]))["stages"]
    return next(s for s in st if s["id"] == "core")


def _png(r):
    assert r.status_code == 200, r.text
    return cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_UNCHANGED) > 127


def test_conversion():
    m = np.array([[True, False]])
    on, off = {"core_invert": True}, {}
    assert (iv.to_object(on, m) == ~m).all() and iv.to_object(off, m) is m
    assert iv.to_object(on, np.array([0, 200], np.uint8)).tolist() == [255, 55]
    assert iv.to_object(on, np.array([0.25], np.float32)).tolist() == [0.75]
    assert iv.mode_in_selection(on, "add") == "remove" and iv.mode_in_selection(off, "add") == "add"


def test_core_and_edge_get_the_inverted_mask(proj):
    app_module, api, frames, start = proj
    store = app_module._objects()
    p = app_module._pipeline()
    p.run_core("obj", frames)            # the app's own pipeline: the same interval cache as below
    before = p.load_core("obj", frames)
    key = store.key_mask("obj", start).astype(bool)
    segs = p.segments("obj")
    shown = _png(api.get(f"/api/object/obj/frame/{start}?view=key"))
    assert _set(api, True).status_code == 200
    st = _core_stage(app_module)
    assert st["state"] == "stale" and "odwrócona" in st["why"]
    assert (_png(api.get(f"/api/object/obj/frame/{start}?view=key")) == ~shown).mean() > 0.999
    assert (store.key_mask("obj", start).astype(bool) == key).all()              # the selection itself is untouched

    p = app_module._pipeline()
    res = p.run_core("obj", frames)
    assert not res.recomputed_intervals                                          # SAM 3.1 did not run again
    after = p.load_core("obj", frames)
    assert all((after[f] == ~before[f]).all() for f in frames)
    assert _core_stage(app_module)["state"] == "done"
    assert (p.keys("obj")[start] == ~key).all() and (p._selection_keys("obj")[start] == key).all()
    # the edge stages work on the whole frame, the crops of the selection stay for SAM 3.1
    assert p.segments("obj") == segs
    for s in p._segments_in("obj", frames):
        x, y, side, _ = s.crop
        assert x <= 0 and y <= 0 and x + side >= p.w and y + side >= p.h
    r = api.post("/api/object/obj/finalize", json={"stage": "matanyone"})
    assert r.status_code == 200, r.text
    from engine.export import run_alpha_loader
    from engine.stages import stage_run
    run, ok, _ = stage_run(store, "obj", "matanyone")
    a = run_alpha_loader(store.dir("obj"), run, p.w, p.h)(start)
    assert ok and (a[~before[start]] > 0.5).mean() > 0.97 and (a[before[start]] > 0.5).mean() < 0.1

    # back: the old core, bit for bit, and no trace in core.json
    assert _set(api, False).status_code == 200 and _core_stage(app_module)["state"] == "stale"
    p = app_module._pipeline()
    p.run_core("obj", frames)
    assert all((p.load_core("obj", frames)[f] == before[f]).all() for f in frames)
    assert "invert" not in json.loads((store.dir("obj") / "core" / "core.json").read_text(encoding="utf-8"))


def test_brush_acts_on_the_shown_mask(proj):
    app_module, api, frames, start = proj
    store = app_module._objects()
    _set(api, True)
    p = app_module._pipeline()
    p.run_core("obj", frames)
    ys, xs = np.where(store.key_mask("obj", start))
    c = [float(np.median(xs)), float(np.median(ys))]                             # inside the selected background
    stroke = {"source": "core", "strokes": [{"mode": "add", "radius_px": 4, "p": [c]}]}
    assert api.post(f"/api/object/obj/keys/{start}", json=stroke).status_code == 200
    at = (int(round(c[1])), int(round(c[0])))
    assert not store.key_mask("obj", start)[at] and app_module._pipeline().keys("obj")[start][at]
    # a frame without a key: the base is the core, brought back to the selection
    f = next(x for x in frames if x not in store.keys("obj"))
    core = p.load_core("obj", [f])[f]
    assert api.post(f"/api/object/obj/keys/{f}", json=stroke).status_code == 200
    k = app_module._pipeline().keys("obj")[f]
    assert (k == core).mean() > 0.99 and k[at]


def test_front_objects_do_not_empty_it(proj):
    app_module, api, frames, start = proj
    store = app_module._objects()
    store.create("front", ["x"])
    d = store.dir("front") / "core"
    d.mkdir(parents=True, exist_ok=True)
    p = app_module._pipeline()
    m = np.zeros((p.h, p.w), np.uint8)
    m[: p.h // 3, : p.w // 3] = 255
    for f in frames:
        cv2.imwrite(str(d / f"c_{f:04d}.png"), m)
    store.update("front", depth_order=0)
    store.update("obj", depth_order=1)
    _set(api, True)
    p = app_module._pipeline()
    p.run_core("obj", frames)
    assert p.load_core("obj", [start])[start][5, 5]


def test_refusals_and_ui(proj):
    app_module, api, frames, start = proj
    store = app_module._objects()
    store.update("obj", kind="group", members=[])
    assert _set(api, True).status_code == 409
    store.update("obj", kind=None)
    o = (ROOT / "static" / "objects.js").read_text(encoding="utf-8")
    assert o.count('id="ppInvert"') == 1 and "{ core_invert: on }" in o


def test_imported_mask_inverts_at_once(proj, tmp_path):
    app_module, api, frames, start = proj
    store = app_module._objects()
    p = app_module._pipeline()
    d = tmp_path / "ext"
    d.mkdir()
    m = np.zeros((p.h, p.w), np.uint8)
    m[: p.h // 2] = 255
    m[p.h // 2] = 90                                                             # a soft edge row, below the threshold
    for f in frames:
        cv2.imwrite(str(d / f"m_{f:04d}.png"), m)

    def load():
        r = api.post("/api/object/obj/core_import", json={"path": str(d)})
        assert r.status_code == 200, r.text
    _set(api, True)
    load()                                                                       # over a SAM 3.1 core: as in the file
    assert not iv.inverted(store.get("obj"))
    plain = p.load_core("obj", frames)
    assert plain[start][0, 0] and _core_stage(app_module)["state"] == "done"

    assert _set(api, True).status_code == 200
    assert _core_stage(app_module)["state"] == "done"                            # nothing to compute
    after = p.load_core("obj", frames)
    assert all((after[f] == ~plain[f]).all() for f in frames)
    assert p.load_core_soft("obj", [start], after)[start][p.h // 2, 0] == 165
    k = next(iter(store.keys("obj")))
    assert (p.keys("obj")[k] == after[k]).all()
    assert not list((store.dir("obj") / "core").glob("new_*"))
    load()                                                                       # „Wczytaj ponownie” keeps the switch
    assert iv.inverted(store.get("obj")) and not p.load_core("obj", [start])[start][0, 0]
    _set(api, False)
    assert all((p.load_core("obj", frames)[f] == plain[f]).all() for f in frames)
