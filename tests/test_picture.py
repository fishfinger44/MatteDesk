# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""„Rdzeń z” / „Krawędź z”: beauty or backlit per object and phase (user decision 2026-12-21, engine/picture.py). The
models get the chosen plate, tracking and measuring stay on the beauty, a result knows its plate, and an object that
never used the backlit is computed exactly as before."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from engine import exposure as ex, picture as pc  # noqa: E402
from engine.pipeline import PlateCropLoader, frame_path as _fp  # noqa: E402


def _backlit_of(shot, folder: Path) -> str:
    """The synthetic beauty 5 % brighter: another plate, still segmented by the mock SAM 3.1."""
    import cv2
    folder.mkdir(parents=True)
    for f in range(shot.first, shot.last + 1):
        src = cv2.imread(str(_fp(shot.plate_pattern, f)), cv2.IMREAD_UNCHANGED)
        cv2.imwrite(str(folder / f"x2_{f:04d}.exr"), (src[..., :3] * 1.05).astype(np.float32))
    return str(folder / "x2_####.exr").replace("\\", "/")


@pytest.fixture
def shot(tmp_path, monkeypatch):
    from test_zone_matte import _api_project
    app_module, api, s, pipe, frames, start = _api_project(tmp_path, monkeypatch, n=4)
    bl = _backlit_of(s, tmp_path / "x2")
    proj = app_module.STATE["shot_project"]
    proj.set_plate("backlit", bl)
    proj.save()
    app_module._refresh_manifest_view()
    seen = []
    real = PlateCropLoader.read_crop, PlateCropLoader.read

    def note(self):
        if self.display.__name__ != "identity_display":
            seen.append("backlit" if self.pattern == bl else "beauty")
    monkeypatch.setattr(PlateCropLoader, "read_crop", lambda self, f, seg: (note(self), real[0](self, f, seg))[1])
    monkeypatch.setattr(PlateCropLoader, "read", lambda self, f: (note(self), real[1](self, f))[1])

    def during(fn):
        seen.clear()
        r = fn()
        return r, set(seen)
    return app_module, api, frames, start, during


def _put(api, phase, source, name="obj", **kw):
    return api.put(f"/api/object/{name}/picture", json={"phase": phase, "source": source, **kw})


def _core(app_module):
    from engine.stages import object_stages
    st = object_stages(app_module._objects(), "obj", Path(app_module.STATE["work_dir"]))["stages"]
    return next(s for s in st if s["id"] == "core")


def test_tags():
    assert pc.tag_of("beauty", "") == "" and pc.tag_of("beauty", "ev-3.00_g1.00") == "ev-3.00_g1.00"
    assert pc.tag_of("backlit", "") == "backlit" and pc.split_tag(pc.tag_of("backlit", "ev-1.00_g1.00")) == "backlit"
    assert pc.source_of({}, "core") == pc.source_of({"core_from": "x"}, "core") == "beauty"
    assert pc.why_stale(None, "") == "" and "Backlit" in pc.why_stale("", "backlit") and "EV" in pc.why_stale("", "ev-3.00_g1.00")


def test_outline_visible_on_the_backlit():
    wall = np.ones((400, 600, 3), np.float32)
    tree = np.zeros((400, 600), bool)
    tree[50:, 200:320] = True
    wall[tree] = 0.05                                            # a silhouette on the bright wall
    inside = np.zeros_like(tree)
    inside[150:250, 230:290] = True                              # in front of the tree, not on the backlit exposure
    assert pc.outline_visible(tree, wall) > 0.8 and pc.outline_visible(inside, wall) == 0.0


def test_core_from_the_backlit(shot):
    app_module, api, frames, start, during = shot
    p = app_module._pipeline()
    assert p.picture("obj", "core") is p.picture("obj", "edge") is p.loader and p._core_params() == p._core_params(p.loader)
    assert _core(app_module)["state"] == "done"
    d = _put(api, "core", "backlit", frame=start).json()
    assert d["changed"] and d["core"] == "backlit" and d["edge"] == "beauty" and d["core_has"] == "beauty" and d["cover"] is not None
    assert _core(app_module)["state"] == "stale" and "Backlit" in _core(app_module)["why"]

    p = app_module._pipeline()
    _, seen = during(lambda: p.run_core("obj", frames))
    assert "backlit" in seen
    assert _core(app_module)["state"] == "done"
    cj = json.loads((p.store.dir("obj") / "core" / "core.json").read_text(encoding="utf-8"))
    assert cj["exposure"] == "backlit" and api.get("/api/object/obj/picture").json()["core_has"] == "backlit"
    # one frame with points / prompt: the same plate
    r, seen = during(lambda: api.post("/api/object/obj/preview_frame", json={"frame": start, "prompt": "felt puppet"}))
    assert r.status_code == 200, r.text
    assert seen == {"backlit"}

    # the edge choice does not touch the core, going back to the beauty takes the cached intervals
    assert _put(api, "edge", "backlit").status_code == 200 and _core(app_module)["state"] == "done"
    _put(api, "core", "beauty")
    assert _core(app_module)["state"] == "stale"
    res = app_module._pipeline().run_core("obj", frames)
    assert _core(app_module)["state"] == "done" and res.core


def test_edge_from_the_backlit(shot, monkeypatch):
    from engine.stages import stage_run
    app_module, api, frames, start, during = shot
    store = app_module._objects()
    run_ma = lambda: api.post("/api/object/obj/finalize", json={"stage": "matanyone"})
    r = run_ma()
    assert r.status_code == 200, r.text
    first = stage_run(store, "obj", "matanyone")
    assert first[1]
    assert _put(api, "edge", "backlit").status_code == 200
    run, ok, why = stage_run(store, "obj", "matanyone")
    assert run == first[0] and not ok and "Backlit" in why and _core(app_module)["state"] == "done"

    r, seen = during(run_ma)
    assert r.status_code == 200, r.text
    assert "backlit" in seen
    run2, ok, _ = stage_run(store, "obj", "matanyone")
    assert ok and run2 != first[0]
    pics = {x["run"]: x["picture"] for x in api.get("/api/object/obj/runs").json()["runs"]}
    assert pics[first[0]] == "beauty" and pics[run2] == "backlit"

    # a ViTMatte / local matte zone and VideoMaMa: the same picture; the zone cache tells the plates apart
    p = app_module._pipeline()
    from engine.zones import Zone, load_zones, save_zone
    core = p.load_core("obj", frames)
    ys, xs = np.where(core[start])
    box = [[int(xs.min()), int(ys.min())], [int(xs.max()), int(ys.min())], [int(xs.max()), int(ys.max())], [int(xs.min()), int(ys.max())]]
    save_zone(store.dir("obj"), Zone("z_01", "add", "matte", start, polygon=box, matting="knn"))
    assert load_zones(store.dir("obj"))
    _, seen = during(lambda: p.apply_zones("obj", [start], {start: core[start]}, p.keys("obj"), kinds=("matte",)))
    assert "backlit" in seen
    assert p.plate_sig(start, p.picture("obj", "edge")) != p.plate_sig(start)

    import engine.videomama as vm

    class Stop(Exception):
        pass

    class Fake:
        log = []

        def __init__(self, *a, **kw):
            pass

        def prepare(self, imgs, guides, size=None):
            [i() for i in imgs]
            raise Stop

    monkeypatch.setattr(vm, "VideoMaMa", Fake)

    def vmm():
        with pytest.raises(Stop):
            app_module._pipeline().vmm_run("obj", frames, None)
    _, seen = during(vmm)
    assert "backlit" in seen


def test_backlit_exposure_and_repair_make_its_results_stale(shot, monkeypatch):
    app_module, api, frames, start, _ = shot
    proj = app_module.STATE["shot_project"]
    app_module.STATE["manifest"]["colorspace"] = proj._manifest["colorspace"] = "ACES2065-1"
    r = api.put("/api/project/exposure", json={"plate": "backlit", "ev": -1})
    assert r.json()["stale_objects"] == []                                   # nothing uses the backlit
    _put(api, "core", "backlit")
    p = app_module._pipeline()
    assert p.picture("obj", "core").tag == "backlit_" + ex.tag((-1.0, 1.0)) and p.exposure == ""
    p.run_core("obj", frames)
    assert _core(app_module)["state"] == "done"
    assert api.put("/api/project/exposure", json={"plate": "beauty", "ev": -2}).json()["stale_objects"] == []
    assert api.put("/api/project/exposure", json={"plate": "backlit", "ev": 0}).json()["stale_objects"] == ["obj"]
    assert "EV" in _core(app_module)["why"]
    api.put("/api/project/exposure", json={"plate": "backlit", "ev": -1})
    from engine.stages import plate_stale_objects
    work = Path(app_module.STATE["work_dir"])
    import time
    for plate, stale in (("beauty", []), ("backlit", ["obj"])):
        proj.data["plate_changed"] = {plate: {"at": time.time() + 5, "frames": [start]}}
        proj.save()
        assert plate_stale_objects(app_module._objects(), work, plate) == stale
        assert _core(app_module)["state"] == ("stale" if stale else "done")


def test_refusals(shot):
    app_module, api, frames, start, _ = shot
    assert _put(api, "x", "backlit").status_code == 400 and _put(api, "core", "x").status_code == 400
    app_module._objects().update("obj", kind="group", members=[])
    assert _put(api, "core", "backlit").status_code == 409
    app_module._objects().update("obj", kind=None)
    assert _put(api, "core", "backlit").status_code == 200
    # the backlit is gone: a clear refusal, never a silent beauty
    app_module.STATE["shot_project"].remove_plate("backlit")
    app_module._refresh_manifest_view()
    assert api.get("/api/object/obj/picture").json()["available"] is False
    with pytest.raises(pc.BacklitMissing):
        app_module._pipeline().run_core("obj", frames)
    assert api.post("/api/object/obj/preview_frame", json={"frame": start, "prompt": "x"}).status_code == 409
    assert _put(api, "edge", "backlit").status_code == 409 and _put(api, "core", "beauty").status_code == 200


def test_ui_is_wired():
    s = lambda n: (ROOT / "static" / n).read_text(encoding="utf-8")
    assert s("index.html").index("/static/objects.js") < s("index.html").index("/static/picture.js")
    o = s("objects.js")
    assert "MD_PICTURE.isPicture(p)" in o and o.count("setAuxMode(auxPlate(") == 2 and "MD_PICTURE.update()" in o
    assert "v.getImage('beauty', bf, false)" in o                          # Comp: RGB always from the beauty
    assert "/picture`, { phase: ph, source: src" in s("picture.js")
    add = o[o.index("await api('POST', '/api/object'"):]                    # new object: the plate is set before SAM 3.1 runs
    assert add.index("/picture`, { phase: 'core'") < add.index("await objectAdded(name, prompt)")
