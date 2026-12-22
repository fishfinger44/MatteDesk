# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""EV + gamma of the picture shown and given to the models (user decision 2026-12-21, engine/exposure.py): neutral =
bit-identical to before; set = the same picture in the proxy, the tiles and every model input, other cache keys, results
computed before go stale; nothing is written to the shot manifest."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from engine import exposure as ex  # noqa: E402
from engine.exr_io import display_half, display_half_u8_rgb  # noqa: E402
from engine.ingest import plate_to_display_float  # noqa: E402
from engine.pipeline import PlateCropLoader, default_display  # noqa: E402


def test_setting_and_groups():
    d = {}
    assert ex.get(d) == ex.NEUTRAL and ex.tag(ex.NEUTRAL) == ""
    assert ex.put(d, "cleanplate_align", -3, 1.4) == (-3.0, 1.4)            # the clear plate shares the beauty's
    assert ex.get(d, "beauty") == ex.get(d, "beauty_clean") == (-3.0, 1.4)
    assert ex.get(d, "backlit") == ex.get(d, "bg") == ex.get(d, "depth") == ex.NEUTRAL
    ex.put(d, "backlit_align", 2, 1)
    assert ex.get(d, "backlit") == (2.0, 1.0) and ex.get(d) == (-3.0, 1.4)
    ex.put(d, "beauty", 0, 1), ex.put(d, "backlit", -0.001, 1)
    assert d == {}                                                         # neutral leaves nothing behind
    assert ex.clean(-99, 99) == (ex.EV_RANGE[0], ex.GAMMA_RANGE[1])
    with pytest.raises(ValueError):
        ex.clean(float("nan"), 1)
    with pytest.raises(ValueError):
        ex.put(d, "bg", 1, 1)
    assert ex.get({ex.KEY: {"beauty": {"ev": "x"}}}) == ex.NEUTRAL


def test_highlights_come_back_and_neutral_is_the_old_function():
    x = np.array([0.05, 0.9, 1.0, 5.0, 7.0], np.float32)
    n = plate_to_display_float(x)
    assert n[2] == n[3] == n[4] == 1.0                                      # clipped: the reported problem
    y = plate_to_display_float(x, ex.white(-3))
    assert y[2] < y[3] < y[4] < 1.0                                        # -3 EV: white = 8.0
    assert plate_to_display_float(x, ex.white(-3), 1.5)[0] > y[0]             # gamma lifts the shadows
    assert ex.display_for(ex.NEUTRAL, default_display) is default_display
    h = x.astype(np.float16)
    disp = ex.display_for((-3.0, 1.5), default_display)
    np.testing.assert_array_equal(display_half(h, disp.lut_white, disp.lut_gamma), disp(h.astype(np.float32)))


def test_dragging_does_not_grow_the_tables():
    from engine import exr_io
    img = np.ones((2, 2, 3), np.float16)
    for k in range(40):
        display_half_u8_rgb(img, ex.white(k / 10), 1.0)
    assert len(exr_io._LUTS) <= exr_io._LUT_MAX and len(exr_io._LUTS_U8) <= exr_io._LUT_MAX


def _project(tmp_path, monkeypatch):
    from test_zone_matte import _api_project
    return _api_project(tmp_path, monkeypatch, n=4)


def _jpg(r):
    assert r.status_code == 200, r.text
    return cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR).astype(int)


def test_one_picture_everywhere_and_results_go_stale(tmp_path, monkeypatch):
    app_module, api, shot, pipe, frames, start = _project(tmp_path, monkeypatch)
    from engine.stages import object_stages, stage_run
    work = Path(app_module.STATE["work_dir"])
    man = Path(app_module.STATE["manifest_path"])
    before_manifest = man.read_bytes()
    app_module.STATE["manifest"]["colorspace"] = app_module.STATE["shot_project"]._manifest["colorspace"] = "ACES2065-1"
    neutral = _jpg(api.get(f"/api/frame/{start}"))
    core = lambda: next(s for s in object_stages(pipe.store, "obj", work)["stages"] if s["id"] == "core")
    assert core()["state"] == "done"
    fz = api.post("/api/object/obj/finalize", json={"edge_mode": "matanyone", "stage": "matanyone"})
    assert fz.status_code == 200, fz.text
    assert stage_run(pipe.store, "obj", "matanyone")[1]

    # a slider being moved: only this response changes
    live = _jpg(api.get(f"/api/frame/{start}?ev=-2&gamma=1.3"))
    assert abs(live - neutral).mean() > 5 and "plate_exposure" not in app_module.STATE["shot_project"].data
    assert core()["state"] == "done"

    r = api.put("/api/project/exposure", json={"plate": "beauty", "ev": -2, "gamma": 1.3})
    assert r.status_code == 200, r.text
    assert r.json()["stale_objects"] == ["obj"] and r.json()["beauty"] == {"ev": -2.0, "gamma": 1.3}
    assert json.loads((work / "project.json").read_text(encoding="utf-8"))["plate_exposure"] == {"beauty": {"ev": -2.0, "gamma": 1.3}}
    assert man.read_bytes() == before_manifest

    proxy = _jpg(api.get(f"/api/frame/{start}"))
    assert abs(proxy - live).mean() < 1.5                                    # the slider showed what was applied
    tile = _jpg(api.get(f"/api/frame/{start}/tile?x=0&y=0&w=512&h=512"))
    assert abs(tile - proxy[:512, :512]).mean() < 3                         # proxy == plate size here
    p2 = app_module._pipeline()
    assert p2.exposure == ex.tag((-2.0, 1.3)) == p2._core_params()["exposure"]
    model = np.rint(p2.loader.frame(start) * 255)
    assert abs(model - proxy).mean() < 2                                    # the models get the shown picture

    assert core()["state"] == "stale" and "ekspozycja" in core()["why"]
    run, ok, why = stage_run(p2.store, "obj", "matanyone")
    assert run and not ok and "ekspozycja" in why
    assert (p2.store.dir("obj") / "runs" / run / "run.json").exists()          # the old result stays
    p2.run_core("obj", frames)
    assert core()["state"] == "done"

    assert api.put("/api/project/exposure", json={"plate": "beauty"}).status_code == 200        # back to neutral
    assert "plate_exposure" not in json.loads((work / "project.json").read_text(encoding="utf-8"))
    np.testing.assert_array_equal(_jpg(api.get(f"/api/frame/{start}")), neutral)
    assert core()["state"] == "stale"


def test_the_queue_builds_the_same_picture(tmp_path, monkeypatch):
    app_module, api, shot, pipe, frames, start = _project(tmp_path, monkeypatch)
    from engine.pipeline import ObjectPipeline
    proj = app_module.STATE["shot_project"]
    ex.put(proj.data, "beauty", -1.5, 1.0)
    p = ObjectPipeline.from_project(proj, app_module.STATE["comfy_client"])
    assert p.exposure == ex.tag((-1.5, 1.0)) == p.loader.display.exposure_tag


def test_eight_bit_source_has_no_exposure(tmp_path, monkeypatch):
    assert not ex.source_ok("a_####.png", "sRGB") and not ex.source_ok("a_####.exr", "sRGB")
    assert ex.source_ok("a_####.exr", "ACES2065-1")
    p = tmp_path / "a_0001.png"
    cv2.imwrite(str(p), np.full((8, 8, 3), 100, np.uint8))
    ld = PlateCropLoader(str(tmp_path / "a_####.png"), ex.display_for((-3.0, 1.0), default_display))
    assert np.allclose(ld.frame(1), 100 / 255.0)


def test_background_pass_starts_at_the_shown_frame(monkeypatch):
    import api.proxy_background as pb
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    got = {}

    class Fake:
        def start(self, plate, frames, render, valid, busy, workers):
            got.update(frames=list(frames), valid=valid)
            return {}
    monkeypatch.setattr(pb, "PROXY_BG", Fake())
    state = {"work_dir": "w", "manifest": {"plates": {"beauty": "b"}, "first": 1, "last": 5}}
    app = FastAPI()
    app.include_router(pb.make(STATE=state, fresh_proxy=lambda *a: None)[0])
    assert TestClient(app).post("/api/project/proxy_background?frame=4").status_code == 200
    assert got["frames"] == [4, 5, 1, 2, 3] and got["valid"]()
    state["manifest"][ex.KEY] = {"beauty": {"ev": -1, "gamma": 1}}
    assert not got["valid"]()                                               # another EV ends the running pass


def test_ui_is_wired():
    s = lambda n: (ROOT / "static" / n).read_text(encoding="utf-8")
    html = s("index.html")
    assert html.index('id="plateSelectorPill"') < html.index('id="exposureCtl"') < html.index('id="p0Cmp"')
    assert html.index("/static/app.js") < html.index("/static/exposure.js")
    for i in ("expEv", "expGamma", "expReset", "expApply"):
        assert f'id="{i}"' in html
    assert "liveParam(plate, al)" in s("app.js") and "/api/project/exposure" in s("exposure.js")
