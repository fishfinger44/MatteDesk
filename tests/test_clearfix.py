# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""„Popraw clear plate'em” (user decision 2026-12-14, engine/clearfix.py): the soft edge a model cut off comes back from
the clear plate inside the edge band, only where the object is brighter than what is behind it; off by default; the
corrected result is a version of its own and the switch off shows the model's version again."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine import clearfix as CF  # noqa: E402


def _scene(bg=0.004, fg=0.12, soft=8.0, seed=1):
    """An object with a soft edge on a flat set: (true alpha, model alpha = cut hard 10 px inside the soft end, core,
    beauty, clear plate) – linear, with noise of its own in each plate, the clear plate a little brighter."""
    h, w = 420, 520
    rng = np.random.default_rng(seed)
    d = np.hypot(np.mgrid[:h, :w][0] - 210.0, np.mgrid[:h, :w][1] - 260.0)
    true = np.clip((110 + soft - d) / (2 * soft), 0, 1).astype(np.float32)
    core = d < 104
    model = np.clip(105 - d, 0, 1).astype(np.float32)
    noise = lambda: 1 + 0.03 * rng.standard_normal((h, w, 3)).astype(np.float32)   # noqa: E731
    B = (true[..., None] * fg + (1 - true[..., None]) * bg) * noise()
    C = np.full((h, w, 3), bg * 1.1, np.float32) * noise()
    return true, model, core, B.astype(np.float32), C, d


def test_dark_set_the_cut_soft_edge_comes_back():
    true, model, core, B, C, d = _scene()
    r = CF.correct(model, core, B, C, 40.0, 6.0)
    edge = (d > 104) & (d < 118)
    assert np.abs(model - true)[edge].mean() > 0.3 and np.abs(r - true)[edge].mean() < 0.08
    assert r[d > 125].max() < 0.05 and r[d < 100].min() == 1.0            # no haze outside, nothing eaten inside
    # no darker line where the model's edge meets the restored one: the profile only falls going out
    prof = [float(r[(d >= x) & (d < x + 1)].mean()) for x in range(98, 120)]
    assert all(b <= a + 0.02 for a, b in zip(prof, prof[1:]))
    assert np.array_equal(r[d > 104 + 41], model[d > 104 + 41])          # outside the band: untouched


def test_bright_background_keeps_the_models_result():
    true, model, core, B, C, d = _scene(bg=0.9, fg=0.12)
    assert np.allclose(CF.correct(model, core, B, C, 40.0, 6.0), model, atol=1e-6)


def test_a_matte_lying_on_the_empty_set_is_lowered():
    true, model, core, B, C, d = _scene()
    halo = np.where((d > 122) & (d < 130), 0.5, model).astype(np.float32)
    r = CF.correct(halo, core, B, C, 40.0, 6.0)
    assert r[(d > 123) & (d < 129)].mean() < 0.05


def test_border_of_an_aligned_clear_plate_is_not_compared():
    true, model, core, B, C, d = _scene()
    valid = np.ones(core.shape, bool)
    valid[:, :200] = False
    C[:, :200] = 0
    r = CF.correct(model, core, B, C, 40.0, 6.0, valid)
    assert np.array_equal(r[:, :200], model[:, :200]) and not np.array_equal(r[:, 300:], model[:, 300:])


def test_display_plates_are_linearised_and_exr_left_alone():
    x = np.full((2, 2, 3), 0.5, np.float32)
    assert CF.to_linear(x, "a_####.exr") is x and CF.to_linear(x, "a_####.png")[0, 0, 0] == pytest.approx(0.214, abs=1e-3)


# ----------------------------------------------------------------------------- the switch through the API
@pytest.fixture
def proj(tmp_path, monkeypatch):
    """The synthetic shot + stage 4 with a fake model (its matte = nothing of the edge: zeros)."""
    from engine.pipeline import ObjectPipeline
    from test_videomama import _vmm_handler
    from test_zone_matte import _api_project
    monkeypatch.setattr(ObjectPipeline, "_zone_tracker", lambda self: None)
    app_module, api, shot, pipe, frames, start = _api_project(tmp_path, monkeypatch)
    pipe.client.handlers["SaveImageAdvanced"] = _vmm_handler(tmp_path / "vmm_out", [])
    pipe.client.output_root = tmp_path / "vmm_out"
    monkeypatch.setattr(app_module, "_vmm_status", lambda: {"missing_models": [], "missing_gb": 0, "missing_nodes": [],
                                                            "models": [], "ready": True})
    return app_module, api, shot, pipe, frames, start


def _add_clear(app_module, api, shot, frames, tmp_path, value=0.004):
    p = tmp_path / "clear" / "clear.exr"
    p.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(p), np.full((shot.h, shot.w, 3), value, np.float32))
    r = api.post("/api/project/plate/update", json={"plate_name": "cleanplate", "pattern": str(p)})
    assert r.status_code == 200, r.text


def _tool(pipe):
    return pipe.store.get("obj")["tool"]


def _rj(pipe, run):
    return json.loads((pipe.store.dir("obj") / "runs" / run / "run.json").read_text(encoding="utf-8"))


def test_no_clear_plate_no_switch(proj):
    app_module, api, shot, pipe, frames, start = proj
    assert api.get("/api/object/obj/band").json()["clear_plate"] is False
    r = api.put("/api/object/obj/clear_fix", json={"stage": "videomama", "on": True})
    assert r.status_code == 409 and "clear plate" in r.json()["detail"]
    assert not pipe.store.get("obj").get("clear_fix")
    assert api.put("/api/object/obj/clear_fix", json={"stage": "bogus", "on": True}).status_code == 400


def test_switch_makes_a_version_goes_back_and_follows_the_next_runs(proj, tmp_path):
    from engine.export import run_alpha_loader
    app_module, api, shot, pipe, frames, start = proj
    _add_clear(app_module, api, shot, frames, tmp_path)
    b = api.get("/api/object/obj/band").json()
    assert b["clear_plate"] is True and b["clear_fix"] == {}
    for f in frames:                                                         # the puppet on a dark set
        m = shot.masks[f][..., None]
        cv2.imwrite(shot.plate_pattern.replace("####", f"{f:04d}"), np.repeat(m * 0.3 + (1 - m) * 0.004, 3, axis=2).astype(np.float32))
    od = pipe.store.dir("obj")
    src = api.post("/api/object/obj/videomama").json()["run"]
    assert "clearfix" not in _rj(pipe, src)                                  # off by default
    before = {p.name: p.read_bytes() for p in (od / "runs" / src / "alpha").rglob("*.exr")}
    r = api.put("/api/object/obj/clear_fix", json={"stage": "videomama", "on": True})
    assert r.status_code == 200, r.text
    run = r.json()["runs"][0]
    assert run != src and _tool(pipe)["stage_runs"]["videomama"] == run and _rj(pipe, run)["clearfix"]["source"] == src
    assert {p.name: p.read_bytes() for p in (od / "runs" / src / "alpha").rglob("*.exr")} == before   # the model's version as it was
    st = {s["id"]: s["state"] for s in api.get("/api/object/obj/stages").json()["stages"]}
    assert st["videomama"] == "done"
    a, c = run_alpha_loader(od, src, shot.w, shot.h)(start), run_alpha_loader(od, run, shot.w, shot.h)(start)
    assert not np.array_equal(a, c)
    assert np.array_equal(c, run_alpha_loader(od, run, shot.w, shot.h, sub="alpha_base")(start))   # ViTMatte's base = the corrected one
    # the sliders on the result start from the model's matte, the correction follows
    assert api.put("/api/object/obj/videomama", json={"reach_px": 12}).status_code == 200
    r2 = api.post("/api/object/obj/videomama/refinish").json()["run"]
    rj2 = _rj(pipe, r2)
    assert rj2["clearfix"]["source"] not in (src, run) and _rj(pipe, rj2["clearfix"]["source"])["refinished_from"] == src
    # off = the model's version again, no new one
    n = len(list((od / "runs").glob("v*")))
    off = api.put("/api/object/obj/clear_fix", json={"stage": "videomama", "on": False}).json()
    assert off["runs"] == [rj2["clearfix"]["source"]] and _tool(pipe)["stage_runs"]["videomama"] == off["runs"][0]
    # on again: the corrected version of that source is written over, not piled up
    assert api.put("/api/object/obj/clear_fix", json={"stage": "videomama", "on": True}).json()["runs"] == [r2]
    assert len(list((od / "runs").glob("v*"))) == n


def test_stage3_active_version_qa_and_stage5_on_the_corrected_base(proj, tmp_path):
    app_module, api, shot, pipe, frames, start = proj
    _add_clear(app_module, api, shot, frames, tmp_path)
    assert api.put("/api/object/obj/clear_fix", json={"stage": "matanyone", "on": True}).json()["runs"] == []   # saved for the next run
    r = api.post("/api/object/obj/finalize", json={"stage": "matanyone"})
    assert r.status_code == 200, r.text
    run = r.json()["run"]
    t = _tool(pipe)
    assert t["active_run"] == run == t["stage_runs"]["matanyone"] and _rj(pipe, run)["clearfix"]
    qa = json.loads((pipe.store.dir("obj") / "runs" / run / "qa.json").read_text(encoding="utf-8"))
    assert qa["edge"]["fix_available"] is False
    # stage 5 off: its version does not inherit the base's correction mark
    assert api.put("/api/object/obj/settings", json={"vitmatte_base": "matanyone"}).status_code == 200
    zid = api.post("/api/object/obj/zones/new", json={"mode": "add", "criterion": "matte", "polygon": [], "matting": "chroma",
                   "preset": "hair", "params": {"region": "outline", "temporal": "none"}, "frame": start}).json()["zone"]["zone_id"]
    r = api.post(f"/api/object/obj/zones/{zid}/apply?stage=vitmatte")
    assert r.status_code == 200, r.text
    vm = r.json()["run"]
    assert "clearfix" not in _rj(pipe, vm) and _rj(pipe, vm)["applied_from"] == run
    r = api.put("/api/object/obj/clear_fix", json={"stage": f"zone:{zid}", "on": True})
    assert r.status_code == 200, r.text
    new = r.json()["runs"][0]
    assert _rj(pipe, new)["clearfix"]["source"] == vm
    assert {v for k, v in _tool(pipe)["stage_runs"].items() if k.startswith("vitmatte")} == {new}
    assert _tool(pipe)["active_run"] == new


def test_every_stage_ends_in_the_correction():
    src = (Path(CF.__file__).parent / "pipeline.py").read_text(encoding="utf-8")
    assert src.count("after_stage(self, name") == 6      # stages 3, 4 (+ sliders), 5, 7 (+ sliders)
    js = (Path(CF.__file__).parent.parent / "static" / "bandpoints.js").read_text(encoding="utf-8")
    assert "if (d.clear_plate)" in js and js.count("data-bclear=") == 1
