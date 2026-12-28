# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage Roto (engine/roto.py, engine/roto_fit.py, api/roto.py; docs/PLAN_ROTO_KRZYWE.md, user 2026-12-26 / 27): a matte as
Bezier shapes with the same points in every frame, corrections in key frames, the result as a version."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from engine import roto as R, roto_fit as F   # noqa: E402

W, H, T = 480, 360, 14


def _matte(t, island=True):
    """A turning, bending body with a hole; an island in frames 5-9 only."""
    k = np.zeros((H * 4, W * 4), np.uint8)
    c = np.array([200 + 6 * t, 180 + 8 * np.sin(t / 3)])
    a = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    r = 80 + 22 * np.cos(3 * a + t * 0.05) + 8 * np.cos(2 * a - t * 0.15)
    p = c + np.stack([r * np.cos(a + t * 0.04), 0.9 * r * np.sin(a + t * 0.04)], 1)
    cv2.fillPoly(k, [np.round(p * 4).astype(np.int32)], 255)
    cv2.circle(k, tuple(np.round((c + [10, 0]) * 4).astype(int).tolist()), 24 * 4, 0, -1)
    if island and 5 <= t <= 9:
        cv2.circle(k, (60 * 4, (40 + 3 * t) * 4), 14 * 4, 255, -1)
    return cv2.GaussianBlur(cv2.resize(k, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255, (0, 0), 1.6)


@pytest.fixture
def shot(tmp_path):
    from engine.objects import ObjectStore
    from engine.refine import write_alpha_exr
    st = ObjectStore(tmp_path / "matte_desk")
    od = st.dir("obj")
    od.mkdir(parents=True)
    (od / "object.json").write_text(json.dumps({"name": "obj", "tool": {"stage_runs": {}, "active_run": "v001"}}), encoding="utf-8")
    seg = {"seg_id": "seg01", "first": 1, "last": T, "overlap_in": 0, "overlap_out": 0, "crop": [0, 0, W, W], "pad": [0, 0, 0, W - H],
           "scale_to_1008": 1.0}
    for f in range(1, T + 1):
        a = np.zeros((W, W), np.float32)
        a[:H] = _matte(f)
        write_alpha_exr(od / "runs/v001/alpha/seg01" / f"a_{f:04d}.exr", a)
    (od / "runs/v001/run.json").write_text(json.dumps({"run": "v001", "frames": [1, T], "segments_def": [seg], "created_at": "x"}), encoding="utf-8")
    return st


def _convert(st, **k):
    return R.convert(st, "obj", range(1, T + 1), W, H, source="version", run="v001", workers=1, tol=1.5, **k)


def _iou(a, b):
    a, b = a > 0.5, b > 0.5
    return (a & b).sum() / (a | b).sum()


def test_curves_follow_the_matte_with_the_same_points(shot):
    res = _convert(shot)
    od = shot.dir("obj")
    d = R.load(od)
    body, hole, island = (next(s for s in d["shapes"] if c(s)) for c in (
        lambda s: not s["hole"] and s["first"] == 1, lambda s: s["hole"], lambda s: s["first"] == 5))
    assert len(d["shapes"]) == 3 and res["skipped"] == 0
    assert (body["first"], body["last"]) == (1, T) and (island["first"], island["last"]) == (5, 9)
    assert body["points"] <= 24 and hole["points"] <= 8                         # arcs, not a polyline
    assert abs(body["feather"] / 2.5 - 1.6) < 0.4                               # the softness of the matte's edge, measured
    d["mode"] = "curves"
    c = R.curves(od, d)
    for f in range(1, T + 1):
        a = c.alpha(f, None)
        assert _iou(a, _matte(f)) > 0.975, f
        assert abs(a.sum() / _matte(f).sum() - 1) < 0.02, f                     # no bias in or out
    # the same place of the body keeps its point: steps of a point are the size of the motion, no jumps along the outline
    th = c.m[body["id"]]["theta"][:, :, 0]
    assert np.linalg.norm(np.diff(th, axis=0), axis=2).max() < 25


def test_points_do_not_creep_when_a_limb_appears():
    """User shot sh060, 2026-12-27: the arm hides and comes back - the point on top of the head stayed on no body part."""
    def poly(t):
        k = np.zeros((900, 900), np.uint8)
        x = 300 + 5 * t
        cv2.ellipse(k, (x, 500), (90, 230), 0, 0, 360, 255, -1)
        cv2.circle(k, (x, 230), 70, 255, -1)
        arm = 260 * abs(np.sin(t / 4))                                          # to the right, out and back twice
        cv2.line(k, (x + 60, 420), (int(x + 60 + arm), 470), 255, 46)
        c = cv2.findContours(k, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        return max(c, key=len)[:, 0].astype(np.float64)
    C = F.follow([poly(t) for t in range(24)])
    n = C.shape[1]
    top = np.unwrap([2 * np.pi * np.linalg.norm(c - [300 + 5 * t, 160], axis=1).argmin() / n for t, c in enumerate(C)]) * n / 2 / np.pi
    assert np.abs(top - top[0]).max() <= 2, np.abs(top - top[0]).max()   # samples of ~440


def test_nuke_text_has_a_layer_per_shape_with_its_life():
    """Checked against a render of Nuke 11.1v3, 2026-12-27 (IoU >= 0.998); here the text that gave it."""
    from types import SimpleNamespace
    from engine import roto_nuke as N
    th = np.zeros((4, 3, 3, 2)); th[:, :, :] = np.array([[10, 10], [50, 10], [30, 40]])[None, :, None]
    th[:, :, 2, 0] += 5; th[:, 0, :, 0] += np.arange(4)[:, None]
    shp = [dict(id="s01", name="Głowa 1", hole=False, on=True, first=1, last=4, feather=5.0, points=3, area=9),
           dict(id="s02", name="", hole=True, on=False, first=3, last=4, feather=20.0, points=3, area=2)]
    c = SimpleNamespace(d={"size": [100, 80], "shapes": shp}, at=lambda s, f: th[f - 1], base=lambda s, f: th[f - 1], rest=lambda s, f: th[f - 1])
    t, n = N.nk_text(c, "ROTO_x", "l")
    assert n == {"shapes": 2, "curves": 2, "keys": 6}
    assert t.index("{layer otwor_2 ") < t.index("{layer Glowa_1 ")          # a hole lies on top of its shape
    assert "ltn 1 ltm 4 ltt 4" in t and "bm 12 ltn 3 ltm 4 ltt 4" in t and " vis 0} {curvegroup otwor_2" in t
    assert "{{1 10.5} {2 11.5} {3 12.5} {4 13.5}}" in t and "{1 69.5}" in t     # Nuke: +0.5, y from the bottom
    assert "Blur {" in t and " size 4.72" in t and t.count("{") == t.count("}")


def test_without_corrections_the_result_is_the_source_matte(shot):
    from engine.export import run_alpha_loader
    run = _convert(shot)["run"]
    od = shot.dir("obj")
    a, b = run_alpha_loader(od, "v001", W, H), run_alpha_loader(od, run, W, H)
    for f in (1, 7, T):
        assert np.array_equal(a(f), b(f))
    assert R.run_state(shot, "obj") == (run, True, "")
    rj = json.loads((od / "runs" / run / "run.json").read_text(encoding="utf-8"))
    assert rj["stage"] == "roto" and rj["base_run"] == "v001" and rj["coverage"] == [[1, T]]


def _push(st, f, dx, sid="s01", part=None):
    """The shape's points moved right by dx in frame f and saved, as the editor does."""
    od = st.dir("obj")
    sp = next(s for s in R.shapes_at(od, f)["shapes"] if s["id"] == sid)["spline"]
    for q in sp["pts"][:part]:
        q["p"][0] += dx
    return R.set_key(od, sid, f, spline=sp)


def test_a_key_is_exact_passes_smoothly_and_fades_out(shot):
    _convert(shot)
    od = shot.dir("obj")
    R.set_options(od, reach=3)
    base = R.curves(od)
    assert _push(shot, 5, 10) is None
    _push(shot, 9, 20)
    c = R.curves(od)
    dx = {f: float((c.at("s01", f) - base.base("s01", f))[..., 0].mean()) for f in range(1, T + 1)}
    assert abs(dx[5] - 10) < 0.05 and abs(dx[9] - 20) < 0.05
    v = [dx[f] for f in range(5, 10)]
    assert v == sorted(v) and 10 < dx[7] < 20                                   # between two keys, never beyond them
    assert dx[1] == dx[2] == dx[12] == dx[13] == 0 and 0 < dx[4] < 10 and 0 < dx[11] < 20
    R.set_options(od, reach=0)
    c = R.curves(od)
    assert abs(float((c.at("s01", T) - base.base("s01", T))[..., 0].mean()) - 20) < 1.5   # 0 = the last key stays (it turns with the shape)
    # a key without a correction ends it
    R.set_key(od, "s01", 11, zero=True)
    assert R.curves(od).offset("s01", T) is None


def test_mask_mode_changes_only_the_corrected_place(shot):
    _convert(shot)
    od = shot.dir("obj")
    n = R.load(od)["shapes"][0]["points"]
    _push(shot, 7, 25, part=max(2, n // 5))
    a, src = R.alpha_loader(od)(7), _matte(7)
    ch = np.abs(a - src) > 0.02
    assert ch.any() and not ch[:, :int(np.flatnonzero((src > .5).any(0))[0]) - 30].any()
    k = cv2.dilate(ch.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    assert (~k).mean() > 0.8 and np.abs(a - src)[~k].max() <= 0.021
    # no thin rest of the old edge beside the moved one: the matte stays the same number of pieces
    count = lambda m: cv2.connectedComponents((m > 0.3).astype(np.uint8))[0]   # noqa: E731
    assert count(a) == count(src)


def test_shape_switched_off_leaves_the_matte(shot):
    _convert(shot)
    od = shot.dir("obj")
    isl = next(s["id"] for s in R.load(od)["shapes"] if s["first"] == 5)
    R.set_shape(od, isl, on=False)
    a = R.alpha_loader(od)
    assert a(7)[:120, :100].max() < 0.02 and _matte(7)[:120, :100].max() > 0.9
    assert _iou(a(7), _matte(7, island=False)) > 0.99


def test_copy_correction_or_shape_replace_undo(shot):
    _convert(shot)
    od = shot.dir("obj")
    R.set_options(od, reach=1)
    _push(shot, 3, 12)
    # the correction alone: the shape still follows the picture
    assert R.set_key(od, "s01", 10, copy_from=3) is None
    c = R.curves(od)
    assert np.allclose(c.offset("s01", 10), c.offset("s01", 3), atol=0.02)
    # the shape itself: the same place in the image; the key there is replaced and comes back for Ctrl+Z
    prev = R.set_key(od, "s01", 10, copy_from=3, as_shape=True)
    c = R.curves(od)
    assert np.abs(c.at("s01", 10) - c.at("s01", 3)).max() < 0.05
    assert prev["frame"] == 10
    R.set_key(od, "s01", 10, off=prev["off"])
    assert np.allclose(R.curves(od).offset("s01", 10), R.curves(od).offset("s01", 3), atol=0.02)
    assert R.delete_key(od, "s01", 10)["frame"] == 10 and R.delete_key(od, "s01", 10) is None
    R.set_shape(od, "s01", lock=True)
    with pytest.raises(ValueError, match="zablokowany"):
        R.set_key(od, "s01", 4, zero=True)
    with pytest.raises(ValueError, match="nie ma w klatce"):
        R.set_key(od, next(s["id"] for s in R.load(od)["shapes"] if s["first"] == 5), 12, zero=True)


def test_stale_after_a_correction_then_saved_old_version_gone(shot):
    r1 = _convert(shot)["run"]
    od = shot.dir("obj")
    _push(shot, 5, 10)
    run, ok, why = R.run_state(shot, "obj")
    assert run == r1 and not ok and "Zapisz wynik" in why and R.only_unsaved(shot, "obj")
    r2 = R.write_run(shot, "obj")
    assert R.run_state(shot, "obj") == (r2, True, "") and not (od / "runs" / r1).exists() and (od / "runs/v001").exists()
    from engine.export import run_alpha_loader
    assert np.abs(run_alpha_loader(od, r2, W, H)(5) - np.clip(R.alpha_loader(od)(5), 0, 1)).max() < 1e-3


def test_changed_source_only_marks_and_a_new_conversion_carries_corrections(shot):
    _convert(shot)
    od = shot.dir("obj")
    R.set_shape(od, "s01", name="Tułów")
    _push(shot, 6, 15)
    want = R.curves(od).alpha(6, lambda f: _matte(f))
    rj = od / "runs/v001/run.json"
    rj.write_text(rj.read_text(encoding="utf-8").replace('"x"', '"later"'), encoding="utf-8")
    run, ok, why = R.run_state(shot, "obj")
    assert run and not ok and "zmieniona" in why and not R.only_unsaved(shot, "obj")
    assert R.load(od)["shapes"][0]["keys"]                                      # nothing erased
    res = R.convert(shot, "obj", range(1, T + 1), W, H, source="version", run="v001", workers=1, tol=4.0)   # other points
    d = R.load(od)
    assert res["kept_keys"] == 1 and res["lost_keys"] == 0 and d["shapes"][0]["name"] == "Tułów"
    assert _iou(R.curves(od).alpha(6, lambda f: _matte(f)), want) > 0.985
    assert (od / "roto/previous/roto.json").exists()


def test_held_frames_one_shape_one_key_for_the_group(shot, monkeypatch):
    from engine import held
    monkeypatch.setattr(held, "object_pictures", lambda od: held.Pictures([[4, 6]]))
    run = _convert(shot)["run"]
    od = shot.dir("obj")
    names = sorted(p.name for p in (od / "runs" / run / "alpha/seg01").iterdir())
    assert "a_0004.exr" in names and "a_0005.exr" not in names and len(names) == T - 2
    _push(shot, 6, 10)
    c = R.curves(od)
    assert np.array_equal(c.at("s01", 4), c.at("s01", 6)) and c.key_frame("s01", 5) == 6
    prev = _push(shot, 4, 5)                                                    # another copy: the same key, not a second one
    assert prev["frame"] == 6 and list(R.load(od)["shapes"][0]["keys"]) == ["6"]
    assert R.delete_key(od, "s01", 5)["frame"] == 6 and not R.load(od)["shapes"][0]["keys"]


def test_spline_format_round_trip_and_refusals():
    th = np.random.default_rng(1).uniform(0, 100, (6, 3, 2))
    assert np.abs(F.from_spline(F.to_spline(th)) - th).max() < 0.011
    from engine.curves import sample
    xy = sample(F.to_spline(th))[0]                                             # the program's own curve module draws the same curve
    d = np.linalg.norm(xy[:, None] - 0.5 - F.draw(th, 64)[None], axis=2)
    assert d.min(1).max() < 2.0
    with pytest.raises((ValueError, KeyError, TypeError)):
        F.from_spline({"pts": [{"p": [0, 0], "in": [0, float("nan")], "out": [0, 0]}]})


def test_api_convert_key_save_export(tmp_path, monkeypatch):
    from engine.pipeline import ObjectPipeline
    from test_zone_matte import _api_project
    monkeypatch.setattr(ObjectPipeline, "_zone_tracker", lambda self: None)
    app_module, api, shot_, pipe, frames, start = _api_project(tmp_path, monkeypatch)
    monkeypatch.setattr(R, "_follow_and_fit", lambda t, tol, w, _f=R._follow_and_fit: _f(t, tol, 1))
    u = "/api/object/obj/roto"
    assert api.get(u).json()["ready"] is False and api.get(f"{u}/curves/{start}").status_code == 400
    r = api.post(f"{u}/convert", json={"source": "core"})
    assert r.status_code == 200, r.text
    d = r.json()["info"]
    s0 = d["shapes"][0]
    assert d["run_ok"] and d["source"]["source"] == "core" and s0["points"] >= 4
    st = api.get("/api/object/obj/stages").json()
    assert next(s for s in st["steps"] if s["id"] == "roto")["state"] == "done" and st["stage_runs"]["roto"] == d["run"]
    sp = api.get(f"{u}/curves/{start}").json()["shapes"][0]["spline"]
    for q in sp["pts"]:
        q["p"][0] += 6
    r = api.put(f"{u}/shapes/{s0['id']}/keys/{start}", json={"spline": sp})
    assert r.status_code == 200 and r.json()["prev"] is None and r.json()["info"]["shapes"][0]["keys"] == [start]
    assert next(s for s in api.get("/api/object/obj/stages").json()["steps"] if s["id"] == "roto")["state"] == "stale"
    png = api.get(f"{u}/frame/{start}")
    assert png.status_code == 200 and png.headers["content-type"] == "image/png"
    assert api.put(f"{u}/shapes/{s0['id']}/keys/{start}", json={"spline": {"pts": sp["pts"][1:]}}).status_code == 400
    assert api.put(f"{u}/shapes/nope", json={"on": False}).status_code == 404
    # the export takes the corrections although nobody pressed „Zapisz wynik”
    r = api.post("/api/export", json={"objects": ["obj"], "source": "roto", "format": "exr"})
    assert r.status_code == 200, r.text
    i = api.get(u).json()
    assert i["run_ok"] and r.json()["runs"]["obj"] == i["run"] != d["run"]
    assert next(s for s in api.get("/api/object/obj/stages").json()["steps"] if s["id"] == "export")["state"] == "done"
    for prog, end in (("nuke", ".nk"), ("nuke_all", ".nk"), ("ae", ".jsx"), ("fusion", ".setting")):
        r = api.post(f"{u}/export", json={"program": prog})
        assert r.status_code == 200 and r.json()["path"].endswith(end) and Path(r.json()["path"]).stat().st_size > 500, r.text
    assert api.post(f"{u}/export").status_code == 200 and api.post(f"{u}/export", json={"program": "x"}).status_code == 400
    r = api.post(f"{u}/shapes/{s0['id']}/split", json={"a": 0, "b": s0["points"] // 2, "frame": start})
    assert r.status_code == 200 and r.json()["new"] in [s["id"] for s in r.json()["info"]["shapes"]], r.text
    assert len(api.post(f"{u}/unsplit").json()["shapes"]) == len(d["shapes"]) and api.post(f"{u}/unsplit").status_code == 400
    r = api.post(f"{u}/shapes/{s0['id']}/points", json={"after": 1, "t": 0.4}).json()
    assert r["point"] == 2 and r["info"]["shapes"][0]["points"] == s0["points"] + 1
    assert api.post(f"{u}/undo_points", json={"token": r["token"]}).json()["shapes"][0]["points"] == s0["points"]
    assert api.post(f"{u}/undo_points", json={"token": r["token"]}).status_code == 400
    sp["pts"][0]["p"][0] += 9
    r = api.put(f"{u}/shapes/{s0['id']}/spans", json={"frame": start, "spline": sp, "a": start, "b": start}).json()
    assert r["prev"] == [] and len(r["info"]["shapes"][0]["spans"]) == 1
    assert api.put(f"{u}/shapes/{s0['id']}/spans", json={"remove": 0}).json()["info"]["shapes"][0]["spans"] == []
    assert api.put(f"{u}/shapes/{s0['id']}/spans", json={}).status_code == 400
    monkeypatch.setattr(app_module, "_roto_pose", lambda: (_ for _ in ()).throw(RuntimeError("Brak wag Sapiens2-pose-0.4B")))
    r = api.post(f"{u}/convert", json={"source": "core", "parts": True})
    assert r.status_code == 409 and "Sapiens2-pose" in r.text
    r = api.delete(f"{u}/shapes/{s0['id']}/keys/{start}")
    assert r.json()["prev"]["frame"] == start and r.json()["info"]["shapes"][0]["keys"] == []


def _c(d, at):
    from types import SimpleNamespace
    from engine import held
    return SimpleNamespace(d=d, at=at, P=held.Pictures([]))


def test_softness_of_single_points_is_a_correction(shot):
    _convert(shot)
    od = shot.dir("obj")
    s = R.load(od)["shapes"][0]
    assert len(s["measured"]) == s["points"] and R.alpha_loader(od)(7) is not None
    sig0 = R.sig(R.load(od))
    src = R.alpha_loader(od)(7)
    R.set_shape(od, "s01", feather=30, points=[0, 1])
    d = R.load(od)
    assert d["shapes"][0]["soft"][:3] == [30, 30, None] and d["shapes"][0]["feather"] == s["feather"] and R.sig(d) != sig0
    ch = np.abs(R.alpha_loader(od)(7) - src) > 0.12                             # mask + corrections: only round those points
    p = R.curves(od).at("s01", 7)[:, 0]
    ys, xs = np.nonzero(ch)
    assert ch.any() and np.linalg.norm(p[[0, 1]][:, None] - np.stack([xs, ys], 1)[None], axis=2).min(0).max() < 130
    R.set_shape(od, "s01", soft="measured")                                     # as the matte has it: nothing to correct
    assert np.array_equal(R.alpha_loader(od)(7), src)
    R.set_shape(od, "s01", widths=[])
    assert R.sig(R.load(od)) == sig0
    with pytest.raises(ValueError, match="punktów"):
        R.set_shape(od, "s01", feather=5, points=[999])


def test_split_gives_two_overlapping_shapes_and_comes_back(shot):
    _convert(shot)
    od = shot.dir("obj")
    _push(shot, 5, 10)
    R.set_options(od, mode="curves")
    was, before = R.load(od), R.curves(od).alpha(5, None)
    n = was["shapes"][0]["points"]
    new = R.split(od, "s01", 1, n // 2 + 1, 5)
    d = R.load(od)
    a, b = (next(s for s in d["shapes"] if s["id"] == i) for i in ("s01", new))
    assert a["points"] + b["points"] == n + 2 and list(a["keys"]) == list(b["keys"]) == ["5"]
    assert _iou(R.curves(od).alpha(5, None), before) > 0.995                     # no gap, the correction still there
    for bad in ((0, 1), (0, 99)):
        with pytest.raises(ValueError):
            R.split(od, "s01", *bad, 5)
    res = _convert(shot)                                                        # the cut is made again on the new curves
    assert len(R.load(od)["shapes"]) == len(d["shapes"]) and res["lost_keys"] == 0
    with pytest.raises(ValueError):
        R.unsplit(od)
    k = len(R.load(od)["shapes"])
    made = R.load(od)["made"]
    s = R.load(od)["shapes"][0]
    R.split(od, s["id"], 0, s["points"] // 2, 5)
    R.unsplit(od)
    assert len(R.load(od)["shapes"]) == k and R.load(od)["made"] == made


def _figure(t):
    """A standing person as thick bones, with the joints Sapiens2-pose gives."""
    from engine.roto_parts import HAND, J
    x = 220 + 3 * t
    q = dict(l_sho=(x + 34, 110), r_sho=(x - 34, 110), l_elb=(x + 70, 150), r_elb=(x - 70, 150), l_wri=(x + 100, 190), r_wri=(x - 100, 190 - 2 * t),
             l_hip=(x + 22, 205), r_hip=(x - 22, 205), l_kne=(x + 26, 265), r_kne=(x - 26, 265), l_ank=(x + 28, 325), r_ank=(x - 28, 325))
    K = np.zeros((308, 2), np.float32)
    K[:5] = (x, 70)
    K[15:21] = (x, 330)
    K[HAND["l"]], K[HAND["r"]] = q["l_wri"], q["r_wri"]
    for k, v in q.items():
        K[J[k]] = v
    m = np.zeros((H, W), np.uint8)
    line = lambda a, b, r: cv2.line(m, tuple(map(int, q[a])), tuple(map(int, q[b])), 255, r)   # noqa: E731
    cv2.fillPoly(m, [np.array([q["l_sho"], q["r_sho"], q["r_hip"], q["l_hip"]], np.int32)], 255)
    for s in "lr":
        line(f"{s}_sho", f"{s}_elb", 20); line(f"{s}_elb", f"{s}_wri", 16); line(f"{s}_hip", f"{s}_kne", 34); line(f"{s}_kne", f"{s}_ank", 26)
    cv2.line(m, (x, 70), (x, 115), 255, 24)
    cv2.circle(m, (x, 66), 26, 255, -1)
    return cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 1.2), K


def test_body_parts_cover_the_matte_and_keep_corrections(shot, monkeypatch):
    from engine import export
    from engine.roto_parts import BODY
    monkeypatch.setattr(export, "run_alpha_loader", lambda od, run, w, h: (lambda f: _figure(f)[0]))
    monkeypatch.setattr(R, "run_alpha_loader", lambda od, run, w, h: (lambda f: _figure(f)[0]), raising=False)
    _convert(shot)
    od = shot.dir("obj")
    R.set_options(od, mode="curves")
    _push(shot, 5, 14)
    want = R.curves(od).alpha(5, None)
    pose = (lambda f: f, lambda pic, m: (_figure(pic)[1], np.ones(308, np.float32)))
    res = _convert(shot, pose=pose)
    d = R.load(od)
    assert d["parts"] and {s.get("part") for s in d["shapes"]} >= set(BODY) and res["kept_keys"] == 1
    c = R.curves(od)
    assert min(_iou(c._fill(f, c.base, True), _figure(f)[0]) for f in range(1, T + 1)) > 0.95
    assert _iou(c.alpha(5, None), want) > 0.95                                  # the correction of the whole matte, now on its parts
    legs = next(s for s in d["shapes"] if s.get("part") == "legs")
    R.split(od, legs["id"], 1, legs["points"] // 2 + 1, 5)
    n = len(R.load(od)["shapes"])
    assert _convert(shot, pose=pose)["lost_keys"] == 0 and len(R.load(od)["shapes"]) == n     # the user's cut again
    with pytest.raises(ValueError, match="postaci"):
        _convert(shot, pose=(lambda f: f, lambda pic, m: (_figure(pic)[1], np.full(308, 0.05, np.float32))))
    assert R.load(od)["parts"]                                                  # refused: the old curves are untouched


def _hand(t, hidden=False):
    """A right hand from the bottom of the picture, its fingers spread, with the joints and scores Sapiens2-pose gives."""
    from engine.roto_fingers import FIRST, WRIST
    K, S, m = np.zeros((308, 2), np.float32), np.full(308, 0.05, np.float32), np.zeros((H, W), np.uint8)
    w = np.array([230.0 + 2 * t, 270.0])
    a = FIRST["r"]
    K[WRIST["r"]], S[a:a + 21] = w, 0.5 if hidden else 0.95
    for q, (ang, r0, ln) in enumerate(((-62, 45, 75), (-24, 95, 85), (-6, 100, 95), (12, 95, 85), (30, 88, 65))):
        d = np.array([np.sin(np.radians(ang)), -np.cos(np.radians(ang))])
        for i, k in enumerate((1.0, 0.7, 0.4, 0.0)):
            K[a + 4 * q + i] = w + d * (r0 + ln * k)
        cv2.line(m, tuple(map(int, w)), tuple(map(int, w + d * (r0 + ln))), 255, 20)
        cv2.line(m, tuple(map(int, w)), tuple(map(int, w + d * r0 * 0.9)), 255, 34)
    cv2.line(m, tuple(map(int, w)), (int(w[0]), H + 20), 255, 50)
    return cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 1.2), K, S


def test_fingers_are_shapes_of_their_own_and_a_hidden_hand_is_not_split(shot, monkeypatch):
    from engine import export, roto_fingers as FI
    monkeypatch.setattr(export, "run_alpha_loader", lambda od, run, w, h: (lambda f: _hand(f)[0]))
    od, pose = shot.dir("obj"), (lambda f: f, lambda pic, m: _hand(pic)[1:])
    res = _convert(shot, pose=pose, parts=False, fingers=True)
    d = R.load(od)
    by = {s.get("part"): s for s in d["shapes"]}
    assert res["hands"] == 1 and d["fingers"] and not d["parts"]
    assert {f"{n}_r" for n in FI.NAMES} | {"palm_r", None} == set(by)            # None = the forearm, no crumbs beside it
    assert sum(s.get("part") is None for s in d["shapes"]) == 1 and all((s["first"], s["last"]) == (1, T) for s in d["shapes"])
    c = R.curves(od)
    assert min(_iou(c._fill(f, c.base, True), _hand(f)[0]) for f in (1, 6, T)) > 0.95
    for q, n in enumerate(FI.NAMES):                                            # each on its own finger, on no other tip
        p = R.F.draw(c.base(by[n + "_r"]["id"], 6)).astype(np.float32)[:, None]
        inside = [cv2.pointPolygonTest(p, tuple(map(float, _hand(6)[1][21 + 4 * k + 1])), False) > 0 for k in range(5)]
        assert inside == [k == q for k in range(5)], n
    with pytest.raises(ValueError, match="dłoni"):
        _convert(shot, pose=(lambda f: f, lambda pic, m: _hand(pic, True)[1:]), parts=False, fingers=True)
    # hidden for a while: one shape there; a short doubt changes nothing; a thumb less sure than the others lies under them
    K, S = (np.array([_hand(t)[i] for t in range(30)], np.float64) for i in (1, 2))
    S[10:20, 21:42], S[25:27, 21:42], S[:5, 21:24] = 0.5, 0.5, 0.8
    v = FI.hands(K, S, 1.5)["r"]
    assert (~v["on"]).nonzero()[0].tolist() == list(range(10, 20)) and v["under"][0] == 1 and v["under"][8] == 0
    assert FI.hands(K, S, 12.0) == {}                                            # fingers thinner than the accuracy allows


@pytest.mark.parametrize("mode", ["mask", "curves"])
def test_the_matte_while_dragging_is_the_one_the_key_gives(shot, mode):
    _convert(shot)
    od = shot.dir("obj")
    R.set_options(od, mode, None)
    sid = R.load(od)["shapes"][0]["id"]
    before = R.load(od)
    for step in (6.0, 14.0, 9.0):                       # the drag: every picture from the newest curve, nothing written
        th = R.curves(od).base(sid, 5).copy()
        th[1] += step
        sp = R.F.to_spline(th)
        live = R.live_alpha(od, 5, sid, sp)
    assert R.load(od) == before
    R.set_key(od, sid, 5, spline=sp)
    a = R.alpha_loader(od)(5)
    assert np.abs(live - a).max() < 1e-3
    half = R.live_alpha(od, 5, sid, sp, 0.5)              # on the screen a 4K matte is half as large
    assert half.shape == (H // 2, W // 2) and _iou(half, cv2.resize(a, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)) > 0.985


def test_a_finger_cut_in_two_stays_the_same_piece():
    from engine.roto_parts import _same_piece
    piece = lambda x, area: {"pts": np.array([[x, 0.0], [x + 10, 0], [x + 10, 10], [x, 10]]), "area": area}      # noqa: E731
    # the larger one changes from picture to picture (400 / 380), 90 px apart
    run = [[piece(100, 400), piece(190, 380)] if t % 3 else [piece(190, 400), piece(100, 380)] for t in range(12)]
    x = [o["pts"][0, 0] for o in _same_piece(run)]
    assert len(set(x)) == 1
    assert [o["area"] for o in _same_piece([[piece(5, 9)], [piece(6, 8)]])] == [9, 8]


def test_nuke_has_only_our_keys(shot):
    """Rendered in Nuke 11.1v3, 2026-12-27: the same picture as with a key in every frame; here the numbers behind it."""
    import re
    from engine import roto_nuke as N
    _convert(shot)
    od = shot.dir("obj")
    R.set_options(od, reach=3)
    _push(shot, 6, 10)
    sp = next(s for s in R.shapes_at(od, 9)["shapes"] if s["id"] == "s01")["spline"]
    sp["pts"][0]["p"][0] += 7
    R.set_span(od, "s01", 9, sp, 8, None)                                       # a range of frames makes no keys of its own
    c = R.curves(od)
    t, n = N.nk_text(c, "R", "l", every=False)
    k = [s["id"] for s in reversed(c.d["shapes"])].index("s01")
    m = re.search(r'"=curve\\ \+\\ this\.(m%d_0cx)" \{([^=]*?)\}\}' % k, t)
    keys = [(int(a), float(b)) for a, b in re.findall(r"\{(\d+) (-?[\d.]+) 0 1 0 1 16\}", m.group(2) + "}")]
    assert [k for k, _ in keys] == [3, 6, 9] and n["keys"] == 3 + 2             # key and both ends of its fading; the others: one
    rest = [float(v) for v in re.search(r"\n %s \{\{curve x1 ([^}]*)\}\}" % m.group(1), t).group(1).split()]
    got = N.passage([k for k, _ in keys], np.array([v for _, v in keys]), np.arange(1, T + 1)) + rest
    assert np.abs(got - [c.at("s01", f)[0, 0, 0] + 0.5 for f in range(1, T + 1)]).max() < 0.011 and rest[5] == 0
    assert "md_key" in t and t.count("addUserKnob {7 ") == len(set(re.findall(r"this\.(m\d+_\w+)", t)))
    for code in (N.CODE, N.PRESS, N.AUTO, N.CHECK):
        compile(code, "node", "exec")
    data = json.loads(json.loads(re.search(r"\n md_dane (.*)", t).group(1).replace("\\[", "[")))
    at = next(d for d in data.values() if d["p"] == f"m{k}_")["at"]["0cx"]      # the matte's own place at the keys, without the push
    assert np.abs(np.array(at) - [c.rest("s01", f)[0, 0, 0] + 0.5 for f in (3, 6, 9)]).max() < 0.011 and abs(at[1] - keys[1][1]) > 5


def test_after_effects_and_fusion_texts(shot):
    import shutil
    import subprocess
    from engine import roto_apps as A
    _convert(shot)
    od = shot.dir("obj")
    _push(shot, 6, 10)
    R.set_shape(od, "s01", feather=30, points=[0])
    c = R.curves(od)
    js = A.jsx_text(c, "ROTO_obj", "l")
    data = json.loads(js[js.index("var S = ") + 8:js.index(";\n  var comp")])
    assert [x["m"] for x in data] == ["ADD", "SUBTRACT", "ADD"] and len(data[0]["k"]) == T and data[0]["e"][0] > 20 and data[0]["e"][1] == 0
    v = np.array(data[1]["k"][3][1])
    assert np.abs(v - c.at(c.d["shapes"][1]["id"], 4)[:, 0] - 0.5).max() < 0.011
    if shutil.which("node"):
        f = od / "x.cjs"
        f.write_text(js, encoding="utf-8")
        assert subprocess.run(["node", "--check", str(f)]).returncode == 0
    fu, n = A.fusion_text(c, "ROTO_obj")
    assert n == 3 and fu.count("{") == fu.count("}") and fu.count("= PolylineMask {") == 3 and fu.count('"Subtract"') == 1
    import re
    x, y = map(float, re.search(r"X = (\S+), Y = (\S+),", fu).groups())
    p = c.at("s01", 1)[0, 0]
    assert abs((x + 0.5) * W - 0.5 - p[0]) < 0.01 and abs((0.5 - y) * H - 0.5 - p[1]) < 0.01


def test_editor_box_selection_moves_the_group():
    import shutil
    import subprocess
    if not shutil.which("node"):
        pytest.skip("node not installed")
    code = """
    const L = {}; global.window = { addEventListener: (n, f) => { L[n] = f; }, removeEventListener() {} };
    const ctx = new Proxy({}, { get: () => () => {}, set: () => true });
    const cv = { width: 200, height: 200, getContext: () => ctx, getBoundingClientRect: () => ({ left: 0, top: 0, width: 200, height: 200 }), addEventListener: (n, f) => { L[n] = f; }, removeEventListener() {} };
    const M = require(%s);
    const sp = M.fromPoints([[20, 20], [100, 20], [100, 100], [20, 100]], true); let saved = 0;
    const ed = new M.Editor({ canvas: cv, fixed: true, box: () => 'a', toScreen: (p) => p, toImage: (x, y) => [x, y], layers: () => [{ id: 'a', spline: sp }], onChange: (i, s, fin) => { saved += fin; } });
    const ev = (x, y, o = {}) => ({ button: 0, clientX: x, clientY: y, preventDefault() {}, stopPropagation() {}, stopImmediatePropagation() {}, ...o });
    const drag = (a, b, o) => { L.mousedown(ev(...a, o)); L.mousemove(ev(...b, o)); L.mouseup(); };
    const out = [];
    drag([90, 5], [120, 120]); out.push(ed.selected('a'));
    drag([100, 20], [110, 25]); out.push(sp.pts.map((q) => q.p));
    L.mousedown(ev(20, 20, { shiftKey: true })); L.mouseup(); out.push(ed.selected('a'));
    drag([5, 5], [30, 30], { altKey: true }); out.push(ed.selected('a'));
    L.mousedown(ev(60, 60)); L.mouseup(); out.push(ed.selected('a'));
    console.log(JSON.stringify(out));""" % json.dumps((ROOT / "static/curves.js").as_posix())
    r = subprocess.run(["node", "-e", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    box, moved, plus, alt, none = json.loads(r.stdout)
    assert box == [1, 2] and moved == [[20, 20], [110, 25], [110, 105], [20, 100]] and plus == alt == [0, 1, 2] and none == []


def test_points_added_and_taken_out_in_every_frame(shot):
    """User decision 2026-12-28: a new point changes no shape in any frame, corrections and softness go with it; Ctrl+Z."""
    _convert(shot)
    od = shot.dir("obj")
    s = R.load(od)["shapes"][0]
    sid, P = s["id"], s["points"]
    sp = R.shapes_at(od, 4)["shapes"][0]["spline"]
    sp["pts"][2]["p"][0] += 25
    R.set_key(od, sid, 4, spline=sp)
    R.set_shape(od, sid, feather=20, points=[2])
    before, d0 = {f: F.draw(R.curves(od).at(sid, f), 200) for f in (1, 4, 7, T)}, R.load(od)
    r = R.edit_points(od, sid, after=P - 1, t=0.3)
    r2 = R.edit_points(od, sid, after=2, t=0.6)
    s1 = R.load(od)["shapes"][0]
    assert (r["point"], r2["point"], s1["points"]) == (P, 3, P + 2) and len(s1["soft"]) == len(s1["measured"]) == P + 2 and 0 < s1["soft"][3] < 20
    c = R.curves(od)
    for f, was in before.items():
        assert F.dist(F.draw(c.at(sid, f), 200), was).max() < 0.35, f
    with pytest.raises(ValueError):
        R.undo_points(od, r["token"])                                           # not the last one
    # taking the same point out again is the exact opposite
    r3 = R.edit_points(od, sid, remove=3)
    for f, was in before.items():
        assert F.dist(F.draw(R.curves(od).at(sid, f), 200), was).max() < 0.5, f
    for x in (r3, r2, r):
        R.undo_points(od, x["token"])
    d = R.load(od)
    assert R.sig(d) == R.sig(d0) and d["shapes"][0]["keys"] == d0["shapes"][0]["keys"]
    assert F.dist(F.draw(R.curves(od).at(sid, 7), 200), before[7]).max() < 1e-3
    while R.load(od)["shapes"][0]["points"] > 3:
        R.edit_points(od, sid, remove=0)
    with pytest.raises(ValueError):
        R.edit_points(od, sid, remove=0)


def test_a_correction_of_all_frames(shot):
    """The same point moved in every frame, no key, no fading out; keys stand on top; kept by a new conversion and in Nuke."""
    from engine import roto_nuke as N
    _convert(shot)
    od = shot.dir("obj")
    sid = R.load(od)["shapes"][0]["id"]
    base = {f: R.curves(od).at(sid, f) for f in range(1, T + 1)}
    sig0 = R.sig(R.load(od))
    sp = R.shapes_at(od, 3)["shapes"][0]["spline"]
    sp["pts"][1]["p"][1] -= 30
    live = R.live_alpha(od, 3, sid, sp)
    assert R.set_span(od, sid, 3, sp) == []
    c = R.curves(od)
    assert np.abs(c.alpha(3, lambda f: _matte(f)) - live).max() < 0.02
    for f in range(1, T + 1):
        m = np.linalg.norm(c.at(sid, f) - base[f], axis=2)
        assert m[1].min() > 25 and np.delete(m, 1, 0).max() == 0, f              # this point everywhere, the others nowhere
    assert R.load(od)["shapes"][0]["keys"] == {} and R.sig(R.load(od)) != sig0
    sp = R.shapes_at(od, 9)["shapes"][0]["spline"]
    sp["pts"][4]["p"][0] += 12
    R.set_key(od, sid, 9, spline=sp)
    c = R.curves(od)
    assert np.abs(c.at(sid, 9)[4, 0] - base[9][4, 0] - [12, 0]).max() < 0.05 and np.linalg.norm(c.at(sid, 9)[1, 0] - base[9][1, 0]) > 25
    assert np.abs(np.array(R.load(od)["shapes"][0]["keys"]["9"]["off"])[1]).max() < 0.05      # the key holds only its own change
    s = c.d["shapes"][0]
    n = N.runs(c, s)[0]
    assert np.allclose(n[1][0], c.at(sid, 1)) and N.key_frames(c, s, 1, T) == [1, 9]
    was = c.at(sid, 13)
    _convert(shot)
    again = R.load(od)["shapes"][0]
    assert len(again["spans"]) == 1 and np.abs(R.curves(od).at(sid, 13) - was).max() < 1.5
    prev = R.drop_span(od, sid, 0)
    assert prev == again["spans"] and not R.load(od)["shapes"][0]["spans"]
    assert R.put_spans(od, sid, prev) == [] and R.load(od)["shapes"][0]["spans"] == prev


def test_a_correction_of_a_range_of_frames(shot):
    """User 2026-12-28: from a frame on / between two frames; outside it fades over „Zanik”, 0 = ends at once."""
    _convert(shot)
    od = shot.dir("obj")
    sid = R.load(od)["shapes"][0]["id"]
    base = {f: R.curves(od).at(sid, f) for f in range(1, T + 1)}

    def push(f, a, b, dx=20):
        sp = next(s for s in R.shapes_at(od, f)["shapes"] if s["id"] == sid)["spline"]
        sp["pts"][1]["p"][0] += dx
        return R.set_span(od, sid, f, sp, a, b)

    def moved():
        c = R.curves(od)
        return [round(float(np.linalg.norm(c.at(sid, f)[1, 0] - base[f][1, 0])), 1) for f in range(1, T + 1)]
    R.set_options(od, reach=0)
    push(9, 8, T)
    assert [m > 15 for m in moved()] == [f >= 8 for f in range(1, T + 1)] and R.load(od)["shapes"][0]["spans"][0]["b"] is None
    push(11, 8, T)                                                              # the same range: one correction, twice as large
    s = R.load(od)["shapes"][0]
    assert len(s["spans"]) == 1 and moved()[10] > 35
    with pytest.raises(ValueError, match="poza zakresem"):
        push(7, 8, T)
    push(3, 2, 4)
    R.set_options(od, reach=3)
    m = moved()
    assert m[0] < m[1] and m[3] > m[4] > 0 and len(R.load(od)["shapes"][0]["spans"]) == 2
    assert push(6, 1, T)[0]["a"] == 8 and R.load(od)["shapes"][0]["spans"][-1]["a"] is None      # the whole shot


def test_editor_tools_tangent_add_remove():
    import shutil
    import subprocess
    if not shutil.which("node"):
        pytest.skip("node not installed")
    code = """
    const L = {}; global.window = { addEventListener: (n, f) => { L[n] = f; }, removeEventListener() {} };
    const ctx = new Proxy({}, { get: () => () => {}, set: () => true });
    const cv = { width: 200, height: 200, getContext: () => ctx, getBoundingClientRect: () => ({ left: 0, top: 0, width: 200, height: 200 }), addEventListener: (n, f) => { L[n] = f; }, removeEventListener() {} };
    const M = require(%s);
    const sp = M.fromPoints([[20, 20], [100, 20], [100, 100], [20, 100]], true); let tool = 'tangent', got = [];
    const ed = new M.Editor({ canvas: cv, fixed: true, tool: () => tool, box: () => 'a', toScreen: (p) => p, toImage: (x, y) => [x, y], layers: () => [{ id: 'a', spline: sp }], onAdd: (...a) => got.push(a), onRemove: (...a) => got.push(a) });
    const ev = (x, y, o = {}) => ({ button: 0, clientX: x, clientY: y, preventDefault() {}, stopPropagation() {}, stopImmediatePropagation() {}, ...o });
    const drag = (a, b, o) => { L.mousedown(ev(...a, o)); if (b) L.mousemove(ev(...b, o)); L.mouseup(); };
    const out = [], P = sp.pts, snap = () => out.push(JSON.parse(JSON.stringify(P[1])));
    drag([100, 20], [130, 30]); snap();
    drag([100, 20], [70, 10]); snap();
    drag([130, 30], [150, 60]); snap();
    drag([100, 20]); snap();
    tool = 'remove'; drag([100, 100]); drag([60, 60]);
    tool = 'add'; drag([11, 60]); drag([60, 60]);
    console.log(JSON.stringify([out, got, P.length]));""" % json.dumps((ROOT / "static/curves.js").as_posix())
    r = subprocess.run(["node", "-e", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    (pull, back, broken, corner), calls, n = json.loads(r.stdout)
    assert (pull["p"], pull["in"], pull["out"], pull["cusp"]) == ([100, 20], [-30, -10], [30, 10], False)
    assert (back["in"], back["out"]) == (pull["in"], pull["out"])                # against the curve's way: no loop
    assert (broken["in"], broken["out"], broken["cusp"]) == ([-30, -10], [50, 40], True)
    assert corner["in"] == corner["out"] == [0, 0] and corner["cusp"] and n == 4
    assert calls[0] == ["a", 2] and calls[1][:2] == ["a", 3] and 0 < calls[1][2] < 1 and len(calls) == 2


def test_editor_frame_scales_and_turns_the_selected_points():
    """Side = its own direction, corner = in proportion, Shift = freely / by 15 degrees, Ctrl = about the middle (tried with a mouse 2026-12-28)."""
    import shutil
    import subprocess
    if not shutil.which("node"):
        pytest.skip("node not installed")
    code = """
    const L = {}; global.window = { addEventListener: (n, f) => { L[n] = f; }, removeEventListener() {} };
    const ctx = new Proxy({}, { get: () => () => {}, set: () => true });
    const cv = { width: 200, height: 200, getContext: () => ctx, getBoundingClientRect: () => ({ left: 0, top: 0, width: 200, height: 200 }), addEventListener: (n, f) => { L[n] = f; }, removeEventListener() {} };
    const M = require(%s);
    let sp;
    const ed = new M.Editor({ canvas: cv, fixed: true, tool: () => 'edit', box: () => 'a', toScreen: (p) => p, toImage: (x, y) => [x, y], layers: () => [{ id: 'a', spline: sp }] });
    const ev = (x, y, o = {}) => ({ button: 0, clientX: x, clientY: y, preventDefault() {}, stopPropagation() {}, stopImmediatePropagation() {}, ...o });
    const go = (a, b, o) => {
      sp = M.fromPoints([[20, 20], [100, 20], [100, 100], [20, 100]], true); ed.pick('a', [0, 1, 2, 3]);      // the frame: 4-116
      L.mousedown(ev(...a, o)); L.mousemove(ev(...b, o)); L.mouseup(ev(...b, o));
      return sp.pts.map((q) => q.p.map((v) => +v.toFixed(3)));
    };
    const S = { shiftKey: true }, C = { ctrlKey: true };
    console.log(JSON.stringify([go([116, 60], [172, 75]), go([60, 4], [70, 60]), go([116, 116], [172, 172]), go([116, 116], [172, 144], S),
      go([116, 60], [144, 60], C), go([116, 116], [144, 144], C), go([60, 140], [90, 130], S)]));""" % json.dumps((ROOT / "static/curves.js").as_posix())
    r = subprocess.run(["node", "-e", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    side, top, corner, free, side_mid, corner_mid, turned = json.loads(r.stdout)

    def box(x0, y0, x1, y1):
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    assert side == box(28, 20, 148, 100) and top == box(20, 68, 100, 108)
    assert corner == box(28, 28, 148, 148) and free == box(28, 24, 148, 124)
    assert side_mid == box(0, 20, 120, 100) and corner_mid == box(0, 0, 120, 120)
    d = np.subtract(turned[1], turned[0])
    assert np.degrees(np.arctan2(d[1], d[0])) == pytest.approx(-30, abs=0.01) and np.hypot(*d) == pytest.approx(80, abs=0.01)
    assert np.mean(turned, 0) == pytest.approx([60, 60], abs=0.01)
