# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""Held frames after the core (user 2026-12-26): the correction brush, MatAnyone2, VideoMaMa and Inpaint give every copy of a
picture the same result; the models get each picture once; without groups nothing changes."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from engine import cleanup as cu  # noqa: E402
from engine import held  # noqa: E402
from engine.export import run_alpha_loader  # noqa: E402
from engine.held import Pictures  # noqa: E402
from engine.pipeline import ObjectPipeline  # noqa: E402
from engine.refine import contiguous_chunks  # noqa: E402
from test_cleanup_recompose import FRAMES, rec_app  # noqa: E402,F401
from test_held_core import shot  # noqa: E402,F401
from test_videomama import _vmm_handler  # noqa: E402


def test_pictures_to_compute():
    p = Pictures([[3, 5], [6, 7]])
    assert p.reps(range(1, 9)) == [1, 2, 3, 6, 8] and p.reps([4, 5, 6]) == [4, 6]
    assert p.within([4, 5, 6]) == [[4, 5]]
    assert contiguous_chunks(p.reps(range(1, 9)), p.of) == [[1, 2, 3, 6, 8]]
    assert contiguous_chunks([1, 2, 6, 8], p.of) == [[1, 2], [6, 8]]           # picture 3 missing = a real gap
    assert p.source(4) == 3 and p.source(4, keyed=[5]) == 5 and p.source(4, {4, 5}) == 4 and p.source(2) == 2
    assert p.source(3, keyed={3: "b", 5: "a"}) == 3 and p.source(3, keyed={3: "", 5: ""}) == 5     # the newest drawing
    s = p.snap([SimpleNamespace(first=1, last=3), SimpleNamespace(first=5, last=8)], range(1, 9))
    assert [(x.first, x.last) for x in s] == [(1, 5), (3, 8)]


def _brush(pipe, f):
    from engine.zones import Zone, save_zone
    c = pipe.load_core("obj", [f])[f]
    x = int(np.median(np.where(c)[1]))
    top = int(np.where(c[:, x])[0].min())
    st = [{"p": [[x, top + 3], [x, top - 20]], "radius_px": 4}]              # starts inside: connected to the mask
    save_zone(pipe.store.dir("obj"), Zone("z_01", "add", "all", f, strokes=st, params={"source": "brush"}))


@pytest.fixture
def held_pipe(shot, monkeypatch):  # noqa: F811
    pipe, frames, start, groups, _ = shot
    monkeypatch.setattr(ObjectPipeline, "_zone_tracker", lambda self: None)
    pipe.pictures = Pictures(groups)
    pipe.run_core("obj", frames)
    return pipe, frames, groups


def _same_files(rd, groups, subs):
    n = 0
    for sub in subs:
        for a, b in groups:
            for p in (rd / sub).glob(f"*/?_{a:04d}.*"):
                q = p.with_name(p.name.replace(f"_{a:04d}.", f"_{b:04d}."))
                assert q.read_bytes() == p.read_bytes(), q
                n += 1
    assert n >= len(groups) * len(subs)


def test_brush_drawn_in_one_copy_corrects_the_whole_group(held_pipe):
    pipe, frames, groups = held_pipe
    a, b = groups[1]
    _brush(pipe, b)
    core = pipe.load_core("obj", frames)
    res = pipe.apply_zones("obj", frames, core, pipe.keys("obj"), kinds=("brush",))
    assert (res.core[a] & ~core[a]).any()
    for x, y in groups:
        assert np.array_equal(res.core[x], res.core[y])


def test_matanyone_gets_each_picture_once(held_pipe):
    pipe, frames, groups = held_pipe
    _brush(pipe, groups[1][1])
    n = []
    real = pipe.client.queue_prompt
    pipe.client.queue_prompt = lambda g, *a, **k: (n.append(g), real(g, *a, **k))[1]
    full, rep, rd = pipe.finalize("obj", frames, stage="matanyone")
    rj = json.loads((rd / "run.json").read_text(encoding="utf-8"))
    assert rj["held"] == groups and rj["frames"] == [frames[0], frames[-1]]
    assert set(rep.keys_used) <= {a for a, _ in groups}
    _same_files(rd, groups, ("alpha", "alpha_base", "core"))
    load = run_alpha_loader(pipe.store.dir("obj"), rd.name, pipe.w, pipe.h)
    for a, b in groups:
        assert load(a).any() and np.array_equal(load(a), load(b)) and np.array_equal(full[a], full[b])


def test_videomama_gets_each_picture_once(held_pipe, tmp_path):
    pipe, frames, groups = held_pipe
    rec = []
    pipe.client.handlers["SaveImageAdvanced"] = _vmm_handler(tmp_path / "vmm_out", rec)
    old = pipe.client.output_root
    pipe.client.output_root = tmp_path / "vmm_out"
    run = pipe.vmm_run("obj", frames, None)
    pipe.client.output_root = old
    rd = pipe.store.dir("obj") / "runs" / run
    rj = json.loads((rd / "run.json").read_text(encoding="utf-8"))
    assert sum(r["n"] for r in rec) == len(groups) * len(rj["segments_def"]) and rj["held"] == groups
    _same_files(rd, groups, ("alpha", "vmm_raw", "core"))
    run2 = pipe.vmm_refinish("obj", frames)                      # sliders on the result: the same mask in every copy too
    load = run_alpha_loader(pipe.store.dir("obj"), run2, pipe.w, pipe.h)
    for a, b in groups:
        assert np.array_equal(load(a), load(b))


def test_ltx_gets_every_frame_and_leaves_one_matte_per_picture(held_pipe, tmp_path):
    from test_ltx_alpha import _alphagen_handler
    pipe, frames, groups = held_pipe
    pipe.client.handlers["SaveImageAdvanced"] = _alphagen_handler(tmp_path / "ltx_out", [])
    old = pipe.client.output_root
    pipe.client.output_root = tmp_path / "ltx_out"
    asked = set()
    real = pipe.ltx_guide
    pipe.ltx_guide = lambda f, *a, **k: (asked.add(f), real(f, *a, **k))[1]
    run = pipe.ltx_run("obj", frames)
    pipe.client.output_root = old
    rd = pipe.store.dir("obj") / "runs" / run
    assert asked == set(frames)
    assert json.loads((rd / "run.json").read_text(encoding="utf-8"))["held"] == groups
    _same_files(rd, groups, ("alpha", "ltx_raw", "core"))
    run2 = pipe.ltx_refinish("obj", frames)
    assert json.loads((rd.parent / run2 / "run.json").read_text(encoding="utf-8"))["held"] == groups
    load = run_alpha_loader(pipe.store.dir("obj"), run2, pipe.w, pipe.h)
    for a, b in groups:
        assert load(a).any() and np.array_equal(load(a), load(b))


@pytest.mark.parametrize("model", ["vitmatte", "birefnet_hr_matting"])
def test_stage5_engines_get_each_picture_once(held_pipe, monkeypatch, model):
    import engine.zones as zn
    from engine.zones import Zone, save_zone
    from test_zone_vitmatte import MockRunner
    pipe, frames, groups = held_pipe
    monkeypatch.setattr(zn, "get_runner", lambda *a, **k: MockRunner(), raising=False)
    import engine.birefnet as bn
    import engine.vitmatte as vm
    monkeypatch.setattr(vm, "get_runner", lambda *a, **k: MockRunner())
    monkeypatch.setattr(bn, "get_runner", lambda *a, **k: MockRunner())
    seen = []
    real = zn._matte_zone
    monkeypatch.setattr(zn, "_matte_zone", lambda z, fr, *a, **k: (seen.append(list(fr)), real(z, fr, *a, **k))[1])
    params = {"region": "outline", "temporal": "none", **({"vitmatte_model": model} if model != "vitmatte" else {})}
    save_zone(pipe.store.dir("obj"), Zone("z_01", "add", "matte", frames[0], matting="vitmatte", preset="hair", params=params))
    core = pipe.load_core("obj", frames)
    res = pipe.apply_zones("obj", frames, core, pipe.keys("obj"), kinds=("matte",))
    assert seen == [[a for a, _ in groups]]
    assert sorted(res.soft) == frames
    for a, b in groups:
        assert np.array_equal(res.soft[a][0], res.soft[b][0]) and np.array_equal(res.core[a], res.core[b])
    pipe.pictures = Pictures()                                       # no groups: every frame, as before
    pipe.apply_zones("obj", frames, core, pipe.keys("obj"), kinds=("matte",))
    assert seen[-1] == frames


def test_final_touch_acts_on_every_copy(tmp_path, monkeypatch):
    from engine import final_touch as ft
    od = tmp_path / "objects/obj"
    (od / "core").mkdir(parents=True)
    monkeypatch.setattr(held, "pictures_at", lambda w: Pictures([[3, 5], [8, 9]]))
    st = lambda x: [{"mode": "add", "radius_px": 3, "hardness": 1.0, "p": [[x, 10]]}]   # noqa: E731
    base = np.zeros((20, 40), np.float32)
    ft.set_frame(od, 5, st(10))
    assert ft.frames_of(ft.load(od)) == [5]                         # a core from before the groups: every frame its own
    (od / "core/core.json").write_text(json.dumps({"held": [4, 5, 9]}), encoding="utf-8")
    assert ft.frames_of(ft.load(od)) == [3, 4, 5]
    load = ft.ft_loader(od, lambda f: base)
    assert load(3)[10, 10] == 1 and np.array_equal(load(3), load(5)) and not load(2).any()
    ft.set_frame(od, 3, st(30))                                     # the newer correction replaces it in the whole group
    load = ft.ft_loader(od, lambda f: base)
    assert load(5)[10, 30] == 1 and load(5)[10, 10] == 0
    assert set(ft.stored(od)["frames"]) == {"3", "5"}               # nothing dropped from the disk
    ft.set_finish(od, {"gamma": 2.0})
    assert set(ft.stored(od)["frames"]) == {"3", "5"}
    ft.set_frame(od, 4, [])                                         # deleted on one copy = gone on all, the old one stays hidden
    assert ft.frames_of(ft.load(od)) == []


def test_motion_blur_of_a_held_picture_looks_past_the_group(tmp_path, monkeypatch):
    from engine import final_touch as ft
    import engine.motionblur as mb
    seen = []
    monkeypatch.setattr(mb, "motion_blur_measured", lambda a, g, p, n, *x, frame=None, **k: (seen.append((p, g, n, frame)), (a, {}))[1])
    d = {"frames": {}, "finish": {"mb_strength": 1.0}, "held": [[3, 5]]}
    for f in (2, 3, 4, 5, 6):
        ft.apply(tmp_path, f, np.ones((8, 8), np.float32), d, {"gray": lambda x: x})
    assert seen == [(1, 2, 3, 2)] + [(2, 3, 6, 3)] * 3 + [(5, 6, 7, 6)]


def test_the_loader_reads_one_frame_of_a_group(tmp_path):
    """Two crops cross-fade by the frame: the copies of a picture take the weight of its first frame."""
    from engine.crop import CropSegment
    from engine.refine import write_alpha_exr
    segs = [CropSegment("s1", 1, 4, 0, 0, [0, 0, 8, 8], [0] * 4, 1.0), CropSegment("s2", 1, 4, 0, 0, [0, 0, 8, 8], [0] * 4, 1.0)]
    rd = tmp_path / "runs/v001"
    for i, s in enumerate(segs):
        for f in range(1, 5):
            write_alpha_exr(rd / "alpha" / s.seg_id / f"a_{f:04d}.exr", np.full((8, 8), float(i), np.float32))
    rj = {"segments_def": [s.to_dict() for s in segs]}
    (rd / "run.json").write_text(json.dumps(rj), encoding="utf-8")
    plain = run_alpha_loader(tmp_path, "v001", 8, 8)
    assert plain(1).mean() != plain(2).mean()
    (rd / "run.json").write_text(json.dumps({**rj, "held": [[1, 2]]}), encoding="utf-8")
    a = run_alpha_loader(tmp_path, "v001", 8, 8)
    assert np.array_equal(a(1), a(2)) and np.array_equal(a(1), plain(1)) and np.array_equal(a(3), plain(3))


def _hold(monkeypatch, groups):
    import app as A
    man = A.STATE["manifest"]
    data = {held.KEY: {"mode": "auto", "scan": {"pattern": held.source({}, man), "first": 1, "last": 3,
                                                "groups": groups, "unread": []}}}
    man.update(first=1, last=3)
    monkeypatch.setitem(A.STATE, "shot_project", SimpleNamespace(data=data, to_dict=lambda: {}, set_plate=lambda *a, **k: None, effective_manifest=lambda: man))


def test_inpaint_one_patch_per_picture(rec_app, monkeypatch):  # noqa: F811
    """The mask differs in every frame, the band has a key in F3: with F2 = F3 held both get F3's patch, over their own plate."""
    import engine.export as EX
    c, work, v, model, obj, bdir = rec_app
    monkeypatch.setattr(EX, "run_alpha_loader", lambda d, run, w, h: (lambda f: np.roll(obj, 5 * f, axis=1)))
    cu.save_settings(work, {**cu.load_settings(work), "band_keys": {"1": {"grow_px": 4, "soft_px": 2}, "3": {"grow_px": 12, "soft_px": 2}}})
    files = lambda ver, sub: [(cu.cleanup_dir(work) / ver / sub / f"p_{f:04d}.png").read_bytes() for f in FRAMES]
    plain = c.post(f"/api/cleanup/versions/{v.name}/recompose").json()["version"]
    p0 = files(plain, "patch")
    assert p0[1] != p0[2]
    _hold(monkeypatch, [[2, 3]])
    ver = c.post(f"/api/cleanup/versions/{v.name}/recompose").json()["version"]
    p1 = files(ver, "patch")
    assert p1[0] == p0[0] and p1[1] == p1[2] == p0[2]
    d = cu.cleanup_dir(work) / ver
    for f in FRAMES:                                                # outside the patch: the frame's own plate
        m = cv2.imread(str(d / "patch" / f"p_{f:04d}.png"), cv2.IMREAD_UNCHANGED)[..., 3] == 0
        comp, plate = cv2.imread(str(d / "comp" / f"c_{f:04d}.png")), cv2.imread(str(bdir / f"f_{f:04d}.png"))
        assert np.array_equal(comp[m], plate[m])
    a, b = (c.get(f"/api/cleanup/mask/{f}").content for f in (2, 3))
    assert a == b


def test_one_band_key_per_group(rec_app, monkeypatch):  # noqa: F811
    c, work, *_ = rec_app
    _hold(monkeypatch, [[2, 3]])
    c.put("/api/cleanup/band_keys/3", json={"grow_px": 9})
    r = c.put("/api/cleanup/band_keys/2", json={"grow_px": 5}).json()
    assert list(r["band_keys"]) == ["2"]
