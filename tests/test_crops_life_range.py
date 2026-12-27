# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""Crops and stage segments follow the object's life range (bug 2026-11-30, SH160_170 pajak_noga): the crops were computed
on the whole shot before the life range was set (34 sliding 9-frame segments chasing other objects from F3), the group
`pajak_grupa` took that member as its base (sum of overlapping segment lengths) and VideoMaMa ran in all 34 segments –
~75 min instead of a few. Now: segments outside the crop owner's life are never selected, the group base counts unique
frames inside each member's life, and „Przelicz nieaktualne” recomputes crops that reach outside the life range."""

from types import SimpleNamespace

import pytest

from engine import groups
from engine.crop import CropSegment, save_crops
from engine.objects import ObjectStore
from engine.pipeline import ObjectPipeline


def _seg(i, first, last):
    return CropSegment(seg_id=f"s{i:02d}", first=first, last=last, overlap_in=0, overlap_out=0,
                       crop=[0, 0, 512, 512], pad=[0, 0, 0, 0], scale_to_1008=1.97)


def _pipe(store):
    """The pipeline methods under test on a bare object (no plates / Comfy needed)."""
    from engine.held import Pictures
    p = SimpleNamespace(store=store, core_pictures=lambda name: Pictures())
    for m in ("_is_group", "group_members", "_group_base", "segments", "_edge_segments", "_segments_in", "_life", "_visible"):
        setattr(p, m, getattr(ObjectPipeline, m).__get__(p))
    return p


@pytest.fixture
def spider(tmp_path):
    store = ObjectStore(tmp_path / "matte_desk")
    store.create("pajak", ["pajak"], depth_order=0)
    save_crops(store.dir("pajak") / "crops.json", [_seg(0, 46, 54), _seg(1, 47, 59)])     # the body: F46–59
    store.create("pajak_noga", ["pajak_noga"], depth_order=1)
    # stale crops of the leg: sliding 9-frame windows F3–59 (computed when its mask chased the spikes, no life yet)
    save_crops(store.dir("pajak_noga") / "crops.json", [_seg(i, 3 + i * 1 if i < 33 else 44, 11 + i if i < 33 else 59)
                                                       for i in range(34)])
    store.update("pajak_noga", life=[[43, 59]])
    groups.create_group(store, "pajak_grupa", ["pajak", "pajak_noga"])
    return store


def test_group_segments_stay_inside_the_base_members_life(spider):
    p = _pipe(spider)
    assert p._group_base("pajak_grupa") == "pajak_noga"         # 17 frames in its life (F43–59) vs 14 of the body
    segs = p._segments_in("pajak_grupa", list(range(1, 60)))  # the work area = the whole shot
    assert segs and all(s.last >= 43 for s in segs)            # nothing that ends before the leg's life
    assert len(segs) < 34


def test_group_base_counts_unique_frames_not_overlapping_segment_lengths(tmp_path):
    store = ObjectStore(tmp_path / "matte_desk")
    store.create("body", ["body"], depth_order=0)
    save_crops(store.dir("body") / "crops.json", [_seg(0, 1, 40)])                        # 40 unique frames
    store.create("part", ["part"], depth_order=1)
    save_crops(store.dir("part") / "crops.json", [_seg(i, 10 + i, 18 + i) for i in range(10)])  # 90 by sum, 18 unique
    groups.create_group(store, "grp", ["body", "part"])
    assert _pipe(store)._group_base("grp") == "body"


def test_object_segments_follow_its_life(spider):
    p = _pipe(spider)
    segs = p._segments_in("pajak_noga", list(range(1, 60)))
    assert segs and all(s.last >= 43 for s in segs)


def test_compute_all_redoes_crops_reaching_outside_the_life(spider, monkeypatch):
    import app as app_module
    monkeypatch.setattr(app_module, "_objects", lambda: spider)
    assert app_module._life_span("pajak_noga") == (43, 59)
    assert "zakresem życia" in (app_module._crops_needed("pajak_noga") or "")
    # crops inside the life range and no user keys outside them: nothing to redo
    save_crops(spider.dir("pajak_noga") / "crops.json", [_seg(0, 43, 51), _seg(1, 50, 59)])
    assert app_module._crops_needed("pajak_noga") is None
    # no life range: the whole shot as before (no new reason)
    assert app_module._life_span("pajak") is None
    assert app_module._crops_needed("pajak") is None


def test_compute_crops_runs_only_inside_the_life(spider, monkeypatch):
    """The crop engine gets the life span only, and a start key inside it (the old start F3 was on a spike)."""
    import numpy as np
    import app as app_module
    import engine.crop as crop_mod
    m = np.zeros((40, 60), bool)
    m[10:20, 10:20] = True
    for f in (3, 50, 53):
        spider.save_key("pajak_noga", f, m, author="user")
    spider.update("pajak_noga", tool={"start_frame": 3})
    seen = {}

    def fake_engine(runner, load, frames, start, init, s, w, h, **kw):
        seen.update(frames=list(frames), start=start, keys=sorted(kw.get("key_masks_proxy") or {}))
        return SimpleNamespace(segments=[_seg(0, frames[0], frames[-1])], flags={}, bboxes={})

    monkeypatch.setattr(crop_mod, "run_crop_engine", fake_engine)
    monkeypatch.setattr(app_module, "_objects", lambda: spider)
    monkeypatch.setattr(app_module, "_require_plates_ok", lambda: None)
    monkeypatch.setattr(app_module, "_sam3_runner", lambda: None)
    monkeypatch.setattr(app_module, "_plate_size", lambda: (60, 40))
    monkeypatch.setattr(app_module, "_proxy_scale", lambda: 1.0)
    monkeypatch.setitem(app_module.STATE, "manifest", {"first": 1, "last": 59})
    app_module._compute_crops("pajak_noga")
    assert seen["frames"][0] == 43 and seen["frames"][-1] == 59
    assert seen["start"] == 50 and seen["keys"] == [50, 53]
    assert "zakresem życia" not in (app_module._crops_needed("pajak_noga") or "")   # the new crops sit inside the life


def test_fast_size_change_does_not_slide_segments_frame_by_frame():
    """An object that changes size every frame (fill rule broken everywhere): before 2026-11-30 every extended segment
    advanced by one frame (59 frames -> ~50 nine-frame windows); now each advances by overlap + 1."""
    from engine.crop import plan_segments
    bbs = [(100, 100, 100 + (40 if i % 2 else 400), 100 + (40 if i % 2 else 400)) for i in range(59)]
    segs = plan_segments(bbs, 1, 2000, 1500)
    starts = [s.first for s in segs]
    assert all(b - a >= 9 for a, b in zip(starts, starts[1:]))
    assert len(segs) <= 7
    covered = {f for s in segs for f in range(s.first, s.last + 1)}
    assert covered == set(range(1, 60))
    for a, b in zip(segs, segs[1:]):                  # the overlap for the cross-fade stays
        assert a.last - b.first + 1 >= 8


def test_group_life_is_the_union_of_its_members(spider):
    """User decision 2026-11-30: a group lives where any of its active members lives."""
    p = _pipe(spider)
    assert groups.life_of(spider, "pajak_grupa") is None              # the body has no life range = whole shot
    spider.update("pajak", life=[[46, 59]])
    assert groups.life_of(spider, "pajak_grupa") == [[43, 59]]
    spider.update("pajak", life=[[50, 52]])
    spider.update("pajak_noga", life=[[20, 30]])
    assert groups.life_of(spider, "pajak_grupa") == [[20, 30], [50, 52]]
    assert p._visible("pajak_grupa", list(range(1, 60))) == list(range(20, 31)) + [50, 51, 52]
    assert groups.life_of(spider, "pajak") == [[50, 52]]                 # a plain object: its own range


# --- step 1: stale crops lock the stages; step 2: crops refit to the core (user decision 2026-11-30) ---

def test_crops_outside_life_reason(spider):
    from engine.stages import crops_outside_life
    assert "F43–59" in crops_outside_life(spider, "pajak_noga")     # 34 stale windows from F3
    assert crops_outside_life(spider, "pajak") is None               # no life range: nothing to compare
    save_crops(spider.dir("pajak_noga") / "crops.json", [_seg(0, 43, 59)])
    assert crops_outside_life(spider, "pajak_noga") is None


def _core_obj(tmp_path, side, manual=False):
    import cv2
    import numpy as np
    store = ObjectStore(tmp_path / "matte_desk")
    store.create("noga", ["noga"], depth_order=0)
    seg = _seg(0, 1, 9)
    seg.crop, seg.manual = [0, 0, side, side], manual
    save_crops(store.dir("noga") / "crops.json", [seg])
    (store.dir("noga") / "core").mkdir(exist_ok=True)
    for f in range(1, 10):
        m = np.zeros((416, 624), np.uint8)
        m[150:250, 100 + 5 * f:200 + 5 * f] = 255          # ~100 px object drifting right
        cv2.imwrite(str(store.dir("noga") / "core" / f"c_{f:04d}.png"), m)
    return store


def _app(monkeypatch, store):
    import app as app_module
    monkeypatch.setattr(app_module, "_objects", lambda: store)
    monkeypatch.setattr(app_module, "_shot_frames", lambda: list(range(1, 10)))
    monkeypatch.setattr(app_module, "_plate_size", lambda: (624, 416))
    return app_module


def test_refit_crops_from_core_once(tmp_path, monkeypatch):
    from engine.crop import load_crops
    store = _core_obj(tmp_path, side=624)                 # crop 624 px for a ~140-px object (needs ~208)
    app_module = _app(monkeypatch, store)
    why = app_module._refit_crops_from_core("noga")
    assert why and "za duże" in why
    segs = load_crops(store.dir("noga") / "crops.json")
    assert segs and max(s.crop[2] for s in segs) < 624 / app_module.CROP_REFIT_RATIO
    assert app_module._refit_crops_from_core("noga") is None   # fitted: never refit again


def test_refit_leaves_fitting_and_manual_crops_alone(tmp_path, monkeypatch):
    store = _core_obj(tmp_path, side=240)
    app_module = _app(monkeypatch, store)
    assert app_module._refit_crops_from_core("noga") is None
    store2 = _core_obj(tmp_path / "m", side=624, manual=True)
    app_module = _app(monkeypatch, store2)
    assert app_module._refit_crops_from_core("noga") is None
