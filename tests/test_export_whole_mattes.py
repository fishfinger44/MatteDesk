"""User decision 2026-12-21: the exported matte = the matte of the preview. An object behind the others is written whole –
objects in front are never subtracted from it (the export used to cut holes in it); the union of overlapping mattes is
their max (a sum would harden the soft edges)."""
import json

import cv2
import numpy as np

from engine.exr_io import read_exr
from engine.export import CORE_RUN, FrameAlphas, export_objects
from engine.objects import ObjectStore
from test_group_compose import H, W, _object


def _ctx(work):
    """`dot` (in front) lies inside `wall` (behind)."""
    store = ObjectStore(work)
    yy, xx = np.mgrid[0:H, 0:W]
    dot, wall = (abs(xx - 100) <= 20) & (abs(yy - 60) <= 20), xx < 150
    _object(store, "dot", dot, 0)
    _object(store, "wall", wall, 1)
    return [{**o, "tool": {**o["tool"], "active_run": CORE_RUN}} for o in store.list()], dot, wall


def test_object_behind_is_exported_whole(tmp_path):
    work = tmp_path / "matte_desk"
    objs, dot, wall = _ctx(work)
    for write in (["wall"], None):
        export_objects(work, "shot", objs, [1], W, H, write=write)
        got = read_exr(work / "export" / "mattes" / "wall" / "wall_0001.exr")[0]["R"]
        assert np.array_equal(got > 0.5, wall)
    ch, _ = read_exr(work / "export" / "mattes" / "all" / "shot_mattes_0001.exr")
    assert np.array_equal(ch["wall.alpha"] > 0.5, wall) and np.array_equal(ch["dot.alpha"] > 0.5, dot)
    assert np.array_equal(ch["union.alpha"] > 0.5, wall | dot)


def test_union_of_overlapping_soft_mattes_is_their_max(tmp_path, monkeypatch):
    work = tmp_path / "matte_desk"
    objs, _dot, _wall = _ctx(work)
    monkeypatch.setattr(FrameAlphas, "frame", lambda self, f, names=None: {
        "dot": np.full((H, W), 0.5, np.float32), "wall": np.full((H, W), 0.25, np.float32)})
    export_objects(work, "shot", objs, [1], W, H)
    ch, _ = read_exr(work / "export" / "mattes" / "all" / "shot_mattes_0001.exr")
    assert np.allclose(ch["union.alpha"], 0.5)
