# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""Held frames in the SAM 3.1 core (user 2026-12-26, engine/held.Pictures): each picture is computed once, every frame of its
group gets the same mask; a key stands for the whole group; without groups nothing changes."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from engine import held  # noqa: E402
from engine.held import Pictures  # noqa: E402


def test_numbering():
    p = Pictures([[3, 5], [6, 7], [10, 11]])
    assert [p.of(f) for f in range(1, 13)] == [1, 2, 3, 3, 3, 4, 4, 5, 6, 7, 7, 8]
    assert [p.frames(i) for i in range(1, 9)] == [[1], [2], [3, 4, 5], [6, 7], [8], [9], [10, 11], [12]]
    assert p.interval("start-7") == "start-4" and p.interval("4-12") == "3-8"
    none = Pictures()
    assert not none and none.of(1001) == 1001 and none.frames(1001) == [1001]


def test_the_newest_key_of_a_group_counts():
    p = Pictures([[1, 2]])
    assert p.keys({1: {"t": "2026-01-02"}, 2: {"t": "2026-01-01"}, 3: {}}) == {1: 1, 2: 3}
    assert p.keys({1: {"t": "2026-01-01"}, 2: {"t": "2026-01-02"}}) == {1: 2}


@pytest.fixture
def shot(tmp_path, monkeypatch):
    """Eight frames on twos: 1 1 3 3 5 5 7 7 (positions in the shot)."""
    from test_core_soft import _propagate
    s, pipe, frames, start = _propagate(tmp_path, True)
    for a in frames[::2]:
        src = s.plate_pattern.replace("####", f"{a:04d}")
        shutil.copy2(src, s.plate_pattern.replace("####", f"{a + 1:04d}"))
    groups = [[a, a + 1] for a in frames[::2]]
    sent = []
    track = pipe.runner.track
    monkeypatch.setattr(pipe.runner, "track", lambda imgs, *a, **k: (sent.append(len(imgs)), track(imgs, *a, **k))[1])
    return pipe, frames, start, groups, sent


def test_each_picture_once_and_one_mask_per_group(shot):
    pipe, frames, start, groups, sent = shot
    pipe.pictures = Pictures(groups)
    key = pipe.store.key_mask("obj", start) > 0
    key[:12, :12] = True                                     # a key unlike anything the tracker returns
    k = start + 1 if [start, start + 1] in groups else start - 1
    pipe.store.save_key("obj", k, key, author="user")        # on the OTHER frame of the start key's group, newer
    res = pipe.run_core("obj", frames)
    assert sum(sent) <= len(groups) + 1                      # 4 pictures (the key's picture is in both directions)
    core = pipe.load_core("obj", frames)
    assert sorted(res.core) == frames
    for a, b in groups:
        assert core[a].any() and np.array_equal(core[a], core[b])
    assert np.array_equal(core[start], key) and np.array_equal(core[k], key)
    cj = json.loads((pipe.store.dir("obj") / "core/core.json").read_text(encoding="utf-8"))
    assert cj["held"] == [b for _, b in groups] and cj["coverage"] == [[frames[0], frames[-1]]]
    stab, soft = pipe.core_with_soft("obj", frames, pipe.keys("obj"), True)
    for a, b in groups:
        assert np.array_equal(stab[a], stab[b]) and (a in soft) == (b in soft)
        assert a not in soft or np.array_equal(soft[a], soft[b])
    n = len(sent)
    assert not pipe.run_core("obj", frames).recomputed_intervals and len(sent) == n       # from the interval cache


def test_life_that_starts_inside_a_group(shot):
    pipe, frames, start, groups, _ = shot
    pipe.pictures = Pictures(groups)
    pipe.store.update("obj", life=[[frames[1], frames[-1]]])
    pipe.run_core("obj", frames)
    core = pipe.load_core("obj", frames)
    assert not core[frames[0]].any() and core[frames[1]].any()


def test_an_older_core_keeps_its_own_masks_and_is_not_stale(shot):
    pipe, frames, _, groups, sent = shot
    pipe.run_core("obj", frames)
    assert sum(sent) >= len(frames)
    p = pipe.store.dir("obj") / "core/core.json"
    cj = json.loads(p.read_text(encoding="utf-8"))
    assert cj["held"] == []
    pipe.pictures = Pictures(groups)
    assert not pipe.core_pictures("obj")
    assert not held.core_changed(p.parent, {k: v for k, v in cj.items() if k != "held"})


def _work(tmp, groups, mode="auto", n=10):
    man = {"plates": {"beauty": "a_####.exr"}, "first": 1, "last": n}
    (tmp / "m.json").write_text(json.dumps(man), encoding="utf-8")
    d = {"manifest_path": str(tmp / "m.json"),
         held.KEY: {"mode": mode, "scan": {"pattern": "a_####.exr", "first": 1, "last": n, "groups": groups, "unread": []}}}
    (tmp / "project.json").write_text(json.dumps(d), encoding="utf-8")
    return tmp


def test_a_core_is_stale_only_when_groups_it_covers_changed(tmp_path):
    w = _work(tmp_path, [[1, 2], [8, 9]])
    assert held.pictures_at(w).repeats == [2, 9]
    assert not held.core_changed(w, {"held": [2, 9], "coverage": [[1, 10]]})
    assert held.core_changed(w, {"held": [], "coverage": [[1, 10]]})
    assert not held.core_changed(w, {"held": [2], "coverage": [[1, 5]]})
    _work(tmp_path, [[1, 2], [8, 9]], mode="off")
    assert held.core_changed(w, {"held": [2, 9], "coverage": [[1, 10]]}) and not held.pictures_at(w)


def test_the_groups_are_known_before_sam_starts(tmp_path, monkeypatch):
    from types import SimpleNamespace
    calls = []
    man = {"plates": {"beauty": "a_####.exr"}, "first": 1, "last": 4}
    proj = SimpleNamespace(data={}, effective_manifest=lambda: man, save=lambda: calls.append("save"))
    monkeypatch.setattr(held, "scan", lambda *a, **k: (calls.append("scan"), {
        "pattern": "a_####.exr", "first": 1, "last": 4, "groups": [[1, 2]], "unread": []})[1])
    held.ensure(proj)
    held.ensure(proj)                                        # a valid result is not compared again
    assert calls == ["scan", "save"] and held.pictures(proj.data, man).repeats == [2]
    proj.data = {held.KEY: {"mode": "off"}}
    held.ensure(proj)                                        # ordinary film is never compared
    assert calls == ["scan", "save"]
