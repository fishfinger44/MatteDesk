# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""Simple Inpaint (user decision 2026-12-26): the run places and makes the anchors itself and makes them again when the
description, the mode or the mask changed; what the user chose is never replaced; „Podgląd wyglądu” = the main one."""
import inspect

import numpy as np
import pytest
from fastapi import HTTPException

from engine import cleanup as cu
from engine import h3_anchors as HA
from test_cleanup_clear import project  # noqa: F401
from test_h3_anchors import anchors_app  # noqa: F401 – the fake project fixture


def _want(**k):
    return {"prompt": "a mask", "mode": "replace", "input": "", "denoise": 1.0, "mask": None, **k}


def test_new_cleaning_has_anchors_older_ones_stay_as_they_were(tmp_path):
    assert cu.load_settings(tmp_path / "work")["anchor"] == "frame"          # nothing saved = new
    assert cu.settings({"model": "h3"})["anchor"] == "none"                  # an older dict without the key
    s = cu.switch_target({**cu.settings(), "per_target": {"old": {"prompt": "x"}}}, None, "old")
    assert s["anchor"] == "none"


def test_auto_mark_survives_saving_and_only_for_program_kinds():
    d = HA.defaults(10, [2, 20])
    assert HA.all_auto(d) and HA.normalize(d) == d and HA.all_auto([])
    kept = HA.normalize(HA.keep_list(d[1:]))
    assert not HA.all_auto(kept) and all(a["auto"] == "image" for a in kept)
    assert "auto" not in HA.normalize([{**d[0], "kind": "own"}])[0]


@pytest.mark.parametrize("auto", [True, "image"])
def test_stale_only_when_the_programs_own(auto):
    meta = {"prompt": "a mask", "mode": "replace", "shape": [0.2, 0.2, 0.4, 0.4, 0.04], "cover": 0.9}
    a = {"kind": "main", "auto": auto}
    assert not HA.auto_stale(a, meta, _want())
    for k in ({"prompt": "a hat"}, {"mode": "remove"}, {"input": "v002"}, {"denoise": 0.5}, {"mask": {"shape": [0.5, 0.2, 0.7, 0.4, 0.04]}},
              {"mask": {"cover": 1.0}}):
        assert HA.auto_stale(a, meta, _want(**k)), k
        assert not HA.auto_stale({"kind": "main"}, meta, _want(**k)), k      # the user's anchor: never
    assert not HA.auto_stale(a, meta, _want(mask={"shape": [0.195, 0.195, 0.405, 0.405, 0.043], "cover": 0.8}))
    assert not HA.auto_stale({"kind": "linked", "auto": auto}, meta, _want(prompt="a hat"))   # follows the main one's ref


def test_mask_box():
    m = np.zeros((10, 20))
    assert HA.mask_box(m) is None
    m[2:4, 5:10] = 1
    assert HA.mask_box(m) == [0.25, 0.2, 0.5, 0.4, 0.05]


def test_look_makes_the_main_anchor_and_follows_the_description(anchors_app):  # noqa: F811
    c, work, calls = anchors_app
    ok = {"id": "qwen21", "available": True, "reason": ""}
    cells = dict(zip(_route("cleanup_look").__code__.co_freevars, _route("cleanup_look").__closure__))
    old = cells["_models_info"].cell_contents
    cells["_models_info"].cell_contents = lambda: [ok]
    try:
        r = c.post("/api/cleanup/look")
        assert r.status_code == 200, r.text
        look = r.json()["look"]
        assert len(calls) == 1 and look["prompt"] == "a porcelain face" and look["auto"]
        s = cu.load_settings(work)
        assert s["anchor"] == "frame" and HA.all_auto(s["anchors"]) and len(s["anchors"]) > 1
        assert all(not a["gen"] for a in s["anchors"] if a["kind"] == "linked")      # only the main one
        d = c.get("/api/cleanup/anchors").json()
        assert next(a for a in d["anchors"] if a["kind"] == "main")["valid"]
        first = calls[0]["seed"]
        assert c.post("/api/cleanup/look").status_code == 200 and calls[1]["seed"] != first   # again = another variant
        c.put("/api/cleanup", json={"prompt": "a tin mask"})
        d = c.get("/api/cleanup/anchors").json()
        m = next(a for a in d["anchors"] if a["kind"] == "main")
        assert not m["valid"]                                                       # the run makes a new one
        c.patch(f"/api/cleanup/anchors/{m['id']}", json={"gen": m["gen"]})          # chosen by hand = kept
        d = c.get("/api/cleanup/anchors").json()
        assert next(a for a in d["anchors"] if a["kind"] == "main")["valid"]
        lk = next(a for a in d["anchors"] if a["kind"] == "linked")
        n = len(d["anchors"])
        d = c.delete(f"/api/cleanup/anchors/{lk['id']}").json()
        assert len(d["anchors"]) == n - 1 and not HA.all_auto(cu.load_settings(work)["anchors"])
        c.put("/api/cleanup", json={"prompt": " "})
        assert c.post("/api/cleanup/look").status_code == 409
        c.put("/api/cleanup", json={"prompt": "x", "prompt_mode": "remove"})
        assert c.post("/api/cleanup/look").status_code == 409
    finally:
        cells["_models_info"].cell_contents = old


def _route(name, app=None):
    """The endpoint function of the running app (unwrapped from long_job)."""
    import app as A
    from test_app_routers import APIRoute

    def walk(routes):
        for r in routes:
            if isinstance(r, APIRoute) and r.endpoint.__name__ == name:
                return inspect.unwrap(r.endpoint)
            sub = getattr(r, "original_router", None)
            got = walk(sub.routes) if sub is not None else None
            if got:
                return got
    return walk((app or A.app).routes)


def _inner(name, holder="cleanup_run", app=None):
    f = _route(holder, app)
    return dict(zip(f.__code__.co_freevars, f.__closure__))[name].cell_contents


def test_without_qwen_remove_goes_on_replace_stops():
    need = _inner("_need_model")
    cells = dict(zip(need.__code__.co_freevars, need.__closure__))
    old = cells["_models_info"].cell_contents
    cells["_models_info"].cell_contents = lambda: [{"id": "h3", "available": True}, {"id": "qwen21", "available": False, "reason": "brak wag"}]
    try:
        s = {"model": "h3", "anchor": "frame", "prompt_mode": "remove", "anchors": HA.defaults(5, [1])}
        assert "bez kotwic" in need(s) and s["anchor"] == "none"
        for bad in ({"prompt_mode": "replace", "anchors": []}, {"prompt_mode": "remove", "anchors": [{"id": "a1", "frame": 5, "kind": "main"}]}):
            with pytest.raises(HTTPException) as e:
                need({"model": "h3", "anchor": "frame", **bad})
            assert e.value.status_code == 409 and "Doktor" in e.value.detail
    finally:
        cells["_models_info"].cell_contents = old


def test_auto_anchors_follow_the_range_and_the_mask(tmp_path):
    ensure = _inner("_ensure_anchors")
    work = tmp_path / "work"
    work.mkdir()
    s = cu.save_settings(work, {**cu.settings(), "anchor": "frame", "anchors": HA.defaults(31, [5, 50])})
    full = lambda f: np.ones((8, 8), np.float32)   # noqa: E731
    got = ensure(work, s, list(range(1, 51)), full)
    assert next(a for a in got if a["kind"] == "main")["frame"] == 31
    ids = {a["id"] for a in s["anchors"]}
    got = ensure(work, s, list(range(60, 101)), full)                         # another work range
    assert got and all(60 <= a["frame"] <= 100 for a in got) and sum(a["kind"] == "main" for a in got) == 1
    assert ids <= {a["id"] for a in s["anchors"]}                             # nothing deleted
    part = lambda f: np.full((8, 8), float(f >= 90), np.float32)   # noqa: E731
    got = ensure(work, s, list(range(60, 101)), part)                         # holes only at the end
    assert got and all(a["frame"] >= 90 for a in got)
    mine = [{"id": "a123456", "frame": 31, "kind": "main", "gen": None, "prompt": ""}]
    s2 = cu.settings({**s, "anchors": mine})
    assert [a["id"] for a in ensure(work, s2, list(range(60, 101)), full)] == ["a123456"]   # the user's list: untouched


def test_one_click_run_makes_the_anchors_and_again_after_a_new_description(project, monkeypatch):  # noqa: F811
    from engine import h3_fill
    c, plates, tmp = project
    need = _inner("_need_model", app=c.app)
    cells = dict(zip(need.__code__.co_freevars, need.__closure__))
    old, made, pinned = cells["_models_info"].cell_contents, [], []

    def anchor(client, io, plate, mask, prompt, *a, **k):
        made.append(prompt)
        return np.zeros((*mask.shape, 3), np.uint8)

    def h3(*a, anchors=None, **k):
        pinned.append(sorted(anchors))
        raise RuntimeError("MODEL RUN")
    monkeypatch.setattr(h3_fill, "make_anchor", anchor)
    monkeypatch.setattr(h3_fill, "run", h3)
    cells["_models_info"].cell_contents = lambda: [{"id": m, "available": True} for m in ("h3", "qwen21")]
    try:
        def run(prompt):
            c.put("/api/cleanup", json={"prompt_mode": "replace", "prompt": prompt, "anchor": "frame"})
            r = c.post("/api/cleanup/run")
            assert r.status_code == 409 and "MODEL RUN" in r.json()["detail"], r.text
        run("a hat")
        n = len(made)
        assert n and pinned[0]
        run("a hat")
        assert len(made) == n and pinned[1] == pinned[0]        # nothing changed: the same anchors
        run("a red hat")
        assert len(made) == 2 * n and made[-1] == "a red hat"   # a new description: made again
        run("a hat")
        assert len(made) == 2 * n                               # put back: the picture made for it before
        gen = c.post("/api/cleanup/look").json()["look"]["gen"]  # a variant the user looked at …
        k = len(made)
        r = c.put("/api/cleanup", json={"grow_px": 16, "seed": 7}).json()
        assert r["look"]["gen"] == gen and r["look"]["fits"]
        run("a hat")
        assert len(made) == k                                   # … stays with another band and another seed (2026-12-26)
        c.put("/api/cleanup", json={"prompt": " "})
        r = c.post("/api/cleanup/run")
        assert r.status_code == 409 and "opis" in r.json()["detail"] and len(pinned) == 5   # Zastąp needs a description
    finally:
        cells["_models_info"].cell_contents = old


def test_main_anchor_on_a_sharp_frame():
    from engine import h3_fill as Hf
    rng = np.random.default_rng(1)
    tex = rng.random((90, 160, 3), np.float32)
    import cv2
    pics = {1: tex, 2: cv2.GaussianBlur(tex, (0, 0), 4), 3: tex}

    def mask(f):
        m = np.zeros((90, 160), np.float32)
        m[30:30 + {1: 28, 2: 30, 3: 12}[f], 60:90] = 1
        return m
    assert Hf.suggest_anchor([1, 2, 3], mask) == 2                             # the largest
    assert Hf.suggest_anchor([1, 2, 3], mask, picture=pics.get) == 1           # nearly as large and sharp; F3 is too small


def test_prompts_shown_before_the_anchors_are_placed():
    from engine import prompt_rules as PR
    s = cu.settings({"model": "h3", "anchor": "frame", "prompt_mode": "replace", "prompt": "a hat"})
    assert [i["key"] for i in PR.final_prompts(s)["items"]] == ["anchor_main", "anchor_linked", "video"]
