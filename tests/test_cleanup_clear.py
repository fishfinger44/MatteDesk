# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""Inpaint: the clear plate is the patch, the model fills only what it does not cover (engine/cleanup_clear.py,
user 2026-12-16); its level follows the plate per frame (moving shadows)."""
import cv2
import numpy as np
import pytest

from engine import cleanup as cu
from engine import cleanup_clear as CC

H, W = 360, 640


def _bg():
    rng = np.random.default_rng(1)
    b = cv2.GaussianBlur(rng.random((H, W, 3)).astype(np.float32), (0, 0), 12)
    return 0.25 + 0.5 * (b - b.min()) / (b.max() - b.min())


BG = _bg()
OBJ = np.zeros((H, W), np.float32)
OBJ[60:300, 300:340] = 1


def _shade(f):
    """light of frame f: darker every frame + a soft shadow whose edge moves over the object's area"""
    x = np.arange(W, dtype=np.float32)
    sh = 1 - 0.08 / (1 + np.exp(-(x - 260 - 20 * f) / 40))
    return ((1.0 - 0.03 * f) * sh)[None, :, None].repeat(H, 0)


def _plate(f):
    return np.where(OBJ[..., None] > 0, np.float32([0.1, 0.8, 0.2]), BG * _shade(f)).astype(np.float32)


def _cleaner(s=None, ok=None, key=None, **kw):
    s = {"grow_px": 4, "soft_px": 2, "grain": "off", "model": "h3", "remove": ["rig"], **(s or {})}
    ok = np.ones((H, W), np.float32) if ok is None else ok
    c = CC.ClearPatch(lambda f: (BG, ok), _plate, lambda f: OBJ, cu.settings(s), False)
    return cu.Cleaner(s, W, H, False, plate=_plate, remove_alphas=lambda f: [OBJ], keep_alphas=lambda f: [],
                      clear=c, key_fill=key, **kw)


def test_level_follows_the_light_of_every_frame(tmp_path):
    frames = [1, 2, 3, 4]
    rj = _cleaner().run(frames, tmp_path, "png16")
    assert rj["counts"]["clear plate"] > 0 and sum(rj["counts"].values()) == rj["counts"]["clear plate"]
    lv = [np.mean(rj["clear"]["level"][str(f)]) for f in frames]
    assert all(a - b > 0.015 for a, b in zip(lv, lv[1:]))
    for f in frames:
        comp = cv2.imread(str(tmp_path / "comp" / f"c_{f:04d}.png"), -1).astype(np.float32) / 65535
        want = BG * _shade(f)
        err = np.abs(comp / want - 1)[OBJ > 0]
        assert np.percentile(err, 95) < 0.02, (f, np.percentile(err, 95))
        assert np.abs(comp - _plate(f))[OBJ == 0][0:1].max() < 1e-3


def test_level_off_and_unrelated_plate():
    c = _cleaner({"tone": False})
    img, _ = c.clear.at(3)
    assert np.array_equal(img, BG)
    other = np.random.default_rng(5).random((H, W, 3)).astype(np.float32)     # nothing in common: no gain, said
    c = CC.ClearPatch(lambda f: (other, np.ones((H, W))), _plate, lambda f: OBJ, cu.settings({"grain": "off"}), False)
    assert np.array_equal(c.at(1)[0], other)
    assert c.notes() and "F1" in c.notes()[0]


def test_box_map_equals_the_whole_map():
    p, ok = _plate(2), np.ones((H, W), bool)
    a = CC.level_map(p, BG, OBJ > 0, ok)
    b = CC.level_map(p, BG, OBJ > 0, ok, (200, 40, 420, 330))
    assert np.abs(a[0][40:330, 200:420] - b[0]).max() < 1e-4 and np.array_equal(a[1][40:330, 200:420], b[1])


def test_model_fills_only_the_holes(tmp_path):
    ok = np.ones((H, W), np.float32)
    ok[:120] = 0
    red = np.zeros((H, W, 3), np.float32)
    red[..., 2] = 1

    def key(f):
        return red, np.ones((H, W), np.float32)
    key.drawn_px = 3.0
    key.tone_gap_px = 3.0
    c = _cleaner(ok=ok, key=key)
    h = c.clear.holes([1])
    assert h["frames"] == [1] and 0.1 < h["share"] < 0.5
    gen = c.clear.hole_mask(lambda f: (cv2.dilate(OBJ, np.ones((21, 21))) > 0).astype(np.float32), 4)
    g = gen(1)
    assert g[100, 320] == 1 and g[200, 320] == 0 and g[124, 320] == 1       # the hole + an overlap, not the rest
    c.gen_mask = gen
    c.run([1], tmp_path, "png")
    src = cv2.imread(str(tmp_path / "source" / "s_0001.png"), -1)
    assert src[90, 320] == cu.SRC_KEY and src[200, 320] == cu.SRC_CLEAN
    comp = cv2.imread(str(tmp_path / "comp" / "c_0001.png"))
    assert tuple(comp[90, 320]) == (0, 0, 255)
    assert np.abs(comp[200, 320] / 255 - (BG * _shade(1))[200, 320]).max() < 0.02     # the band is not cut there
    under = c.clear.under(1)      # the model's picture: the object is gone where the clear plate reaches
    assert np.abs(under[200, 320] - (BG * _shade(1))[200, 320]).max() < 0.02
    assert np.allclose(under[90, 320], _plate(1)[90, 320])


def test_rule_and_valid_area():
    assert CC.clear_first({"fill": "auto"}) and CC.clear_first({"fill": "cleanplate", "prompt_mode": "remove"})
    assert not CC.clear_first({"fill": "lama"}) and not CC.clear_first({"fill": "auto", "prompt_mode": "replace"})
    img = np.full((10, 10, 3), 0.2, np.float32)
    img[:2] = 0                       # the border left by the alignment
    img[5, 5] = -0.1                  # EXR noise below zero is picture
    img[7, 7] = 0                     # black in the plate too
    org = np.full((10, 10, 3), 0.2, np.float32)
    org[7, 7] = 0
    v = CC.valid_area(img, lambda: org)
    assert not v[:2].any() and v[2:].all()


def _model(*a, **k):
    raise RuntimeError("MODEL RUN")


@pytest.fixture
def project(tmp_path, monkeypatch):
    import test_group_compose as G
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import api.cleanup as AC
    from engine.objects import ObjectStore
    s = ObjectStore(tmp_path / "shot" / "matte_desk")
    G._object(s, "rig", G._masks()["legs"], 0)
    img = np.full((G.H, G.W, 3), 120, np.uint8)
    for f in (1, 2):
        cv2.imwrite(str(tmp_path / f"b_{f:04d}.png"), img)
        a = np.full((G.H, G.W, 3), 100, np.uint8)
        cv2.imwrite(str(tmp_path / f"c_{f:04d}.png"), a)
        a[:] = 0                                     # an aligned plate that covers nothing
        cv2.imwrite(str(tmp_path / f"e_{f:04d}.png"), a)
    plates = {"beauty": str(tmp_path / "b_####.png"), "cleanplate": str(tmp_path / "c_####.png")}
    state = {"work_dir": str(s.root), "manifest": {"plates": plates}}
    router, _ = AC.make(STATE=state, objects=lambda: s, plate_size=lambda: (G.W, G.H), work_frames=lambda: [1, 2],
                        proxy_scale=lambda: 1.0, comfy_client=lambda: None, long_job=lambda t: (lambda f: f),
                        refresh_manifest=lambda: state["manifest"])
    for mod in ("h3_fill", "vace_fill", "ltx_fill"):
        m = __import__(f"engine.{mod}", fromlist=["run"])
        monkeypatch.setattr(m, "run", _model)
    app = FastAPI()
    app.include_router(router)
    c = TestClient(app)
    c.put("/api/cleanup", json={"remove": ["rig"], "model": "h3"})
    return c, plates, tmp_path


@pytest.mark.parametrize("fill", ["auto", "cleanplate"])
def test_run_without_any_model(project, fill):
    c, plates, _ = project
    c.put("/api/cleanup", json={"fill": fill})
    r = c.post("/api/cleanup/run")
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["backend"] == "clear plate" and d["counts"]["clear plate"] > 0 and d["counts"]["OpenCV"] == 0
    v = c.get("/api/cleanup").json()["versions"][-1]
    assert v["clear_only"] and not v["has_model"]
    r = c.post(f"/api/cleanup/versions/{v['version']}/recompose")
    assert r.status_code == 409 and "clear plate" in r.json()["detail"]


def test_run_asks_for_the_model_only_when_it_is_needed(project, monkeypatch):
    c, plates, tmp = project
    from engine import h3_fill
    monkeypatch.setattr(h3_fill, "make_anchor", _model)          # Qwen-Image-2.1 comes first since 2026-12-26 (automatic anchors)
    plates["cleanplate_align"] = str(tmp / "e_####.png")          # holes everywhere: the model is needed (missing here)
    r = c.post("/api/cleanup/run")
    assert r.status_code == 409, r.text
    needs = lambda r: any(x in r.json()["detail"] for x in ("MODEL RUN", "niedostępny"))  # noqa: E731  (installed here or not)
    assert needs(r)
    del plates["cleanplate_align"]
    c.put("/api/cleanup", json={"prompt_mode": "replace", "prompt": "a hat"})          # Replace is always the model's
    r = c.post("/api/cleanup/run")
    assert r.status_code == 409 and needs(r)
    c.put("/api/cleanup", json={"prompt_mode": "remove", "fill": "cleanplate"})
    del plates["cleanplate"]
    r = c.post("/api/cleanup/run")
    assert r.status_code == 409 and "nie ma clear plate" in r.json()["detail"]
