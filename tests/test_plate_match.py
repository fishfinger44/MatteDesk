# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""Plate CONTENT check (2026-11-06, engine/plate_match.py): a backlit / clear plate of the right size from another shot or
with a shifted frame used to pass silently. Same scene at another exposure without the object = ok, shifted = shifted (with the
shift), another image = other (a warning, the plate is used), missing frames counted; the
result is cached in the work folder, never in the shot manifest. Thresholds come from SH010 (real) – here synthetic."""
import os

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from engine import plate_match as pm  # noqa: E402

W, H = 640, 400


def scene(seed: int) -> np.ndarray:
    """A textured scene (blobs + lines) as linear float RGB."""
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), 0.2, np.float32)
    for _ in range(60):
        c = tuple(float(x) for x in rng.random(3) * 0.8 + 0.1)
        cv2.circle(img, (int(rng.integers(0, W)), int(rng.integers(0, H))), int(rng.integers(5, 40)), c, -1)
    for _ in range(25):
        c = tuple(float(x) for x in rng.random(3))
        cv2.line(img, (int(rng.integers(0, W)), int(rng.integers(0, H))), (int(rng.integers(0, W)), int(rng.integers(0, H))), c, 3)
    return cv2.GaussianBlur(img, (0, 0), 1.0)


def write_seq(d, name, frames, make):
    d.mkdir(parents=True, exist_ok=True)
    for f in frames:
        cv2.imwrite(str(d / f"{name}_{f:04d}.exr"), make(f).astype(np.float32))
    return str(d / f"{name}_####.exr").replace("\\", "/")


@pytest.fixture()
def seqs(tmp_path):
    base = scene(1)
    obj = lambda f: (cv2.circle(base.copy(), (200 + 4 * f, 200), 50, (0.9, 0.6, 0.5), -1))   # noqa: E731 – the object moves
    beauty = write_seq(tmp_path / "b", "beauty", range(1, 13), obj)
    clean = write_seq(tmp_path / "c", "clean", range(1, 13), lambda f: base * 0.25)              # no object, 2 stops darker
    shift = np.float32([[1, 0, 9], [0, 1, -6]])
    shifted = write_seq(tmp_path / "s", "shifted", range(1, 13), lambda f: cv2.warpAffine(base * 2.0, shift, (W, H), borderMode=cv2.BORDER_REFLECT))
    other = write_seq(tmp_path / "o", "other", range(1, 13), lambda f: scene(7))
    partial = write_seq(tmp_path / "p", "partial", range(1, 9), lambda f: base)
    return {"beauty": beauty, "clean": clean, "shifted": shifted, "other": other, "partial": partial, "tmp": tmp_path}


def test_same_scene_shifted_other_and_missing(seqs):
    b = seqs["beauty"]
    ok = pm.check(b, seqs["clean"])
    assert ok["state"] == "ok" and ok["score"] > 0.4 and ok["shift_px"] <= pm.SHIFT_OK_PX and ok["missing"] == 0
    sh = pm.check(b, seqs["shifted"])
    assert sh["state"] == "shifted" and abs(sh["dx"] - 9) < 1.5 and abs(sh["dy"] + 6) < 1.5
    ot = pm.check(b, seqs["other"])
    assert ot["state"] == "other" and ot["score"] < pm.SCORE_OTHER
    pa = pm.check(b, seqs["partial"])
    assert pa["state"] == "ok" and pa["missing"] == 4 and pa["missing_first"] == [9, 10, 11, 12]
    assert "brak 4 klatek" in pm.describe(pa) and pm.describe(ot).startswith("⚠") and pm.describe(sh).startswith("⚠")
    assert pm.check(b, str(seqs["tmp"] / "none" / "x_####.exr"))["state"] == "unknown"


def test_cache_in_the_work_folder_and_another_shot_is_only_a_warning(seqs):
    work = seqs["tmp"] / "work"
    work.mkdir()
    b = seqs["beauty"]
    assert pm.cached(work, b, seqs["other"]) is None
    r = pm.run(work, b, seqs["other"])
    assert (work / pm.CACHE_NAME).exists() and pm.cached(work, b, seqs["other"]) == r
    assert r["state"] == "other" and "wygląda na inne ujęcie" in pm.describe(r)
    # user 2026-12-14: who loads a plate means it – it is used, only a wrong resolution keeps it out (test_aux_plate_size)
    from engine.pipeline import ObjectPipeline
    pipe = ObjectPipeline(work, b, W, H, client=None, backlit_pattern=seqs["other"], cleanplate_pattern=seqs["clean"])
    assert pipe.plates_skipped == {} and pipe.backlit is not None and pipe.clean is not None


def test_ensure_runs_once_in_the_background(seqs):
    import time
    work = seqs["tmp"] / "work2"
    work.mkdir()
    assert pm.ensure(work, seqs["beauty"], seqs["shifted"]) is None   # started
    t0 = time.time()
    while pm.cached(work, seqs["beauty"], seqs["shifted"]) is None and time.time() - t0 < 30:
        time.sleep(0.1)
    assert pm.ensure(work, seqs["beauty"], seqs["shifted"])["state"] == "shifted"


def test_stage0_pill_and_api_fields():
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    js = (root / "static" / "stage0.js").read_text(encoding="utf-8")
    assert "p.content_note" in js and "'pending'" in js
    app = (root / "app.py").read_text(encoding="utf-8")
    assert "_plate_content(name, pattern" in app and '"mismatch": _aux_mismatch(name, pattern, manifest)' in app


def test_remeasure_forgets_only_this_plate(seqs):
    """„↻” drops the stored result of one plate; a leftover `_overrides` of an older project does no harm."""
    from engine.jsonio import write_json
    work = seqs["tmp"] / "work3"
    work.mkdir()
    b, o = seqs["beauty"], seqs["other"]
    write_json(work / pm.CACHE_NAME, {"_overrides": {o: True}})
    pm.run(work, b, o)
    pm.run(work, b, seqs["clean"])
    pm.forget(work, o)
    assert pm.cached(work, b, o) is None and pm.cached(work, b, seqs["clean"]) is not None


def test_stage0_content_buttons_2026_11_07():
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    js = (root / "static" / "stage0.js").read_text(encoding="utf-8")
    assert "contentButtons(p)" in js and "'remeasure'" in js and "override" not in js
    assert '@app.post("/api/project/plate/{name}/content")' in (root / "app.py").read_text(encoding="utf-8")


def test_still_clean_plate_2026_12_14(seqs):
    """SH180: the clean plate is ONE file (SH180_010_PT1.exr, no ####) – frames_of raised IndexError „no such group”
    in every ObjectPipeline (SAM 3.1 „Update changes”). A still stands for every beauty frame; %05d / ##### work too."""
    still = seqs["tmp"] / "pt" / "SH180_010_PT1.exr"
    still.parent.mkdir()
    cv2.imwrite(str(still), (scene(1) * 0.25).astype(np.float32))
    p = str(still).replace("\\", "/")
    assert pm.is_still(p) and pm.frames_of(p) == {}
    r = pm.check(seqs["beauty"], p)
    assert r["state"] == "ok" and r["missing"] == 0 and r["plate_count"] == 12
    work = seqs["tmp"] / "work"
    work.mkdir()
    pm.run(work, seqs["beauty"], p)
    assert pm.cached(work, seqs["beauty"], p)["state"] == "ok"
    d = seqs["tmp"] / "pad"
    d.mkdir()
    for f in (1, 2):
        cv2.imwrite(str(d / f"x_{f:05d}.exr"), np.zeros((8, 8), np.float32))
    assert sorted(pm.frames_of(str(d / "x_%05d.exr"))) == [1, 2] == sorted(pm.frames_of(str(d / "x_#####.exr")))


def test_big_object_over_a_soft_set_is_not_another_shot_2026_12_14(tmp_path):
    """SH180: the creature fills the frame, the set is defocused – no common edges (score -0.11), yet outside it the
    clear plate is the same picture. The in-place brightness compare accepts it; another shot, the plate mirrored and
    two flat black frames stay „other”; an old stored „other” is measured again."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    horizon = 300 + 20 * np.sin(x / 60) + 25 * np.exp(-((x - 560) / 30) ** 2) * -2
    base = np.repeat((0.004 * (1 + x / W * 2) + 5.0 / (1 + np.exp(-(y - horizon) / 4)))[..., None], 3, axis=2)
    tex = cv2.GaussianBlur(np.random.default_rng(3).random((H, W, 3)).astype(np.float32), (0, 0), 1.2) * 0.6 + 0.02

    def beauty(f):
        img = base.copy()
        m = np.zeros((H, W), np.uint8)
        cv2.ellipse(m, (270 + 3 * f, 260), (150, 190), 0, 0, 360, 1, -1)
        img[m > 0] = tex[m > 0]
        return img
    b = write_seq(tmp_path / "b", "b", range(1, 5), beauty)
    still = lambda n, img: (cv2.imwrite(str(tmp_path / f"{n}.exr"), img.astype(np.float32)), str(tmp_path / f"{n}.exr").replace("\\", "/"))[1]   # noqa: E731
    good = pm.check(b, still("clean", base * 0.5))
    assert good["score"] < pm.SCORE_OTHER and good["state"] == "ok" and good["bg"]["ok"], good
    assert "tło zgodne" in pm.describe(good)
    assert pm.check(b, still("other", scene(7)))["state"] == "other"
    assert pm.check(b, still("mirror", base[:, ::-1].copy()))["state"] == "other"
    black = np.full((H, W), 0.003, np.float32)
    assert not pm.background_match(black, black)["ok"]
    work = tmp_path / "work"
    work.mkdir()
    from engine.jsonio import write_json
    p = still("clean", base * 0.5)
    write_json(work / pm.CACHE_NAME, {pm.cache_key(b, p): {"state": "other", "score": -0.114}})
    assert pm.cached(work, b, p) is None
