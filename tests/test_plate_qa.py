# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""Z26 – plate QA (engine/plate_qa) and repair / `_fix` writing (engine/plate_fix): a synthetic textured pan with a slow
light change plus a missing frame, a +1.5 EV frame, a 30 px shifted frame and a duplicate -> all detected, nothing else."""

import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from engine.plate_fix import fixed_dir_for, repair_frame, write_fixed_plate
from engine.plate_qa import analyze_frames, analyze_plate, load_report, save_report, suggest_method

H, W = 120, 180
N = 24
MISSING, EV, SHIFT, DUP = 7, 11, 15, 18


def _seq(seed=0, step=2):
    rng = np.random.default_rng(seed)
    big = cv2.GaussianBlur(rng.uniform(0.1, 0.9, (H, W + step * N, 3)).astype(np.float32), (0, 0), 1.2)
    frames = {}
    for i in range(N):
        f = i + 1
        img = big[:, step * i:step * i + W].copy() * (1.0 + 0.01 * i)      # slow pan + slow light change (+1 % / frame)
        if f == EV:
            img = img * 2.0 ** 1.5                                         # +1.5 EV
        if f == SHIFT:
            img = np.roll(img, 30, axis=1)                                 # 30 px image jump
        if f == DUP:
            img = frames[f - 1].copy()                                     # duplicate of the previous frame
        frames[f] = np.clip(img, 0, 4).astype(np.float32)
    return frames


def test_analyze_frames_detects_every_defect_without_false_alarms():
    frames = _seq()
    load = lambda f: None if f == MISSING else frames[f]
    rep = analyze_frames(list(range(1, N + 1)), load)
    flags = {f: rep["frames"][f]["flags"] for f in rep["frames"]}
    assert "missing" in flags[MISSING]
    assert "exposure_jump" in flags[EV]
    assert "image_jump" in flags[SHIFT]
    assert "duplicate" in flags[DUP]
    assert sorted(rep["flagged"]) == [MISSING, EV, SHIFT, DUP], rep["flagged"]
    assert suggest_method(rep["frames"][MISSING]) in ("mean", "flow")
    assert suggest_method(rep["frames"][EV]) == "gain"
    assert suggest_method(rep["frames"][SHIFT]) == "flow" and suggest_method(rep["frames"][DUP]) in ("mean", "flow")
    assert suggest_method(rep["frames"][3]) == "keep"
    # a plain smooth sequence: nothing flagged
    clean = _seq_clean()
    rep2 = analyze_frames(list(range(1, N + 1)), lambda f: clean[f])
    assert rep2["flagged"] == [], rep2["flagged"]


def _seq_clean(seed=0, step=2):
    rng = np.random.default_rng(seed)
    big = cv2.GaussianBlur(rng.uniform(0.1, 0.9, (H, W + step * N, 3)).astype(np.float32), (0, 0), 1.2)
    return {i + 1: np.clip(big[:, step * i:step * i + W] * (1.0 + 0.01 * i), 0, 4).astype(np.float32) for i in range(N)}


def test_nan_and_size_flags():
    frames = _seq_clean()
    frames[5] = frames[5].copy(); frames[5][10:20, 10:20] = np.nan
    frames[9] = cv2.resize(frames[9], (W // 2, H // 2))
    rep = analyze_frames(list(range(1, N + 1)), lambda f: frames[f])
    assert "nan" in rep["frames"][5]["flags"] and rep["frames"][5]["nan_px"] == 100
    assert "size" in rep["frames"][9]["flags"]


def test_repair_methods():
    frames = _seq_clean()
    fr = list(range(1, N + 1))
    load = lambda f: frames.get(f)
    img, info = repair_frame(10, "mean", fr, load)
    assert info["method"] == "mean" and np.allclose(img, 0.5 * (frames[9] + frames[11]))
    img, info = repair_frame(10, "flow", fr, load)
    assert info["method"] == "flow" and img.shape == frames[10].shape
    # flow interpolation on a pure pan is closer to the truth than the plain mean (the mean ghosts the texture)
    assert np.abs(img - frames[10]).mean() < np.abs(0.5 * (frames[9] + frames[11]) - frames[10]).mean()
    bright = {**frames, 10: frames[10] * 2.0 ** 1.5}
    img, info = repair_frame(10, "gain", fr, lambda f: bright.get(f))
    assert info["method"] == "gain" and all(0.3 < g < 0.4 for g in info["gain"])
    assert np.abs(img.mean() - frames[10].mean()) < 0.02 * frames[10].mean()
    assert repair_frame(10, "keep", fr, load) == (None, {"method": "keep"})
    with pytest.raises(ValueError):
        repair_frame(10, "nope", fr, load)
    # missing neighbour on one side -> copy of the other
    img, info = repair_frame(1, "mean", fr, load)
    assert info["method"] == "copy" and np.array_equal(img, frames[2])


def _write_png16(d: Path, frames, skip=()):
    d.mkdir(parents=True, exist_ok=True)
    for f, img in frames.items():
        if f in skip:
            continue
        cv2.imwrite(str(d / f"p_{f:04d}.png"), np.clip(img / 4.0 * 65535 + 0.5, 0, 65535).astype(np.uint16))
    return str(d / "p_####.png")


def test_write_fixed_plate_png_hardlinks_and_report(tmp_path):
    frames = _seq()
    pattern = _write_png16(tmp_path / "plate", frames, skip=(MISSING,))
    fr = list(range(1, N + 1))
    rep = analyze_plate(pattern, fr)
    assert MISSING in rep["flagged"] and EV in rep["flagged"]
    p = save_report(tmp_path / "work", "beauty", rep)
    assert load_report(tmp_path / "work", "beauty")["flagged"] == rep["flagged"]
    decisions = {f: suggest_method(rep["frames"][f]) for f in rep["flagged"]}
    plan = write_fixed_plate(pattern, fr, decisions, confirmed=False)
    assert plan["success"] is False and plan["plan"]["hardlinks"] == N - len(decisions)
    res = write_fixed_plate(pattern, fr, decisions, confirmed=True)
    assert res["success"] and set(res["repaired"]) == set(decisions)
    new_dir, new_pattern = fixed_dir_for(pattern)
    assert Path(res["pattern"]) == Path(new_pattern) and (new_dir / "README.txt").exists() and (new_dir / "plate_fix.json").exists()
    assert len(list(new_dir.glob("p_*.png"))) == N                       # the missing frame exists now
    assert res["hardlinks"] + res["copies"] == N - len(decisions)
    # untouched frames: the same file (hard link) or byte-identical copy
    src, dst = Path(pattern.replace("####", "0003")), new_dir / "p_0003.png"
    assert dst.read_bytes() == src.read_bytes()
    if res["hardlinks"]:
        assert os.stat(src).st_ino == os.stat(dst).st_ino
    # repaired frames = the in-memory repair quantised to 16 bit (bitwise)
    img, _ = repair_frame(MISSING, decisions[MISSING], fr, lambda g: None if g == MISSING else
                          cv2.imread(pattern.replace("####", f"{g:04d}"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535.0)
    written = cv2.imread(str(new_dir / f"p_{MISSING:04d}.png"), cv2.IMREAD_UNCHANGED)
    assert written.dtype == np.uint16 and np.array_equal(written, np.clip(img * 65535.0 + 0.5, 0, 65535).astype(np.uint16))
    # the fixed plate passes the QA
    rep2 = analyze_plate(new_pattern, fr)
    assert rep2["flagged"] == [], rep2["flagged"]


def test_write_fixed_plate_exr_keeps_header(tmp_path):
    pytest.importorskip("OpenEXR")
    from engine.exr_io import read_exr, write_exr_like
    import Imath, OpenEXR
    frames = _seq_clean()
    d = tmp_path / "exr"; d.mkdir()
    hdr = OpenEXR.Header(W, H)
    hdr["compression"] = Imath.Compression(Imath.Compression.ZIP_COMPRESSION)
    half = Imath.Channel(Imath.PixelType(Imath.PixelType.HALF))
    hdr["channels"] = {"R": half, "G": half, "B": half, "A": half}
    for f, img in frames.items():
        if f == 5:
            continue
        ch = {"R": img[..., 2], "G": img[..., 1], "B": img[..., 0], "A": np.full((H, W), 0.5, np.float32)}
        write_exr_like(d / f"e_{f:04d}.exr", ch, hdr)
    pattern = str(d / "e_####.exr")
    fr = list(range(1, N + 1))
    res = write_fixed_plate(pattern, fr, {5: "mean"}, confirmed=True)
    assert res["success"] and 5 in res["repaired"]
    ch, h2 = read_exr(Path(res["dir"]) / "e_0005.exr")
    assert set(ch) == {"R", "G", "B", "A"} and np.allclose(ch["A"], 0.5)       # other channels copied from the reference frame
    assert h2["compression"].v == Imath.Compression.ZIP_COMPRESSION
    exp = 0.5 * (frames[4] + frames[6])
    assert np.abs(ch["R"] - exp[..., 2]).max() < 2e-3                           # half precision


def test_api_plate_qa_and_fix(tmp_path, monkeypatch):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_zone_matte import _api_project
    app_module, api, shot, pipe, frames, start = _api_project(tmp_path, monkeypatch)
    # damage one frame of the synthetic plate: remove it (missing)
    import os
    from engine.plate_qa import frame_path
    pattern = app_module.STATE["manifest"]["plates"]["beauty"]
    victim = frames[len(frames) // 2]
    p = frame_path(pattern, victim)
    bak = p.read_bytes()
    p.unlink()
    try:
        r = api.post("/api/plate/qa", json={"plate": "beauty"})
        assert r.status_code == 200, r.text
        assert victim in r.json()["flagged"] and r.json()["suggested"][str(victim)] in ("mean", "flow")
        rep = api.get("/api/plate/qa/beauty").json()
        assert rep["exists"] and "missing" in rep["frames"][str(victim)]["flags"]
        # plan without confirmation: nothing written
        r = api.post("/api/plate/fix", json={"plate": "beauty", "decisions": {str(victim): "mean"}})
        assert r.status_code == 200 and r.json()["success"] is False and r.json()["plan"]["hardlinks"] == len(frames) - 1
        from engine.plate_fix import fixed_dir_for
        new_dir, new_pattern = fixed_dir_for(pattern)
        assert not new_dir.exists()
        r = api.post("/api/plate/fix", json={"plate": "beauty", "decisions": {str(victim): "mean"}, "confirmed": True})
        assert r.status_code == 200 and r.json()["success"], r.text
        assert (new_dir / "README.txt").exists() and frame_path(new_pattern, victim).exists()
        # the project now reads the fixed plate; the manifest file is untouched
        assert Path(app_module.STATE["manifest"]["plates"]["beauty"]) == Path(new_pattern)
        mf = json.loads((tmp_path / "work" / "shot_manifest_SYN.json").read_text(encoding="utf-8"))
        assert Path(mf["plates"]["beauty"]) == Path(pattern)
        r = api.post("/api/plate/qa", json={"plate": "beauty"})
        assert r.status_code == 200 and r.json()["flagged"] == []
    finally:
        p.write_bytes(bak)


def test_still_plate_is_not_a_row_of_duplicates_2026_12_14(tmp_path):
    """A clear plate that is ONE file for the whole shot: checked once, no `duplicate` flags, the cut-out not locked; a
    report written before (87 duplicates) reads the same way; a numbered sequence of equal frames is still flagged."""
    from engine.plate_qa import gate_state, is_still
    img = np.full((90, 120, 3), 90, np.uint8)
    img[20:60, 30:80] = 200
    one = tmp_path / "SHOT_010_PT1.png"
    cv2.imwrite(str(one), img)
    rep = analyze_plate(str(one), range(1, 89))
    assert is_still(str(one)) and rep["still"] and rep["n"] == 1 and rep["n_shot"] == 88 and rep["flagged"] == []
    save_report(tmp_path, "cleanplate", rep)
    assert gate_state(load_report(tmp_path, "cleanplate"), str(one), None)["state"] == "clean"
    old = {"pattern": str(one), "n": 88, "flagged": list(range(2, 89)), "suggested": {str(f): "mean" for f in range(2, 89)},
           "frames": {f: {"flags": ["duplicate"] if f > 1 else []} for f in range(1, 89)}}
    save_report(tmp_path, "cleanplate", old)
    g = gate_state(load_report(tmp_path, "cleanplate"), str(one), None)
    assert g["state"] == "clean" and not g["blocking"]
    missing = analyze_plate(str(tmp_path / "nie_ma.png"), range(1, 89))
    assert missing["flagged"] == [1] and "missing" in missing["frames"][1]["flags"]
    for f in (1, 2, 3):
        cv2.imwrite(str(tmp_path / f"seq.{f:04d}.png"), img)
    seq = str(tmp_path / "seq.####.png")
    assert not is_still(seq) and analyze_plate(seq, [1, 2, 3])["flagged"] == [2, 3]


def _twos(step=20, n=14, noise=1e-5):
    """A whole picture moving 20 px per pose, every pose held for two frames (F1–2, F3–4 …); the copies are not equal
    byte for byte, as in a real plate."""
    rng = np.random.default_rng(3)
    big = cv2.GaussianBlur(rng.uniform(0.1, 0.9, (H, W + step * n, 3)).astype(np.float32), (0, 0), 3)
    out = {}
    for i in range(n):
        pose = big[:, step * (i // 2):][:, :W]
        out[i + 1] = (pose + (noise if i % 2 else 0)).astype(np.float32)
    return out, [[a, a + 1] for a in range(1, n, 2)]


def test_held_frames_are_pictures_not_damage_2026_12_27():
    """Stop motion on twos: the held frames are neither duplicates nor image jumps; a fault of the picture is flagged once,
    a broken copy alone is flagged and taken from the copy next to it, a copy that differs is still checked."""
    from engine.plate_qa import with_copies
    fr = list(range(1, 15))
    ims, groups = _twos()
    plain = analyze_frames(fr, lambda f: ims[f])
    assert any("image_jump" in r["flags"] for r in plain["frames"].values())          # the false alarm of SH180_040
    assert analyze_frames(fr, lambda f: ims[f], groups=groups)["flagged"] == []
    same = {f: ims[f - 1 + f % 2] for f in fr}                                         # copies equal bit for bit
    assert "duplicate" in analyze_frames(fr, lambda f: same[f])["frames"][2]["flags"]
    assert analyze_frames(fr, lambda f: same[f], groups=groups)["flagged"] == []

    lit = {**ims, 7: ims[7] * 3, 8: ims[8] * 3}                                        # the whole pose too bright
    rep = analyze_frames(fr, lambda f: lit[f], groups=groups)
    assert rep["flagged"] == [7] and "exposure_jump" in rep["frames"][7]["flags"] and with_copies([7], rep) == [7, 8]
    rep = analyze_frames(fr, lambda f: None if f == 5 else ims[f], groups=groups)      # the first copy is missing
    assert rep["flagged"] == [5] and rep["copy_of"][5] == 6
    twitch = {f: ims[1].copy() for f in fr}                                            # the puppet twitches in one pose
    spot = np.zeros((H, W), np.float32)
    spot[30:90, 60:120] = 0.5
    for f in (7, 8):
        twitch[f] += cv2.GaussianBlur(spot, (0, 0), 12)[..., None]
    assert analyze_frames(fr, lambda f: twitch[f], groups=groups)["flagged"] == []
    twitch[8] = ims[1].copy()                                                          # the same in one file only = damage
    assert analyze_frames(fr, lambda f: twitch[f], groups=groups)["flagged"] == [7]
    one = {**ims, 6: ims[6] * 3}                                                       # one copy damaged in this plate
    rep = analyze_frames(fr, lambda f: one[f], groups=groups)
    assert 6 in rep["flagged"] and 6 not in rep["copy_of"]


def test_the_repair_goes_to_the_whole_group_2026_12_27(tmp_path):
    fr = list(range(1, 15))
    ims, groups = _twos(noise=0)
    bad = {**ims, 7: ims[7] * 3, 8: ims[8] * 3}
    pattern = _write_png16(tmp_path / "plate", bad, skip=(11,))
    rep = analyze_plate(pattern, fr, groups=groups)
    assert rep["flagged"] == [7, 11]
    save_report(tmp_path, "beauty", rep)
    rep = load_report(tmp_path, "beauty")                                              # frame numbers back from JSON
    plan = write_fixed_plate(pattern, fr, {7: "mean", 11: "mean"}, confirmed=False, rep=rep)["plan"]
    assert sorted(plan["repair"]) == [7, 8, 11]
    res = write_fixed_plate(pattern, fr, {7: "mean", 11: "mean"}, confirmed=True, rep=rep)
    assert sorted(res["repaired"]) == [7, 8, 11] and res["repaired"][11]["method"] == "copy"
    px = lambda f: cv2.imread(res["pattern"].replace("####", f"{f:04d}"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535 * 4
    assert np.array_equal(px(7), px(8)) and np.array_equal(px(11), px(12))
    assert np.abs(px(7) - 0.5 * (ims[6] + ims[9])).max() < 2e-3                        # half-way between the POSES
    assert analyze_plate(res["pattern"], fr, groups=groups)["flagged"] == []
    kept = write_fixed_plate(pattern, fr, {7: "mean", 8: "keep"}, confirmed=False, rep=rep)["plan"]
    assert sorted(kept["repair"]) == [7]                                               # an explicit „keep” of a copy stands


def test_old_report_of_a_stop_motion_shot_does_not_lock_the_cut_out(tmp_path):
    """Duplicates flagged before the groups were used are dropped when the shot is stop motion, kept in ordinary film."""
    from engine.plate_qa import gate_state
    pattern = str(tmp_path / "p_####.png")
    man = tmp_path / "shot_manifest_S.json"
    man.write_text(json.dumps({"first": 1, "last": 4, "plates": {"beauty": pattern}}), encoding="utf-8")
    scan = {"pattern": pattern.replace("\\", "/"), "first": 1, "last": 4, "groups": [[1, 2], [3, 4]], "unread": []}
    save_report(tmp_path, "beauty", {"pattern": pattern, "n": 4, "flagged": [2, 4], "suggested": {"2": "mean", "4": "mean"},
                                     "frames": {f: {"flags": [] if f % 2 else ["duplicate"]} for f in range(1, 5)}})
    for mode, state in (("auto", "clean"), ("off", "undecided")):
        (tmp_path / "project.json").write_text(json.dumps({"manifest_path": str(man), "held_frames": {"mode": mode, "scan": scan}}),
                                               encoding="utf-8")
        assert gate_state(load_report(tmp_path, "beauty"), pattern, None)["state"] == state


def test_api_check_and_repair_of_a_stop_motion_plate(tmp_path, monkeypatch):
    """The check finds the held frames itself, before SAM 3.1; one decision repairs every copy and all of them are marked
    as changed for the objects."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_zone_matte import _api_project
    from engine.plate_qa import frame_path
    app_module, api, shot, pipe, frames, start = _api_project(tmp_path, monkeypatch)
    proj, pattern = app_module.STATE["shot_project"], app_module.STATE["manifest"]["plates"]["beauty"]
    paths = [frame_path(pattern, f) for f in frames]
    bak = [p.read_bytes() for p in paths]
    k = len(frames) // 4 * 2                                            # first copy of a middle pose
    try:
        for i in range(0, len(frames) - 1, 2):
            paths[i + 1].write_bytes(bak[i])
        black = np.full_like(cv2.imread(str(paths[k]), cv2.IMREAD_UNCHANGED), 1)
        for i in (k, k + 1):
            cv2.imwrite(str(paths[i]), black)
        proj.data["held_frames"] = {"mode": "auto"}
        a, b = str(frames[k]), frames[k + 1]
        r = api.post("/api/plate/qa", json={"plate": "beauty"}).json()
        assert proj.data["held_frames"]["scan"]["groups"] and int(a) in r["flagged"] and b not in r["flagged"], r
        dec = {str(f): "mean" if str(f) == a else "keep" for f in r["flagged"]}         # 3 pictures: the ends have no other neighbours
        assert api.put("/api/plate/qa/beauty/decisions", json={"decisions": dec}).status_code == 200
        assert api.get(f"/api/plate/qa/beauty/preview/{a}?method=mean").status_code == 200
        r = api.post("/api/plate/fix", json={"plate": "beauty", "decisions": dec, "confirmed": True}).json()
        assert sorted(r["repaired"]) == sorted([a, str(b)]), r
        assert proj.data["plate_changed"]["beauty"]["frames"] == [int(a), b]
        assert api.get("/api/plate/qa/beauty").json()["gate"]["state"] == "fixed"
    finally:
        for p, x in zip(paths, bak):
            p.write_bytes(x)
