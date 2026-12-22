# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""EXR files are written in ONE place, engine/exr_io.save (user decision 2026-12-15), with the library's threads on."""
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pytest

from engine import exr_io

ROOT = Path(__file__).resolve().parents[1]
CV2_EXR_OK = {"comfy_io.py", "clean.py"}     # uncompressed ComfyUI inputs, small gain maps


def test_no_other_exr_writer():
    bad = []
    for p in [ROOT / "app.py", *(ROOT / "api").rglob("*.py"), *(ROOT / "engine").rglob("*.py")]:
        src = p.read_text(encoding="utf-8")
        if p.name != "exr_io.py" and re.search(r"OpenEXR\.OutputFile\(|\.writePixels\(|OpenEXR\.File\([^)]*\)\.write", src):
            bad.append(p.name)
        if p.name not in CV2_EXR_OK and re.search(r"imwrite\([^\n]*\.exr", src):
            bad.append(p.name + " (cv2)")
    assert not bad, f"write EXR through engine.exr_io.save: {bad}"


def test_threads_on_here_and_off_in_pool_processes(monkeypatch):
    import OpenEXR
    if not hasattr(OpenEXR, "global_thread_count"):
        pytest.skip("OpenEXR < 3.3")
    from engine.procpool import run_frames
    monkeypatch.delenv("MD_EXR_THREADS", raising=False)
    try:
        assert exr_io.set_threads() >= 1 and OpenEXR.global_thread_count() >= 1
        assert run_frames(_threads, [0, 1], workers=2) == [0, 0]
    finally:
        exr_io.set_threads()


def _threads(_):
    import OpenEXR
    return OpenEXR.global_thread_count()


def test_float_exr_reads_back_in_cv2_order(tmp_path):
    img = np.random.default_rng(0).random((40, 60, 4)).astype(np.float32) * 5
    for c in (3, 4):
        exr_io.write_float_exr(tmp_path / "a.exr", img[..., :c])
        assert np.array_equal(cv2.imread(str(tmp_path / "a.exr"), cv2.IMREAD_UNCHANGED), img[..., :c])


def test_a_replaced_clear_plate_drops_the_old_aligned_version(tmp_path):
    from engine.align import PLATE_REPLACED, stale_report_reason
    from engine.project import ShotProject
    p = ShotProject.__new__(ShotProject)
    p._manifest, p.data, p.save = {"plates": {"cleanplate": "a/PT1.exr"}}, {}, lambda: None
    p.set_plate("cleanplate_align", "a_align/PT1_####.exr")
    p.set_plate("cleanplate", "a/PT1.exr")
    assert p.data["plates_added"]["cleanplate_align"]          # the same file: kept
    p.set_plate("cleanplate", "a/PT2.exr")
    assert p.data["plates_added"] == {"cleanplate": "a/PT2.exr"}
    (tmp_path / "project.json").write_text(json.dumps({"plates_added": p.data["plates_added"]}), encoding="utf-8")
    rep = {"plate_name": "cleanplate", "frames": [], "checks": {"aux_pattern": "a/PT1.exr"}}
    assert stale_report_reason(rep, tmp_path) == PLATE_REPLACED
    rep["checks"]["aux_pattern"] = "a/PT2.exr"
    assert stale_report_reason(rep, tmp_path) == ""


def _plate(path, half=True, alpha=False, seed=0):
    import Imath
    import OpenEXR
    rng = np.random.default_rng(seed)
    names = ["R", "G", "B"] + (["A"] if alpha else [])
    hdr = OpenEXR.Header(64, 48)
    pt = Imath.PixelType(Imath.PixelType.HALF if half else Imath.PixelType.FLOAT)
    hdr["channels"] = {c: Imath.Channel(pt) for c in names}
    exr_io.save(path, hdr, {c: rng.random((48, 64)).astype(np.float32) * 3 - 0.5 for c in names})


@pytest.mark.parametrize("half", [True, False])
@pytest.mark.parametrize("alpha", [True, False])
def test_write_like_the_source_and_threaded_read(tmp_path, half, alpha):
    src, dst = tmp_path / "s.exr", tmp_path / "d.exr"
    _plate(src, half, alpha)
    assert exr_io.is_half(src) is half
    assert np.array_equal(exr_io.read_rgb_threaded(src), exr_io.read_rgb(src))
    img = np.random.default_rng(1).random((48, 64, 3)).astype(np.float32) * 9 - 1
    exr_io.write_rgb_like(dst, img, src)
    assert np.array_equal(exr_io.read_rgb(dst), img.astype(np.float16).astype(np.float32) if half else img)
    if alpha:       # copied untouched
        assert np.array_equal(exr_io.read_exr(dst)[0]["A"], exr_io.read_exr(src)[0]["A"])
    with pytest.raises(ValueError):
        exr_io.write_rgb_like(dst, img[:-1], src)


def test_frame_writer_raises_the_write_error():
    from engine.frame_writer import FrameWriter
    done = []
    w = FrameWriter(done.append)
    for i in range(9):
        w.put(i)
    w.close()
    assert sorted(done) == list(range(9))
    w = FrameWriter(lambda i: 1 / 0)
    w.put(1)
    with pytest.raises(ZeroDivisionError):
        w.close()


def test_a_still_next_to_another_sequence_stays_itself(tmp_path):
    from engine.ingest import MediaInspector
    for n in ("b_0001", "b_0002", "b_0003", "PT2"):
        _plate(tmp_path / f"{n}.exr")
    d = str(tmp_path).replace("\\", "/")
    assert MediaInspector.resolve_sequence_pattern(f"{d}/PT2.exr")["pattern"] == f"{d}/PT2.exr"
    assert MediaInspector.resolve_sequence_pattern(f"{d}/b_0002.exr")["pattern"].endswith("b_####.exr")
