# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""Scan / recover a moved matte_desk/ folder (engine/project_scan.py, api/project_scan.py; user decision 2026-11-24).
Contract: the scan never writes; recovery creates the missing manifest only when there is none, never touches the
old manifest, repoints the tool's project.json / outputs.json, and the shot then opens with every object."""
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from engine import project_scan as ps
from engine.project import ShotProject

W, H = 64, 48


def _seq(d: Path, name: str, first: int, last: int, w: int = W, h: int = H) -> str:
    d.mkdir(parents=True, exist_ok=True)
    for f in range(first, last + 1):
        cv2.imwrite(str(d / f"{name}_{f:04d}.png"), np.full((h, w, 3), 100, np.uint8))
    return str(d / f"{name}_####.png").replace("\\", "/")


def _old_shot(tmp: Path):
    """Old layout: shot folder with the beauty and the manifest, matte_desk/ next to it, two objects + a group."""
    old = tmp / "plates" / "SH010_X1"
    beauty = _seq(old, "SH010_X1", 1, 5)
    tool = old / "matte_desk"
    m = {"shot": "SH010_X1", "first": 1, "last": 5, "plate_w": W, "plate_h": H, "fps": 25, "colorspace": "sRGB",
         "plates": {"beauty": beauty}}
    (old / "shot_manifest_SH010_X1.json").write_text(json.dumps(m), encoding="utf-8")
    ShotProject.open(old / "shot_manifest_SH010_X1.json")
    pj = json.loads((tool / "project.json").read_text(encoding="utf-8"))
    pj["plates_added"] = {"cleaned": str(old / "inpaint" / "c_####.png").replace("\\", "/")}
    _seq(old / "inpaint", "c", 1, 5)
    (tool / "project.json").write_text(json.dumps(pj), encoding="utf-8")
    for name, extra in (("a", {"group": "g"}), ("b", {"group": "g"}),
                        ("g", {"kind": "group", "members": ["a", "b"],
                               "tool": {"active_run": "v001", "stage_runs": {"videomama": {}}}})):
        od = tool / "objects" / name
        od.mkdir(parents=True)
        (od / "object.json").write_text(json.dumps({"name": name, **extra}), encoding="utf-8")
        if name != "g":
            (od / "core").mkdir()
            for f in range(1, 6):
                cv2.imwrite(str(od / "core" / f"c_{f:04d}.png"), np.zeros((H, W), np.uint8))
    (tool / "objects" / "g" / "runs" / "v001").mkdir(parents=True)
    exp = str(tool / "export" / "mattes" / "g" / "g_####.exr").replace("\\", "/")
    (tool / "outputs.json").write_text(json.dumps({"objects": [{"name": "g", "matte": exp}],
                                                   "export_dir": str(tool / "export").replace("\\", "/")}),
                                       encoding="utf-8")
    return old, tool, beauty


def _move(tmp: Path, tool: Path, keep_manifest=True) -> Path:
    new = tmp / "work" / "SH010"
    new.mkdir(parents=True)
    shutil.move(str(tool), str(new / "matte_desk"))
    if not keep_manifest:
        for m in tool.parent.glob("shot_manifest_*.json"):
            m.unlink()
    return new


def test_scan_moved_folder_reads_objects_and_finds_beauty(tmp_path):
    old, tool, beauty = _old_shot(tmp_path)
    new = _move(tmp_path, tool, keep_manifest=False)
    before = {p: p.stat().st_mtime_ns for p in new.rglob("*") if p.is_file()}
    s = ps.scan(new)
    assert s["found"] and s["recoverable"] and s["moved"] and not s["manifest_found"]
    assert (s["shot"], s["first"], s["last"], s["plate_w"], s["plate_h"]) == ("SH010_X1", 1, 5, W, H)
    objs = {o["name"]: o for o in s["objects"]}
    assert objs["a"]["computed"] == ["SAM 3.1"] and objs["a"]["core_frames"] == 5 and objs["a"]["group"] == "g"
    assert objs["g"]["kind"] == "group" and objs["g"]["members"] == ["a", "b"]
    assert objs["g"]["computed"] == ["VideoMaMa"] and objs["g"]["runs"] == ["v001"] and objs["g"]["exported"]
    assert s["beauty_candidates"][0]["pattern"] == beauty
    assert {p: p.stat().st_mtime_ns for p in new.rglob("*") if p.is_file()} == before   # read only
    # the matte_desk folder itself picked -> same shot folder
    assert ps.scan(new / "matte_desk")["work_root"] == s["work_root"]
    assert ps.scan(tmp_path)["found"] is False


def test_recover_creates_manifest_and_opens_with_objects(tmp_path):
    old, tool, beauty = _old_shot(tmp_path)
    new = _move(tmp_path, tool, keep_manifest=False)
    r = ps.recover(new)
    mp = new / "shot_manifest_SH010_X1.json"
    assert Path(r["manifest_path"]) == mp and r["beauty"] == beauty
    m = json.loads(mp.read_text(encoding="utf-8"))
    assert (m["first"], m["last"], m["plate_w"], m["plate_h"], m["fps"]) == (1, 5, W, H, 25)
    proj = ShotProject.open(mp)
    assert proj.work_dir.resolve() == (new / "matte_desk").resolve()
    assert sorted(p.name for p in (proj.work_dir / "objects").iterdir()) == ["a", "b", "g"]
    assert proj.data["plates_added"]["cleaned"].startswith(str(old).replace("\\", "/"))   # still on disk: kept
    out = json.loads((new / "matte_desk" / "outputs.json").read_text(encoding="utf-8"))
    nt = str((new / "matte_desk").resolve()).replace("\\", "/")
    assert out["objects"][0]["matte"].startswith(nt) and out["export_dir"].startswith(nt)
    with pytest.raises(ps.RecoverError):           # manifest exists now: never written again
        ps.recover(new)


def test_recover_copies_old_manifest_without_touching_it(tmp_path):
    old, tool, beauty = _old_shot(tmp_path)
    old_m = old / "shot_manifest_SH010_X1.json"
    raw = old_m.read_bytes()
    new = _move(tmp_path, tool, keep_manifest=True)
    s = ps.scan(new)
    assert s["old_manifest_exists"] and s["beauty_candidates"][0]["why"] == "stary manifest"
    ps.recover(new)
    assert old_m.read_bytes() == raw
    m = json.loads((new / "shot_manifest_SH010_X1.json").read_text(encoding="utf-8"))
    assert m["colorspace"] == "sRGB" and m["work"] == str(new.resolve()).replace("\\", "/")


def test_recover_remaps_missing_added_plate_and_refuses_wrong_beauty(tmp_path):
    old, tool, beauty = _old_shot(tmp_path)
    new = _move(tmp_path, tool, keep_manifest=False)
    shutil.move(str(old / "inpaint"), str(new / "inpaint"))       # the cleaned plate moved with the shot
    wrong = _seq(tmp_path / "other", "x", 1, 3)
    with pytest.raises(ps.RecoverError, match="Klatki"):
        ps.recover(new, wrong)
    big = _seq(tmp_path / "big", "y", 1, 5, w=W * 2)
    with pytest.raises(ps.RecoverError, match="Rozdzielczo"):
        ps.recover(new, big)
    assert not any(new.glob("shot_manifest_*.json"))
    r = ps.recover(new, beauty)
    pj = json.loads((new / "matte_desk" / "project.json").read_text(encoding="utf-8"))
    assert pj["plates_added"]["cleaned"] == str(new.resolve() / "inpaint" / "c_####.png").replace("\\", "/")
    assert len(r["remapped"]) == 1 and not r["missing"]


def test_api_scan_and_recover(tmp_path):
    import app as app_module
    old, tool, beauty = _old_shot(tmp_path)
    new = _move(tmp_path, tool, keep_manifest=False)
    c = TestClient(app_module.app)
    s = c.post("/api/project/scan", json={"dir_path": str(new)}).json()
    assert s["found"] and len(s["objects"]) == 3
    assert c.post("/api/project/recover", json={"dir_path": str(new), "beauty": beauty}).status_code == 200
    assert c.post("/api/project/recover", json={"dir_path": str(new)}).status_code == 409
