"""A shot folder moved from another machine (2026-12-09): the read-only manifest still names the old `work` folder and
old plate paths (another user's home - PermissionError on mkdir). Opening uses the manifest's own folder, repoints the
tool's own paths, and the same beauty at its new path is a relink, not a beauty swap (objects stay)."""
import json
from pathlib import Path

import cv2
import numpy as np

from engine import beauty_swap
from engine.project import ShotProject


def _seq(d: Path, name: str, first: int, n: int, w: int = 64, h: int = 48) -> str:
    d.mkdir(parents=True, exist_ok=True)
    for f in range(first, first + n):
        cv2.imwrite(str(d / f"{name}_{f:04d}.png"), np.full((h, w, 3), 80, np.uint8))
    return str(d / f"{name}_####.png").replace("\\", "/")


def test_moved_project_opens_in_manifest_folder(tmp_path):
    old = "Z:/no_such_machine/Users/someone/MD_REAL_PROJECT"
    shot = tmp_path / "work" / "SH010"
    beauty = _seq(tmp_path / "plates" / "SH010_X1", "SH010_X1", 1001, 4)
    tool = shot / "matte_desk"
    (tool / "objects" / "obj").mkdir(parents=True)
    (tool / "export").mkdir()
    old_tool = f"{old}/work/SH010/matte_desk"
    (tool / "project.json").write_text(json.dumps({
        "schema": 1, "plates_added": {}, "plates_hidden": [], "work_dir": old_tool,
        "manifest_path": f"{old}/work/SH010/shot_manifest_SH010.json"}), encoding="utf-8")
    (tool / "outputs.json").write_text(json.dumps({"export_root": f"{old_tool}/export"}), encoding="utf-8")
    m = {"shot": "SH010", "first": 1001, "last": 1004, "plate_w": 64, "plate_h": 48, "work": f"{old}/work/SH010",
         "plates": {"beauty": f"{old}/plates/SH010_X1/SH010_X1_####.png", "backlit": "", "cleanplate": ""}}
    mp = shot / "shot_manifest_SH010.json"
    mp.write_text(json.dumps(m), encoding="utf-8")
    before = mp.read_bytes()

    proj = ShotProject.open(mp, {})
    assert proj.work_dir.resolve() == tool.resolve()
    assert not Path(old).exists()
    assert mp.read_bytes() == before                                     # the manifest stays read-only
    out = json.loads((tool / "outputs.json").read_text(encoding="utf-8"))
    assert out["export_root"] == str(tool.resolve()).replace("\\", "/") + "/export"

    # the same clip at its new path: relink, not a swap; another clip is still a swap
    assert beauty_swap.is_relink(proj, beauty)
    assert not beauty_swap.is_swap(proj, beauty, proj.work_dir)
    other = _seq(tmp_path / "plates" / "OTHER", "OTHER", 1001, 4)
    assert beauty_swap.is_swap(proj, other, proj.work_dir)
    longer = _seq(tmp_path / "plates2" / "SH010_X1", "SH010_X1", 1001, 6)
    assert beauty_swap.is_swap(proj, longer, proj.work_dir)             # same name, other range = swap


def test_existing_work_folder_is_still_used(tmp_path):
    shot = tmp_path / "shot"
    shot.mkdir()
    real_work = tmp_path / "elsewhere"
    real_work.mkdir()
    beauty = _seq(tmp_path / "pl", "B", 1, 2)
    mp = shot / "shot_manifest_B.json"
    mp.write_text(json.dumps({"shot": "B", "first": 1, "last": 2, "plate_w": 64, "plate_h": 48,
                              "work": str(real_work), "plates": {"beauty": beauty}}), encoding="utf-8")
    proj = ShotProject.open(mp, {})
    assert proj.work_dir.resolve() == (real_work / "matte_desk").resolve()
    assert not beauty_swap.is_relink(proj, beauty)                       # current beauty exists: nothing to relink
