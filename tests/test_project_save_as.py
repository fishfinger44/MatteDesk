# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""„Projekt → Zapisz / Zapisz jako…” (UI v4 2026-12-04, docs/PLAN_UI_PROSTY.md decision 1; engine/project_save.py,
api/project_save.py). Contract: the user's manifest is never written (the new folder gets a new manifest copy with
`work` = the new folder); "full" copies everything, "light" only settings + keys (results cleared in object.json);
absolute paths into the old tool folder are rewritten when the file exists in the copy, paths into the old shot
folder outside it are kept and reported; a target with a manifest / non-empty tool folder is refused; the copy opens
as a project with its objects."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from engine import project_save as psave
from engine.project import ShotProject

W, H = 64, 48


def _seq(d: Path, name: str, first: int, last: int) -> str:
    d.mkdir(parents=True, exist_ok=True)
    for f in range(first, last + 1):
        cv2.imwrite(str(d / f"{name}_{f:04d}.png"), np.full((H, W, 3), 100, np.uint8))
    return str(d / f"{name}_####.png").replace("\\", "/")


def _shot(tmp: Path):
    """A shot: beauty + manifest, tool folder with a proxy, an `_align` plate next to the plate (old shot folder),
    an object with a key (PNG mask), core frames and a run."""
    old = tmp / "work" / "SH010"
    beauty = _seq(tmp / "plates" / "SH010_X1", "SH010_X1", 1, 4)
    m = {"shot": "SH010_X1", "first": 1, "last": 4, "plate_w": W, "plate_h": H, "fps": 25, "colorspace": "sRGB",
         "plates": {"beauty": beauty}}
    old.mkdir(parents=True)
    mp = old / "shot_manifest_SH010_X1.json"
    mp.write_text(json.dumps(m), encoding="utf-8")
    proj = ShotProject.open(mp)
    tool = proj.work_dir
    proxy = _seq(tool / "proxy" / "beauty", "p", 1, 4)
    align = _seq(old / "cleanplate_align", "cp", 1, 4)
    proj.set_plate("beauty_proxy_test", proxy)
    proj.set_plate("cleanplate_align", align)
    od = tool / "objects" / "dana"
    (od / "keys").mkdir(parents=True)
    cv2.imwrite(str(od / "keys" / "k_0002_mask.png"), np.zeros((H, W), np.uint8))
    (od / "keys" / "k_0002.json").write_text(json.dumps({"frame": 2, "mask_path": "keys/k_0002_mask.png"}), encoding="utf-8")
    (od / "object.json").write_text(json.dumps({"name": "dana", "tool": {
        "active_run": "v001", "final_valid": True, "status": "gotowy", "stage_runs": {"matanyone": {"run": "v001"}}}}),
        encoding="utf-8")
    _seq(od / "core", "c", 1, 4)
    (od / "core" / "core.json").write_text("{}", encoding="utf-8")
    (od / "runs" / "v001").mkdir(parents=True)
    (od / "runs" / "v001" / "run.json").write_text(json.dumps({"src": str(od / "core").replace("\\", "/")}), encoding="utf-8")
    (od / "runs" / ".last_run").write_text("1", encoding="utf-8")
    (od / ".last_version").write_text("3", encoding="utf-8")
    return proj, mp, m, proxy, align


def _read(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def test_sizes_full_and_light(tmp_path):
    proj, *_ = _shot(tmp_path)
    s = psave.sizes(proj.work_dir)
    assert s["full"]["files"] > s["light"]["files"] > 0
    assert s["full"]["bytes"] > s["light"]["bytes"] > 0


def test_full_copy_rewrites_tool_paths_and_reports_outside(tmp_path):
    proj, mp, m, proxy, align = _shot(tmp_path)
    before = mp.read_bytes()
    target = tmp_path / "copy" / "SH010_v2"
    r = psave.save_as(mp, proj.work_dir, target, "full")
    assert mp.read_bytes() == before                                   # the user's manifest untouched
    new_tool = target / "matte_desk"
    nm = _read(target / mp.name)
    assert nm["work"] == str(target.resolve()).replace("\\", "/") and nm["plates"]["beauty"] == m["plates"]["beauty"]
    pj = _read(new_tool / "project.json")
    assert pj["work_dir"] == str(new_tool.resolve()).replace("\\", "/")
    assert pj["manifest_path"] == str((target / mp.name).resolve()).replace("\\", "/")
    new_proxy = str(new_tool.resolve() / "proxy" / "beauty" / "p_####.png").replace("\\", "/")
    assert pj["plates_added"]["beauty_proxy_test"] == new_proxy       # into the old tool folder -> rewritten
    assert pj["plates_added"]["cleanplate_align"] == align             # old shot folder, outside the tool -> kept
    assert align in r["outside"] and any(new_proxy in x for x in r["rewritten"])
    # results copied, run.json repointed too
    od = new_tool / "objects" / "dana"
    assert (od / "core" / "c_0001.png").is_file() and (od / "runs" / "v001").is_dir()
    assert _read(od / "runs" / "v001" / "run.json")["src"].startswith(str(new_tool.resolve()).replace("\\", "/"))
    assert _read(od / "object.json")["tool"]["stage_runs"]
    # the old project still points to itself
    assert _read(proj.work_dir / "project.json")["plates_added"]["beauty_proxy_test"] == proxy


def test_light_copy_settings_and_keys_only(tmp_path):
    proj, mp, m, proxy, align = _shot(tmp_path)
    target = tmp_path / "SH010_light"
    r = psave.save_as(mp, proj.work_dir, target, "light")
    new_tool = target / "matte_desk"
    od = new_tool / "objects" / "dana"
    assert (od / "keys" / "k_0002_mask.png").is_file() and (od / "keys" / "k_0002.json").is_file()
    assert (od / ".last_version").is_file()
    assert not (od / "core").exists() and not (od / "runs").exists()
    assert not (new_tool / "proxy" / "beauty").exists()
    tool = _read(od / "object.json")["tool"]
    assert "stage_runs" not in tool and tool["active_run"] == "" and tool["final_valid"] is False
    pj = _read(new_tool / "project.json")
    assert pj["plates_added"]["beauty_proxy_test"] == proxy            # proxy not copied: old path kept + reported
    assert proxy in r["outside"] and align in r["outside"]
    assert r["bytes"] == psave.sizes(proj.work_dir)["light"]["bytes"]


def test_target_refused(tmp_path):
    proj, mp, *_ = _shot(tmp_path)
    with pytest.raises(psave.SaveAsError):
        psave.save_as(mp, proj.work_dir, mp.parent, "full")                       # the open project
    with pytest.raises(psave.SaveAsError):
        psave.save_as(mp, proj.work_dir, proj.work_dir / "x", "full")             # inside its tool folder
    other = tmp_path / "other"
    other.mkdir()
    (other / "shot_manifest_X.json").write_text("{}", encoding="utf-8")
    with pytest.raises(psave.SaveAsError):
        psave.save_as(mp, proj.work_dir, other, "full")                           # a manifest already there
    with pytest.raises(psave.SaveAsError):
        psave.save_as(mp, proj.work_dir, tmp_path / "new", "weird")


def test_cancel_removes_partial_copy(tmp_path):
    proj, mp, *_ = _shot(tmp_path)
    target = tmp_path / "cancelled"

    def stop(step, done, total):
        if done >= 2:
            raise RuntimeError("cancel")
    with pytest.raises(RuntimeError):
        psave.save_as(mp, proj.work_dir, target, "full", progress=stop)
    assert not target.exists()


def test_api_save_dry_run_save_as_and_open(tmp_path):
    import app as app_module
    proj, mp, *_ = _shot(tmp_path)
    c = TestClient(app_module.app)
    old_state = dict(app_module.STATE)
    try:
        app_module.STATE["shot_project"] = None
        assert c.post("/api/project/save", json={}).status_code == 400
        app_module.STATE["shot_project"] = proj
        (proj.work_dir / "project.json").unlink()
        r = c.post("/api/project/save", json={})
        assert r.status_code == 200 and (proj.work_dir / "project.json").is_file()        # „Zapisz” = forced write
        s = c.post("/api/project/save", json={"dry_run": True}).json()["sizes"]
        assert s["full"]["bytes"] > s["light"]["bytes"] > 0
        target = tmp_path / "api_copy"
        r = c.post("/api/project/save", json={"target": str(target), "mode": "full"})
        assert r.status_code == 200, r.text
        assert r.json()["work_root"] == str(target.resolve()).replace("\\", "/")
        assert c.post("/api/project/save", json={"target": str(target), "mode": "full"}).status_code == 409
        o = c.post("/api/project/open_or_create", json={"work_dir": str(target), "plates": {}})
        assert o.status_code == 200, o.text
        assert o.json()["work_dir"].replace("\\", "/").rstrip("/").endswith("api_copy/matte_desk")
        assert (target / "matte_desk" / "objects" / "dana" / "object.json").is_file()
    finally:
        app_module.STATE.clear()
        app_module.STATE.update(old_state)


def test_copy_with_own_manifest_name_2026_12_05(tmp_path):
    """User 2026-12-05: „Zapisz jako…” chooses the folder AND the manifest file name; the name keeps the
    shot_manifest_*.json form (opening finds the shot by it) and project.json points at the new file."""
    proj, mp, m, proxy, align = _shot(tmp_path)
    target = tmp_path / "copy" / "SH010_v3"
    r = psave.save_as(mp, proj.work_dir, target, "light", manifest_name="SH010_v3")
    assert r["manifest_path"].endswith("/shot_manifest_SH010_v3.json") and (target / "shot_manifest_SH010_v3.json").exists()
    assert not (target / mp.name).exists()
    pj = _read(target / "matte_desk" / "project.json")
    assert pj["manifest_path"].endswith("/shot_manifest_SH010_v3.json")
    assert psave.manifest_file_name("", "shot_manifest_A.json") == "shot_manifest_A.json"
    assert psave.manifest_file_name("shot_manifest_B.json", "x") == "shot_manifest_B.json"
    assert psave.manifest_file_name("C:/x/y/C", "x") == "shot_manifest_C.json"
    with pytest.raises(psave.SaveAsError):
        psave.manifest_file_name("bad?name", "x")


def test_save_as_ui_has_folder_and_file_name_2026_12_05():
    root = Path(__file__).resolve().parents[1]
    pm = (root / "static" / "project_menu.js").read_text(encoding="utf-8")
    assert 'id="pmSaveAsBrowse"' in pm and 'id="pmSaveAsName"' in pm and "kind: 'save_manifest'" in pm
    assert "manifest_name: root.querySelector('#pmSaveAsName').value.trim()" in pm
    css = (root / "static" / "css" / "v4_a1_project.css").read_text(encoding="utf-8")
    assert "width: min(560px, 80vw)" not in css                         # the field + 📁 fit inside the modal
    assert "filedialog.asksaveasfilename" in (root / "app.py").read_text(encoding="utf-8")
