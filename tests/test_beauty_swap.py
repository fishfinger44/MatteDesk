"""Replacing the beauty plate with another clip (user decision 2026-12-08, engine/beauty_swap.py): 409 + the plan first,
then every object is deleted (exports stay), the old beauty's proxies / QA go, the project takes the new clip's range and
size; the shot manifest is never written; the same clip again (or its _fix) is not a swap."""
import json
from pathlib import Path

import cv2
import numpy as np

from engine import beauty_swap


def _new_clip(root: Path, first: int, n: int, w: int, h: int) -> str:
    d = root / "clip2"
    d.mkdir(parents=True)
    for f in range(first, first + n):
        cv2.imwrite(str(d / f"other.{f:04d}.png"), np.full((h, w, 3), 90, np.uint8))
    return str(d / f"other.{first:04d}.png")   # one frame of it – like the file picker gives


def test_beauty_swap_deletes_objects_and_takes_the_new_range(tmp_path, monkeypatch):
    from test_zone_matte import _api_project
    app_module, api, shot, pipe, frames, start = _api_project(tmp_path, monkeypatch)
    work = Path(app_module.STATE["work_dir"])
    manifest = sorted(work.parent.glob("shot_manifest_*.json"))[0]
    before = manifest.read_bytes()
    assert (work / "objects" / "obj").is_dir()
    export = work / "export" / "obj_alpha.0001.png"
    export.parent.mkdir(parents=True, exist_ok=True)
    export.write_bytes(b"x")
    (work / "proxy" / "beauty").mkdir(parents=True, exist_ok=True)
    (work / "proxy" / "beauty" / "p.png").write_bytes(b"y" * 10)

    proj = app_module.STATE["shot_project"]
    # the current beauty (or the same file again) is not a swap
    assert not beauty_swap.is_swap(proj, shot.plate_pattern, work)
    clip = _new_clip(tmp_path, 101, 4, 64, 48)
    assert beauty_swap.is_swap(proj, clip, work)

    r = api.post("/api/project/plate/update", json={"plate_name": "beauty", "pattern": clip})
    assert r.status_code == 409, r.text
    plan = r.json()["detail"]["beauty_swap"]
    assert r.json()["detail"]["needs_confirm"] and [o["name"] for o in plan["objects"]] == ["obj"]
    assert plan["freed_bytes"] > 0 and (work / "objects" / "obj").is_dir()   # nothing deleted before the yes

    r = api.post("/api/project/plate/update", json={"plate_name": "beauty", "pattern": clip, "confirm": True})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["beauty_swap"]["deleted"] == ["obj"] and d["opened"]["open_id"] == app_module.STATE["open_id"]
    assert not (work / "objects" / "obj").exists() and not (work / "proxy" / "beauty").exists()
    assert export.is_file()                                                   # exports stay
    p = d["opened"]["project"]
    assert (p["first_frame"], p["last_frame"], p["plate_w"], p["plate_h"]) == (101, 104, 64, 48)
    m = d["manifest"]
    assert (m["first"], m["last"], m["plate_w"], m["plate_h"]) == (101, 104, 64, 48)
    assert m["plates"]["beauty"].endswith("other.####.png")
    assert api.get("/api/objects").json()["objects"] == []
    assert manifest.read_bytes() == before                                    # the shot manifest is never written
    pj = json.loads((work / "project.json").read_text(encoding="utf-8"))
    assert pj["shot_override"]["first"] == 101 and "work_area" not in pj
    # reopening keeps the new clip's range (project.json override), the same clip is no swap any more
    r = api.post("/api/project/open_or_create", json={"work_dir": str(work.parent), "plates": {"beauty": clip}})
    assert r.status_code == 200, r.text
    assert r.json()["project"]["first_frame"] == 101 and r.json()["project"]["last_frame"] == 104


def test_open_dialog_with_another_beauty_asks_first(tmp_path, monkeypatch):
    from test_zone_matte import _api_project
    app_module, api, shot, pipe, frames, start = _api_project(tmp_path, monkeypatch)
    work = Path(app_module.STATE["work_dir"])
    clip = _new_clip(tmp_path, 1, 3, 64, 48)
    body = {"work_dir": str(work.parent), "plates": {"beauty": clip}}
    r = api.post("/api/project/open_or_create", json=body)
    assert r.status_code == 409 and r.json()["detail"]["needs_confirm"]
    assert (work / "objects" / "obj").is_dir()
    r = api.post("/api/project/open_or_create", json={**body, "confirm_beauty_swap": True})
    assert r.status_code == 200, r.text
    assert not (work / "objects" / "obj").exists()
    assert (r.json()["project"]["first_frame"], r.json()["project"]["last_frame"]) == (1, 3)
    # the new clip in the field again: a plain open, no question
    assert api.post("/api/project/open_or_create", json=body).status_code == 200
    # back to the manifest's clip = another swap; no objects left -> no question, its range comes back
    back = {"work_dir": str(work.parent), "plates": {"beauty": shot.plate_pattern}}
    r = api.post("/api/project/open_or_create", json=back)
    assert r.status_code == 200 and r.json()["project"]["first_frame"] == shot.first
    assert r.json()["project"]["last_frame"] == shot.last


def test_beauty_replaced_before_the_swap_existed_is_a_swap(tmp_path, monkeypatch):
    """plates_added.beauty already points at another clip, the range is still the old one (2026-12-08 project):
    the same clip in the field asks and then takes its range."""
    from test_zone_matte import _api_project
    app_module, api, shot, pipe, frames, start = _api_project(tmp_path, monkeypatch)
    work = Path(app_module.STATE["work_dir"])
    clip = _new_clip(tmp_path, 1, 3, 64, 48)
    proj = app_module.STATE["shot_project"]
    pat = str(Path(clip).parent / "other.####.png").replace("\\", "/")
    proj.set_plate("beauty", pat)   # the old way: no range, objects kept
    assert beauty_swap.is_swap(proj, pat, work)
    body = {"work_dir": str(work.parent), "plates": {"beauty": pat}}
    assert api.post("/api/project/open_or_create", json=body).status_code == 409
    r = api.post("/api/project/open_or_create", json={**body, "confirm_beauty_swap": True})
    assert r.status_code == 200, r.text
    assert (r.json()["project"]["first_frame"], r.json()["project"]["last_frame"]) == (1, 3)
    assert not beauty_swap.is_swap(app_module.STATE["shot_project"], pat, work)


def test_swap_without_objects_needs_no_confirmation(tmp_path, monkeypatch):
    """Nothing the user made is deleted (no objects): the new beauty is taken at once, with its range."""
    from test_zone_matte import _api_project
    app_module, api, shot, pipe, frames, start = _api_project(tmp_path, monkeypatch)
    work = Path(app_module.STATE["work_dir"])
    for o in (work / "objects").iterdir():
        if o.is_dir():
            import shutil
            shutil.rmtree(o)
    clip = _new_clip(tmp_path, 1, 3, 64, 48)
    r = api.post("/api/project/plate/update", json={"plate_name": "beauty", "pattern": clip})
    assert r.status_code == 200, r.text
    assert (r.json()["opened"]["project"]["first_frame"], r.json()["opened"]["project"]["last_frame"]) == (1, 3)
