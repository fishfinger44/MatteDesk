# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 3 local correction (user request 2026-10-12): a click changes ONLY the hole / leak under it.

- engine/correct.py: seeds inside the mask, component under the click (with snapping), every pixel outside the
  changed region identical to the current mask.
- POST /api/object/{o}/correct/{f}: + in a hole of the core -> the hole is filled, nothing else changes;
  - on a leak -> only the leak is removed; result saved at once as a key `correction` (undo works);
  overlay views delta_add / delta_remove; brush keys build on the existing key of the frame.
"""

import cv2
import numpy as np

from engine.correct import component_at, local_correction, seed_points
from test_ui_stages_api import _open


def test_seed_points_inside_and_spread():
    m = np.zeros((200, 300), bool)
    m[40:160, 50:250] = True
    pts = seed_points(m, n=8)
    assert 3 <= len(pts) <= 8
    assert all(m[int(y), int(x)] for x, y in pts)
    far = seed_points(m, n=8, exclude=(150, 100), exclude_r=60)
    assert all(np.hypot(x - 150, y - 100) >= 60 for x, y in far)


def test_local_correction_changes_only_the_clicked_region():
    base = np.zeros((100, 100), bool)
    base[20:80, 20:80] = True
    base[45:55, 45:55] = False            # hole
    sam = np.zeros_like(base)
    sam[18:82, 18:82] = True              # SAM3 also grows the outline a bit (must NOT be taken)
    new, comp = local_correction(base, sam, (50, 50), "add")
    assert comp.sum() == 100 and new[45:55, 45:55].all()
    outside = ~comp
    assert np.array_equal(new[outside], base[outside])
    # snapping: click 5 px beside the hole still finds it; far away -> nothing
    assert component_at(sam & ~base, (50, 58)).sum() > 0
    assert local_correction(base, sam, (5, 5), "add")[1].sum() == 0

    leak = base.copy()
    leak[30:40, 80:95] = True             # leak attached to the right edge
    new, comp = local_correction(leak, base | (sam & False), (90, 35), "remove")
    assert comp.sum() == 150 and not new[30:40, 80:95].any()
    assert np.array_equal(new[~comp], leak[~comp])


def _core_dir(tmp_path):
    return tmp_path / "work" / "matte_desk" / "objects" / "puppet"


def test_api_correct_fills_hole_and_removes_leak(tmp_path, monkeypatch):
    api, shot, mf = _open(tmp_path, monkeypatch)
    f = shot.first + 2
    puppet = shot.masks[f] > 0.5
    ys, xs = np.nonzero(puppet)
    cx, cy = int(np.median(xs)), int(np.median(ys))
    # core of the frame = puppet with a hole
    base = puppet.copy()
    cv2.circle(base.view(np.uint8), (cx, cy), 6, 0, -1)
    hole = puppet & ~base
    assert hole.sum() > 50
    od = _core_dir(tmp_path)
    (od / "core").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(od / "core" / f"c_{f:04d}.png"), base.astype(np.uint8) * 255)
    before = mf.read_bytes()

    r = api.post(f"/api/object/puppet/correct/{f}", json={"mode": "add", "point": [cx, cy]})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["changed_px"] > 0 and d["key"]["kind"] == "correction"
    key = cv2.imread(str(od / "keys" / f"k_{f:04d}_mask.png"), cv2.IMREAD_GRAYSCALE) > 127
    assert key[hole].mean() > 0.95                                    # the hole is filled
    changed = key != base
    assert (changed & ~hole).sum() == 0, "pixels outside the hole changed"
    assert api.get(f"/api/object/puppet/frame/{f}?view=delta_add").status_code == 200

    # leak: a blob of background glued to the puppet in the key -> "-" click removes only the blob
    leak = key.copy()
    x1 = int(xs.max())
    leak[cy - 4:cy + 4, x1 - 2:min(shot.w, x1 + 18)] = True
    blob = leak & ~key
    cv2.imwrite(str(od / "keys" / f"k_{f:04d}_mask.png"), leak.astype(np.uint8) * 255)
    r = api.post(f"/api/object/puppet/correct/{f}", json={"mode": "remove", "point": [min(shot.w - 1, x1 + 10), cy]})
    assert r.status_code == 200, r.text
    assert r.json()["changed_px"] > 0
    key2 = cv2.imread(str(od / "keys" / f"k_{f:04d}_mask.png"), cv2.IMREAD_GRAYSCALE) > 127
    assert not (key2 & blob).any()
    assert ((key2 != leak) & ~blob).sum() == 0, "pixels outside the leak changed"

    # undo -> the mask as it was before the last correction (the leak was written into the key file above)
    assert api.post("/api/object/puppet/undo").json()["success"]
    assert np.array_equal(cv2.imread(str(od / "keys" / f"k_{f:04d}_mask.png"), cv2.IMREAD_GRAYSCALE) > 127, leak)

    # brush key builds on the frame key (not on the old core with the hole)
    r = api.post(f"/api/object/puppet/keys/{f}", json={"source": "core", "strokes": [{"mode": "add", "radius_px": 2, "p": [[2, 2]]}]})
    assert r.status_code == 200
    key3 = cv2.imread(str(od / "keys" / f"k_{f:04d}_mask.png"), cv2.IMREAD_GRAYSCALE) > 127
    assert key3[hole].mean() > 0.95

    # outside the frame -> 400; manifest untouched
    assert api.post(f"/api/object/puppet/correct/{f}", json={"mode": "add", "point": [-5, 10]}).status_code == 400
    assert mf.read_bytes() == before


def test_points_in_a_correction_key_2026_12_14(tmp_path, monkeypatch):
    """User report 2026-12-14: +G points in a frame with a ⊕/⊖ correction key were computed, not saved, and vanished.
    Now the points give the new base and the frame's corrections are replayed on it; the key stays `correction`."""
    api, shot, mf = _open(tmp_path, monkeypatch)
    f = shot.first + 2
    puppet = shot.masks[f] > 0.5
    ys, xs = np.nonzero(puppet)
    cx, cy = int(np.median(xs)), int(np.median(ys))
    base = puppet.copy()
    cv2.circle(base.view(np.uint8), (cx, cy), 6, 0, -1)
    od = _core_dir(tmp_path)
    (od / "core").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(od / "core" / f"c_{f:04d}.png"), base.astype(np.uint8) * 255)
    assert api.post(f"/api/object/puppet/correct/{f}", json={"mode": "add", "point": [cx, cy]}).json()["changed_px"] > 0

    r = api.post(f"/api/object/puppet/points/{f}", json={"positive": [[float(cx), float(cy)]]})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["key"]["kind"] == "correction" and "kept" not in d and d["replayed"] + d["skipped"] == 1
    k = next(x for x in api.get("/api/object/puppet/keys").json()["keys"] if x["frame"] == f)
    assert k["kind"] == "correction" and k["positive"] == [[float(cx), float(cy)]]
    js = __import__("json").loads((od / "keys" / f"k_{f:04d}.json").read_text(encoding="utf-8"))
    assert len(js["corrections"]) == d["replayed"]
    key = cv2.imread(str(od / "keys" / f"k_{f:04d}_mask.png"), cv2.IMREAD_GRAYSCALE) > 127
    assert key[cy, cx]                                   # the new selection covers the puppet, hole included
    # one save = one Ctrl+Z: back to the correction key made on the old core
    assert api.post("/api/object/puppet/undo").json()["success"]
    k = next(x for x in api.get("/api/object/puppet/keys").json()["keys"] if x["frame"] == f)
    assert k["kind"] == "correction" and k["positive"] != [[float(cx), float(cy)]]


def test_every_plus_point_is_covered_2026_12_14():
    """SH180 F70: + points on thin dark legs left out of the one-call SAM 3.1 mask. A + point outside the mask gets its
    own call (detect(point, current mask, negatives)); only the part connected to it is added, minus the negatives'
    region; a point SAM 3.1 still misses is reported."""
    from engine.sam3 import cover_positive_points
    body = np.zeros((100, 100), bool)
    body[10:60, 10:60] = True
    leg = np.zeros_like(body)
    leg[60:95, 40:48] = True
    other = np.zeros_like(body)
    other[70:90, 70:90] = True                       # a separate blob SAM 3.1 also returns: must not be added
    calls = []

    def detect(pt, cur, neg):
        calls.append((pt, cur.copy(), neg))
        return (body | leg | other).astype(np.float32)

    out, info = cover_positive_points(body.astype(np.float32), [[30, 30], [44, 80]], [], detect)
    assert len(calls) == 1 and calls[0][0] == (44.0, 80.0) and np.array_equal(calls[0][1], body)
    assert out[leg].all() and not out[other].any() and info["cover_px"] == int(leg.sum()) and info["missed"] == []
    minus = np.zeros_like(body)
    minus[85:95, :] = True
    out, info = cover_positive_points(body, [[44, 80]], [[44, 90]], detect, minus)
    assert out[60:85, 40:48].all() and not out[85:95].any() and calls[-1][2] == [[44, 90]]
    out, info = cover_positive_points(body, [[5, 95]], [], lambda p, c, n: None)
    assert info["missed"] == [[5.0, 95.0]] and np.array_equal(out, body)


def test_prompt_with_points_runs_the_points_on_their_own_crop_2026_12_14(tmp_path, monkeypatch):
    """SH180 F70: with the prompt the + / − calls got the prompt's whole frame (4096 px shrunk to SAM's ~1008 px) and
    missed thin legs; without the prompt (a crop around the points) the same points worked. The prompt stays on the
    whole frame, the point calls get the points' crop, the masks meet in plate px."""
    import app as app_module
    api, shot, mf = _open(tmp_path, monkeypatch)
    f = shot.first + 2
    puppet = shot.masks[f] > 0.5
    ys, xs = np.nonzero(puppet)
    cx, cy = float(np.median(xs)), float(np.median(ys))
    real = app_module._sam3_runner()
    calls = []

    class Spy:
        def detect(self, img, **kw):
            calls.append((img.shape[:2], kw.get("prompt"), kw.get("positive")))
            return real.detect(img, **kw)
    monkeypatch.setattr(app_module, "_sam3_runner", lambda: Spy())
    r = api.post(f"/api/object/puppet/points/{f}", json={"positive": [[cx, cy]]})
    assert r.status_code == 200, r.text and r.json()["mode"] == "prompt+points"
    prompt_side = next(s for s, p, _ in calls if p)
    point_sides = [s for s, p, pos in calls if not p and pos]
    assert point_sides and all(s[0] < prompt_side[0] for s in point_sides)
    key = cv2.imread(str(_core_dir(tmp_path) / "keys" / f"k_{f:04d}_mask.png"), cv2.IMREAD_GRAYSCALE) > 127
    assert key[int(cy), int(cx)]
