# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""UI v4 plate repair chain (docs/PLAN_UI_PROSTY.md section 2, engine/plate_chain.py + api/plate_chain.py):
order QA -> `_fix` (after the user's decisions) -> deflicker / denoise -> align (clear plate only, measured on the
repaired plate); the chain stops at „czeka na decyzje QA” and never guesses; backlit is never aligned; depth only
when no ready map and the model gate lets it; options in project.json (never the shot manifest)."""

import asyncio
import json
import sys
from pathlib import Path

import pytest

from engine import plate_chain as pc

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _ids(st):
    return [(s["id"], s["state"]) for s in st["steps"]]


def test_order_and_stop_at_qa_decisions():
    opts = pc.options("cleanplate", {"deflicker": True})
    f = {"present": True, "qa": {"state": "none"}, "clean": {}, "align": {}}
    st = pc.status("cleanplate", opts, f)
    assert [s for s, _ in _ids(st)] == ["qa", "fix", "clean", "align"] and st["next"] == "qa" and st["state"] == "todo"
    # flags without decisions: the chain waits – nothing after QA is runnable
    f["qa"] = {"state": "undecided", "undecided": [5, 9], "flagged": [5, 9]}
    f["flagged"] = 2
    st = pc.status("cleanplate", opts, f)
    assert dict(_ids(st))["fix"] == "wait" and st["state"] == "waiting" and st["next"] is None
    assert "czeka na decyzje QA (2 kl.)" in st["steps"][1]["note"]
    # decisions made -> write _fix, then clean, then align (measured on the repaired plate)
    f["qa"] = {"state": "pending", "flagged": [5, 9]}
    assert pc.status("cleanplate", opts, f)["next"] == "fix"
    f["qa"] = {"state": "fixed", "flagged": [5, 9]}
    assert pc.status("cleanplate", opts, f)["next"] == "clean"
    f["clean"] = {"done": True}
    assert pc.status("cleanplate", opts, f)["next"] == "align"
    f["align"] = {"measured": True, "needs_correction": True}
    st = pc.status("cleanplate", opts, f)
    assert st["next"] is None and st["state"] == "review" and dict(_ids(st))["align"] == "review"   # _align = user's call
    f["align"]["applied"] = True
    assert pc.status("cleanplate", opts, f)["state"] == "done"
    # a stale clean (plate changed by a later _fix) runs again
    f["clean"] = {"done": False, "stale": True}
    assert pc.status("cleanplate", opts, f)["next"] == "clean"


def test_backlit_never_aligned_beauty_camera_depth_gate():
    assert "align" not in pc.DEFAULTS["backlit"]
    st = pc.status("backlit", pc.options("backlit", {"align": True}), {"present": True, "qa": {"state": "clean"}})
    assert "align" not in [s for s, _ in _ids(st)] and st["state"] == "done"
    b = pc.status("beauty", pc.options("beauty", {"camera": True, "qa": False}), {"present": True})
    assert _ids(b) == [("qa", "off"), ("proxy", "todo"), ("clean", "off"), ("camera", "todo")] and b["next"] == "proxy"
    b = pc.status("beauty", pc.options("beauty", {"camera": True, "qa": False}), {"present": True, "proxy_done": True})
    assert b["next"] == "camera"
    assert "denoise" not in pc.DEFAULTS["beauty"]   # = the project's plate-to-mask denoise (RGB stays the original)
    assert pc.clean_mode("beauty", {"deflicker": True, "denoise": True})["export_mode"] == "nuke_group"
    assert pc.clean_mode("backlit", {"deflicker": False, "denoise": True})["writes_exr"]
    # depth: a ready map wins; compute only on request; missing model = blocked with the Doctor's hint
    assert pc.status("depth", {"compute": True}, {"depth_given": True})["state"] == "done"
    assert pc.status("depth", {"compute": False}, {})["state"] == "off"
    d = pc.status("depth", {"compute": True}, {"depth_missing": "Brak modelu DepthCrafter – Doktor"})
    assert d["state"] == "blocked" and d["next"] is None and "Doktor" in d["steps"][0]["note"]
    assert pc.status("depth", {"compute": True}, {})["next"] == "depth"
    assert pc.status("cleanplate", pc.options("cleanplate"), {"present": False})["state"] == "absent"


def test_run_plate_stops_and_refuses_a_step_without_effect():
    state = {"qa": "none"}
    def get():
        return pc.status("backlit", pc.options("backlit"), {"present": True, "qa": {"state": state["qa"], "undecided": [3]}})
    async def do(step):
        state["qa"] = "undecided"   # QA found a flag
    r = asyncio.run(pc.run_plate(get, do))
    assert r["ran"] == ["qa"] and r["state"] == "waiting"
    state["qa"] = "pending"
    async def nothing(step):
        return None
    with pytest.raises(pc.ChainError) as ei:
        asyncio.run(pc.run_plate(get, nothing))
    assert ei.value.step == "fix"


def test_api_chain_qa_waits_then_fix(tmp_path, monkeypatch):
    from test_zone_matte import _api_project
    from engine.plate_qa import frame_path
    app_module, api, shot, pipe, frames, start = _api_project(tmp_path, monkeypatch)
    work = Path(app_module.STATE["work_dir"])
    manifests = sorted(work.parent.glob("shot_manifest_*.json"))
    assert manifests
    before = [m.read_bytes() for m in manifests]
    st = api.get("/api/plate/chain").json()
    # a new project: QA off on every plate (user decision 2026-12-08), the rest = DEFAULTS
    assert st["plates"]["beauty"]["options"] == {**pc.DEFAULTS["beauty"], "qa": False}
    assert st["plates"]["backlit"]["options"]["qa"] is False
    assert st["plates"]["backlit"]["state"] == "absent" and not st["running"]
    # options -> project.json (never the manifest); unknown keys refused; backlit has no align option
    assert api.put("/api/plate/chain/options", json={"plate": "backlit", "options": {"align": True}}).status_code == 400
    assert api.put("/api/plate/chain/options", json={"plate": "nope", "options": {}}).status_code == 400
    r = api.put("/api/plate/chain/options", json={"plate": "beauty", "options": {"qa": True, "camera": False, "deflicker": False, "proxy": False}})
    assert r.status_code == 200
    proj = json.loads((work / "project.json").read_text(encoding="utf-8"))
    assert proj["plate_repair"]["beauty"] == {"qa": True, "proxy": False, "deflicker": False, "camera": False}
    victim = frames[len(frames) // 2]
    p = frame_path(app_module.STATE["manifest"]["plates"]["beauty"], victim)
    bak = p.read_bytes()
    p.unlink()
    try:
        r = api.post("/api/plate/chain/run", json={"plates": ["beauty"]})
        assert r.status_code == 200, r.text
        b = r.json()["plates"]["beauty"]
        assert r.json()["results"]["beauty"]["ran"] == ["qa"] and b["state"] == "waiting"       # stops, never guesses
        assert dict((s["id"], s["state"]) for s in b["steps"])["fix"] == "wait"
        assert api.put("/api/plate/qa/beauty/decisions", json={"decisions": {str(victim): "mean"}}).status_code == 200
        assert api.get("/api/plate/chain").json()["plates"]["beauty"]["next"] == "fix"
        r = api.post("/api/plate/chain/run", json={})
        assert r.status_code == 200, r.text
        assert r.json()["results"]["beauty"]["ran"] == ["fix"] and r.json()["plates"]["beauty"]["state"] == "done"
        assert "_fix" in app_module.STATE["manifest"]["plates"]["beauty"]
        assert api.get("/api/project/stages").json()["plate_qa_block"] is None
    finally:
        p.write_bytes(bak)
    assert [m.read_bytes() for m in manifests] == before          # the shot manifest is read-only


def test_api_chain_step_error_is_reported(tmp_path, monkeypatch):
    from test_zone_matte import _api_project
    app_module, api, shot, pipe, frames, start = _api_project(tmp_path, monkeypatch)
    api.put("/api/plate/chain/options", json={"plate": "depth", "options": {"compute": True}})
    import api.plate_chain as apc
    monkeypatch.setattr(apc, "depth_missing", lambda: "")
    r = api.post("/api/plate/chain/run", json={"plates": ["depth"]})   # no DepthCrafter workflow in the test setup
    assert r.status_code == 200, r.text
    res = r.json()["results"]["depth"]
    assert res["state"] == "error" and res["error"].startswith("Głębia (DepthCrafter):")
    assert api.get("/api/plate/chain").json()["plates"]["depth"]["error"] == res["error"]
    monkeypatch.setattr(apc, "depth_missing", lambda: "Brak modelu DepthCrafter – Doktor → Zainstaluj")
    st = api.get("/api/plate/chain").json()["plates"]["depth"]
    assert st["state"] == "blocked" and st["next"] is None


def test_api_chain_beauty_proxy_step(tmp_path, monkeypatch):
    from test_zone_matte import _api_project
    app_module, api, shot, pipe, frames, start = _api_project(tmp_path, monkeypatch)
    api.put("/api/plate/chain/options", json={"plate": "beauty", "options": {"qa": False, "proxy": True}})
    assert api.get("/api/plate/chain").json()["plates"]["beauty"]["next"] == "proxy"
    r = api.post("/api/plate/chain/run", json={"plates": ["beauty"]})
    assert r.status_code == 200, r.text
    assert r.json()["results"]["beauty"]["ran"] == ["proxy"] and r.json()["plates"]["beauty"]["state"] == "done"
    assert len(list((Path(app_module.STATE["work_dir"]) / "proxy" / "beauty").glob("p_*.jpg"))) == len(frames)


def test_js_defaults_match_engine_and_view_contract():
    """static/plate_repair.js keeps the engine's defaults; the dialog renders into the Fala 0 containers; stage0.js is the
    „Plate'y” view and replaces the placeholder MD.openPlatesView (no reliance on the stage bar); the view's QA / align
    reviews stay; backlit gets no align option anywhere in the dialog."""
    import re
    root = Path(__file__).resolve().parent.parent / "static"
    js = (root / "plate_repair.js").read_text(encoding="utf-8")
    body = js[js.index("const DEFAULTS = {"):js.index("};", js.index("const DEFAULTS = {"))]
    for kind, opts in pc.DEFAULTS.items():
        row = re.search(rf"{kind}: \{{([^}}]*)\}}", body).group(1)
        got = {k: v == "true" for k, v in re.findall(r"(\w+): (true|false)", row)}
        assert got == opts, (kind, got, opts)
    new = js[js.index("const NEW_PROJECT = {"):js.index("};", js.index("const NEW_PROJECT = {"))]
    assert {k: {"qa": False} for k in re.findall(r"(\w+): \{ qa: false \}", new)} == pc.NEW_PROJECT   # dialog = engine
    for k in pc.KINDS:
        assert "plateRepair-${k}" in js and k in js
    assert "'/api/plate/chain/run'" in js and "confirm_exr" in js and "'/api/plate/chain/options'" in js
    assert "window.MD.openPlatesView(k)" in js and "shot_manifest" not in js
    html = (root / "index.html").read_text(encoding="utf-8")
    assert html.index("/static/stage0.js") < html.index("/static/plate_repair.js")
    s0 = (root / "stage0.js").read_text(encoding="utf-8")
    assert "window.MD.openPlatesView = openPlatesView;" in s0 and "window.MD.setStage(window.MD.ST.PLATES)" in s0
    assert "'/api/plate/chain'" in s0 and 'id="pvTabs"' in s0
    # 2026-12-14: the view is the 🔧 Naprawa tab of the mode switch (no „← Wycinanie” in the pane, no floating palette);
    # the dialog's „🔧 Napraw” is off by default and decides where a new project lands
    assert 'id="pvBack"' not in s0 and "window.MD.leavePlatesView = backToCutting" in s0 and "plates0Palette" not in s0
    cu = (root / "cleanup.js").read_text(encoding="utf-8")
    assert 'data-mode="repair"' in cu and "md.openPlatesView()" in cu and "md.leavePlatesView()" in cu
    assert "return k === 'depth' || want[k] ? o : repairOff(o);" in js and "takeGoRepair" in js
    assert "takeGoRepair()" in (root / "project_menu.js").read_text(encoding="utf-8")
    for sec in ('id="p0QaSec" data-pv="beauty,cleanplate,backlit"', 'id="p0AlignSec" data-pv="cleanplate,backlit"'):
        assert sec in s0


def test_repair_palette_2026_12_14():
    """🔧 Naprawa like the other stages (user 2026-12-14): a floating palette on the view with the plates and the step
    actions; status / results in the right pane – no control in both; shown only in the plates view."""
    root = Path(__file__).resolve().parent.parent / "static"
    js = (root / "stage0.js").read_text(encoding="utf-8")
    pane = js[js.index('data-stage="0"'):js.index("function mountPlateBar()")]
    pal = js[js.index("function mountPalette()"):js.index("function showPalette()")]
    for i in ("p0QaRun", "p0QaWrite", "p0CleanOpen", "p0Measure", "p0Apply", "p0CameraOpen", "p0DepthOpen",
              "p0Proxy", "p0ProfileView", "p0ColorProfile", "p0QaBadge", "p0Clean", "p0AlignBadge", "p0AlignProg", "p0Camera", "p0Depth"):
        assert f'id="{i}"' in pal and f'id="{i}"' not in pane, i
    assert 'class="pts-palette repair-palette"' in pal and "window.MD.makeFloating(pal, w, '.pp-head', palPos)" in pal
    assert "window.MD.stage === window.MD.ST.PLATES" in js[js.index("function showPalette()"):]
    # buttons = the „▶ Przelicz klatkę | ▶▶ …” pair of Cut-out with the next step lit; descriptions only behind (i)
    assert pal.count('class="md-run-pair"') >= 5 and "btn-warning" not in pal and "btn-primary" not in pal
    assert "classList.toggle('md-next'" in js
    for k in ("rp.qa", "rp.clean", "pv.align", "rp.profile", "rp.camera", "rp.depth"):
        assert f"ib('{k}'" in pal and (k == "pv.align" or f"I('{k}'" in js), k
    # the plates themselves: the bar under the header, in the place and look of Cut-out's phases
    assert 'id="pvTabs"' in js[js.index("function mountPlateBar()"):js.index("function mountPalette()")] and "stage-item phase-item pv-tab" in js
    assert "body.mode-repair .plate-bar { display: flex; }" in (root / "css" / "v4_a2_plates.css").read_text(encoding="utf-8")
    # section 3 shows the verdict as a lamp, the details are on the right; green only when most frames were measured (4 of 88 is no „Zgodny”)
    al = js[js.index("function renderAlign()"):]
    assert al.index("blind > nAll / 2) { badge.className = 'badge badge-warning'") < al.index("badge.textContent = 'Zgodny'")
    # colour profile on top, the proxy under it (its button only while frames are missing), then the steps
    assert pal.index('id="p0ColorProfile"') < pal.index('id="p0ProxySec"') < pal.index('id="p0QaBadge"') < pal.index('id="p0CleanOpen"')
    assert 'id="p0ProxyRow" style="display:none"' in pal and "$('p0ProxyRow').style.display = full ? 'none' : ''" in js
