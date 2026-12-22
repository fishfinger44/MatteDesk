# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage „VideoMaMa” (user decision 2026-10-16: between stage 3 MatAnyone and ViTMatte, after the A/B test
local_results/videomama_m2). Synthetic: settings, the composition over the base (reach / protect), batches + crossfade,
the stage / ViTMatte base / export wiring through the API with a mock Comfy whose "VideoMaMa" returns the guide mask
grown with a soft halo. The real model run = LOCAL_CHECKS."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from engine import videomama as V   # noqa: E402


# ----------------------------------------------------------------------------- pure helpers
def test_settings_validation_and_band_defaults():
    """2026-10-24: VideoMaMa composes through the one band of every stage – no protect mode; unset band sliders =
    engine/bandsys.BAND_DEFAULTS."""
    from engine.bandsys import BAND_DEFAULTS as BD
    s = V.vmm_settings()
    assert s["base"] == "core" and s["reach_px"] == BD["out_px"] and s["inset_px"] == BD["in_px"]
    assert s["feather_px"] == BD["inset_feather_px"] and s["outer_feather_px"] == BD["outer_feather_px"]
    assert s["batch"] == s["overlap"] == s["max_side"] == "auto" and "protect" not in s and "protect_px" not in s
    s = V.vmm_settings({"videomama": {"base": "x", "protect_px": 5, "max_side": 1283, "batch": 2, "overlap": 99,
                                      "offload": "?", "reach_px": -4, "inset_px": None}})
    assert s["base"] == "core" and s["max_side"] == 1280 and s["batch"] == 4 and "protect_px" not in s
    assert s["overlap"] == 2 and s["offload"] == "auto" and s["reach_px"] == 0.0 and s["inset_px"] == BD["in_px"]
    a, b = V.vmm_settings(), V.vmm_settings({"videomama": {"reach_px": 20}})
    assert V.settings_sig(a) != V.settings_sig(b) and V.model_sig(a) == V.model_sig(b)   # slider = no model run
    assert V.settings_sig(a) != V.settings_sig(V.vmm_settings({"videomama": {"outer_feather_px": 3}}))
    assert V.model_sig(a) != V.model_sig(V.vmm_settings({"videomama": {"overlap": 4}}))


def _disc(h=120, w=120, r=30):
    m = np.zeros((h, w), np.float32)
    cv2.circle(m, (w // 2, h // 2), r, 1.0, -1)
    return m


def test_compose_is_the_one_band():
    """The VideoMaMa composition = engine/bandsys.compose on the base (the same as stages 3 / 5 / 7)."""
    from engine.bandsys import band_widths, compose
    base = _disc()
    d = V.sdf_px(base)
    rng = np.random.default_rng(3)
    vmm = rng.random(base.shape).astype(np.float32)
    for reach, inset, fi, fo in ((10.0, 0.0, 0.0, 0.0), (10.0, 6.0, 4.0, 0.0), (20.0, 4.0, 8.0, 8.0)):
        o, i = band_widths(base, reach, inset)
        assert np.array_equal(V.compose(base, vmm, reach, inset, fi, fo), compose(base, vmm, d, o, i, fi, fo))
    a = V.compose(base, vmm, 10.0, 0.0)
    assert np.allclose(a[d > 0.5], 1.0) and np.allclose(a[d < -10.5], 0.0)      # inside the base / beyond the band
    band = V.band_u8(base, V.vmm_settings({"videomama": {"reach_px": 10, "inset_px": 0, "feather_px": 0, "outer_feather_px": 0}}))
    assert (band[(d < -1) & (d > -9)] == 128).all() and (band[d > 1] == 255).all() and (band[d < -12] == 0).all()


def test_compose_unified_inset_and_feather():
    """User decision 2026-10-17: the same sliders as MatAnyone / ViTMatte – VideoMaMa replaces the base from reach px
    outside to inset px inside its edge, blended into the deeper base over feather px; inset None = the former result."""
    base = _disc()
    d = V.sdf_px(base)
    vmm = np.full(base.shape, 0.4, np.float32)
    a = V.compose(base, vmm, reach=10.0, inset=6.0, feather=0.0)
    assert np.allclose(a[(d > 0.5) & (d < 5.5)], 0.4)          # inside the base, within the inset: VideoMaMa replaces it
    assert np.allclose(a[d > 6.5], 1.0) and np.allclose(a[d < -10.5], 0.0)
    af = V.compose(base, vmm, reach=10.0, inset=6.0, feather=4.0)
    near = (d > 4.5) & (d < 5.5)                                # ~1 px from the deep base: mostly the base
    assert (af[near] > 0.6).all() and af[near].mean() > 0.7 and np.allclose(af[(d < -1) & (d >= -10)], 0.4)
    s_old = V.vmm_settings({"videomama": {"reach_px": 10}})
    s_new = V.vmm_settings({"videomama": {"reach_px": 10, "inset_px": 0}})
    assert s_old["inset_px"] == 2.0 and s_new["inset_px"] == 0.0   # unset = BAND_DEFAULTS (2026-10-24)
    assert V.settings_sig(s_old) != V.settings_sig(s_new)       # the unified sliders are part of the result
    band = V.band_u8(base, V.vmm_settings({"videomama": {"reach_px": 10, "inset_px": 6}}))
    assert (band[(d > 1) & (d < 5)] == 128).all() and (band[d > 7] == 255).all() and (band[d < -12] == 0).all()


def test_offload_auto_by_vram():
    s = V.vmm_settings()
    assert V.offload_on(s, {"devices": [{"vram_total": 12e9}]}) and not V.offload_on(s, {"devices": [{"vram_total": 25e9}]})
    assert not V.offload_on(s, None)
    assert V.offload_on(V.vmm_settings({"videomama": {"offload": "on"}}), {"devices": [{"vram_total": 25e9}]})


def test_graph_recipe():
    g = V.vmm_graph("C:/io/g_####.exr", "C:/io/m_####.exr", 24, 1280, "p/x", "C:/models/videomama", seed=7, offload=True)
    ld = g["4"]["inputs"]
    assert ld["base_model_path"].endswith("/videomama/stable-video-diffusion-img2vid-xt")
    assert ld["unet_checkpoint_path"].endswith("/videomama/VideoMaMa") and ld["enable_model_cpu_offload"] is True
    smp = g["5"]["inputs"]
    assert smp["max_resolution"] == 1280 and smp["seed"] == 7 and smp["masks"] == ["3", 0]
    assert g["1"]["inputs"]["last_frame"] == 23 and g["3"]["class_type"] == "ImageToMask"
    assert g["7"]["inputs"]["format.bit_depth"] == "16-bit"
    assert V.missing_nodes({n: {} for n in V.VMM_NODES}) == [] and "VideoMaMaSampler" in V.missing_nodes({})
    assert V.work_side(800, 800, 1280) == 800 and V.work_side(2000, 1000, 1280) == 1280 and V.work_side(803, 10, 2048) == 800


def test_models_status(tmp_path):
    st = V.models_status(tmp_path)
    assert len(st) == len(V.VMM_FILES) and not any(m["present"] for m in st)
    for sub, _repo, fn, gb in V.VMM_FILES:
        p = tmp_path / "videomama" / sub / fn
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    st = {m["file"]: m["present"] for m in V.models_status(tmp_path)}
    assert st["unet/config.json"] and not st["unet/diffusion_pytorch_model.safetensors"]   # too small = missing


# ----------------------------------------------------------------------------- auto (user 2026-12-15)
def test_auto_follows_the_card():
    s = V.vmm_settings()
    full = {"max_side": 1280, "batch": 24, "overlap": 8}
    got = lambda **k: {x: V.resolve_auto(s, **k)[x] for x in full}
    assert got() == full and got(card=23.99) == got(card=48.0) == full          # unknown card / 24 GB and more
    assert got(card=23.99, others_gb=2.09) == full                              # the desktop as it was when measured
    sides = [got(card=c, offload=c < 18.6)["max_side"] for c in (4, 6, 8, 12, 16, 24)]
    assert sides == sorted(sides) and sides[0] == V.AUTO_MIN_SIDE and 512 <= sides[2] < sides[4] < 1280
    assert got(card=23.99, others_gb=10.0)["max_side"] < 1024                    # Nuke holds 10 GB now
    for c in (6, 8, 12, 16):
        assert got(card=c, offload=True)["batch"] == 24                         # memory does not depend on the batch
    h = V.resolve_auto(V.vmm_settings({"videomama": {"max_side": 1536, "batch": 12}}), card=8.0)
    assert (h["max_side"], h["batch"], h["overlap"]) == (1536, 12, 4)           # chosen by hand stays; overlap follows


def test_auto_keeps_old_results_current():
    old = V.vmm_settings({"videomama": {"max_side": 1280, "batch": 24, "overlap": 8}})
    auto, other = V.vmm_settings(), V.vmm_settings({"videomama": {"max_side": 768}})
    for fn in (V.model_sig, V.settings_sig):
        assert V.sig_matches(fn, auto, fn(old)) and V.sig_matches(fn, auto, fn(auto)) and V.sig_matches(fn, old, fn(old))
        assert not V.sig_matches(fn, auto, fn(other)) and not V.sig_matches(fn, other, fn(auto))
        assert not V.sig_matches(fn, old, fn(auto))      # auto may have run lower: a fixed number = compute


def test_auto_goes_lower_after_out_of_memory(tmp_path, monkeypatch):
    def gen(settings):
        g = V.VideoMaMa(object(), tmp_path / "io", V.vmm_settings({"videomama": settings}), None)
        tried = []

        def batches_(tag, prep):
            tried.append((prep["res"], prep["img"][0].shape[:2]))
            if prep["res"] > 600:
                raise RuntimeError("VideoMaMa nie powiódł się: Brak pamięci GPU dwa razy z rzędu")
            return ["ok"]
        monkeypatch.setattr(g, "_run_batches", batches_)
        return g, tried
    imgs, masks = [np.full((1000, 1000, 3), 0.5, np.float32)], [_disc(1000, 1000, 100)]
    g, tried = gen({})
    ahead = g.prepare(imgs, masks)                                # the next segment, already prepared at 1000 px
    assert g.run_prepared("a", g.prepare(imgs, masks)) == ["ok"] and [t[0] for t in tried] == [1000, 704, 512]
    assert tried[-1][1] == (512, 512) and [e["side"] for e in g.log] == [704, 512]
    assert g.run_prepared("b", ahead) == ["ok"] and tried[-1][0] == 512 and len(tried) == 4
    g, tried = gen({"max_side": 1280})                            # a resolution chosen by hand is never changed
    with pytest.raises(RuntimeError):
        g.run_prepared("a", g.prepare(imgs, masks))
    assert len(tried) == 1


# ----------------------------------------------------------------------------- mock Comfy
def _vmm_handler(out_root: Path, record: list, batch_value: bool = False):
    """Mock of the VideoMaMa graph: matte = guide mask + a 0.5 halo 4 px around it (16-bit PNG); with `batch_value`
    every pixel = the batch number (crossfade check)."""
    from engine.depth import frame_path

    def h(graph):
        img = graph["1"]["inputs"]
        msk = graph["2"]["inputs"]
        sv = graph["7"]["inputs"]
        assert graph["5"]["class_type"] == "VideoMaMaSampler" and graph["4"]["class_type"] == "VideoMaMaPipelineLoader"
        n = img["last_frame"] + 1
        assert msk["last_frame"] + 1 == n
        record.append({"n": n, "res": graph["5"]["inputs"]["max_resolution"]})
        sub, stem = sv["filename_prefix"].rsplit("/", 1)
        (out_root / sub).mkdir(parents=True, exist_ok=True)
        images = []
        for i in range(n):
            m = cv2.imread(str(frame_path(msk["path_pattern"], i)), cv2.IMREAD_UNCHANGED)[..., 2]
            g = cv2.imread(str(frame_path(img["path_pattern"], i)), cv2.IMREAD_UNCHANGED)
            assert g.shape[:2] == m.shape[:2] and g.max() <= 1.0
            if batch_value:
                a = np.full(m.shape, (len(record) - 1) / 4.0, np.float32)
            else:
                halo = cv2.dilate((m > 0.5).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32)
                a = np.maximum(m, 0.5 * halo)
            name = f"{stem}_{i + 1:05d}_.png"
            cv2.imwrite(str(out_root / sub / name), (np.clip(a, 0, 1) * 65535).astype(np.uint16))
            images.append({"filename": name, "subfolder": sub, "type": "output"})
        return {"7": {"images": images}}
    return h


def test_run_batches_crossfade(tmp_path):
    from mock_comfy import MockComfyClient
    rec = []
    cl = MockComfyClient(handlers={"SaveImageAdvanced": _vmm_handler(tmp_path / "out", rec, batch_value=True)})
    cl.output_root = tmp_path / "out"
    s = V.vmm_settings({"videomama": {"batch": 8, "overlap": 4}})
    gen = V.VideoMaMa(cl, tmp_path / "io", s, tmp_path / "models")
    imgs = [np.full((40, 40, 3), 0.5, np.float32) for _ in range(20)]
    masks = [_disc(40, 40, 10) for _ in range(20)]
    out = gen.run("t", imgs, masks)
    assert len(out) == 20 and out[0].shape == (40, 40)
    assert [r["n"] for r in rec] == [8, 8, 8, 8] and len(gen.log) == 4
    v = [float(o.mean()) for o in out]
    # the model's matte has 256 levels (the node's uint8 frames, 2026-11-30: read back as levels) – 0.75 -> 191/255
    assert v[0] == pytest.approx(0.0, abs=1e-4) and v[-1] == pytest.approx(0.75, abs=1 / 255)
    assert all(b >= a - 1e-6 for a, b in zip(v, v[1:]))           # smooth: no jump back, crossfaded ramps
    assert any(0.0 < x < 0.25 for x in v)                          # a blended frame between batch 0 and 1
    assert not list((tmp_path / "io").glob("vmm_*"))               # Comfy inputs removed after each batch


# ----------------------------------------------------------------------------- the stage through the API
@pytest.fixture
def proj(tmp_path, monkeypatch):
    from engine.pipeline import ObjectPipeline
    from test_zone_matte import _api_project
    monkeypatch.setattr(ObjectPipeline, "_zone_tracker", lambda self: None)
    return _api_project(tmp_path, monkeypatch)


def test_stage_videomama_api_base_export(proj, tmp_path, monkeypatch):
    app_module, api, shot, pipe, frames, start = proj
    rec = []
    pipe.client.handlers["SaveImageAdvanced"] = _vmm_handler(tmp_path / "vmm_out", rec)
    pipe.client.output_root = tmp_path / "vmm_out"
    d = api.get("/api/object/obj/stages").json()
    assert [s["id"] for s in d["steps"]][2:5] == ["matanyone", "videomama", "vitmatte"]
    stg = next(s for s in d["stages"] if s["id"] == "videomama")
    assert stg["state"] == "todo" and "opcjonalny" in stg["why"]
    # weights missing -> 409 with the size
    monkeypatch.setattr(app_module, "_vmm_status", lambda: {"missing_models": ["VideoMaMa/unet/x"], "missing_gb": 6.1,
                                                            "missing_nodes": [], "models": [], "ready": False})
    r = api.post("/api/object/obj/videomama")
    assert r.status_code == 409 and "6.1 GB" in r.json()["detail"]
    monkeypatch.setattr(app_module, "_vmm_status", lambda: {"missing_models": [], "missing_gb": 0, "missing_nodes": [],
                                                            "models": [], "ready": True})
    # base MatAnyone without a stage-3 result: the stage stays open (its base selector is inside, bug 2026-10-17),
    # says why and refuses to compute
    assert api.put("/api/object/obj/videomama", json={"base": "matanyone"}).status_code == 200
    stg = next(s for s in api.get("/api/object/obj/stages").json()["stages"] if s["id"] == "videomama")
    assert stg["state"] == "todo" and "MatAnyone" in stg["why"]
    r = api.post("/api/object/obj/videomama")
    assert r.status_code == 409 and "MatAnyone" in r.json()["detail"]
    # a hard band outside only (the halo assertion below): the defaults are 2 px inside with 8 px feathers (2026-10-24)
    assert api.put("/api/object/obj/videomama", json={"base": "core", "batch": 4, "overlap": 2, "inset_px": 0, "feather_px": 0,
                                                       "outer_feather_px": 0}).status_code == 200
    info = api.get("/api/object/obj/videomama").json()
    assert info["settings"]["base"] == "core" and info["settings"]["batch"] == 4 and info["run"] is None
    r = api.post("/api/object/obj/videomama")
    assert r.status_code == 200, r.text
    run = r.json()["run"]
    assert rec and all(x["n"] <= 4 for x in rec)
    od = pipe.store.dir("obj")
    rj = json.loads((od / "runs" / run / "run.json").read_text(encoding="utf-8"))
    assert rj["stage"] == "videomama" and rj["base"] == "core" and rj["vmm_batches"] and (od / "runs" / run / "vmm_raw").exists()
    st = {s["id"]: s["state"] for s in api.get("/api/object/obj/stages").json()["stages"]}
    assert st["videomama"] == "done"
    # the result = mask 1+2 + the halo within reach; nothing beyond reach
    from engine.export import run_alpha_loader
    a = run_alpha_loader(od, run, shot.w, shot.h)(start)
    core = pipe.load_core("obj", [start])[start]
    d_ = V.sdf_px(core.astype(np.float32))
    assert a[core].min() > 0.99 and a[(d_ < -1.5) & (d_ > -3.5)].mean() == pytest.approx(0.5, abs=0.05)
    assert a[d_ < -41].max() == 0
    # ViTMatte can take it as its base; export source „VideoMaMa”
    assert api.put("/api/object/obj/settings", json={"vitmatte_base": "videomama"}).status_code == 200
    stv = next(s for s in api.get("/api/object/obj/stages").json()["stages"] if s["id"] == "vitmatte")
    assert stv["state"] != "locked"
    r = api.post("/api/export", json={"objects": ["obj"], "source": "videomama"})
    assert r.status_code == 200, r.text
    # palette: live band / recomposed result; a slider change = stale, „suwaki na wynik” = new version, no model run
    rb = api.get(f"/api/object/obj/videomama_preview/{start}?what=band&reach_px=5")
    rb2 = api.get(f"/api/object/obj/videomama_preview/{start}?what=band&reach_px=60")
    assert rb.status_code == 200 and rb2.status_code == 200 and rb.content != rb2.content
    assert api.get(f"/api/object/obj/videomama_preview/{start}?what=alpha&reach_px=2").status_code == 200
    nrec = len(rec)
    assert api.put("/api/object/obj/videomama", json={"reach_px": 2}).status_code == 200
    stg = next(s for s in api.get("/api/object/obj/stages").json()["stages"] if s["id"] == "videomama")
    assert stg["state"] == "stale" and "ustawienia VideoMaMa" in stg["why"]
    assert api.post("/api/export", json={"objects": ["obj"], "source": "videomama"}).status_code == 409
    r = api.post("/api/object/obj/videomama/refinish")
    assert r.status_code == 200, r.text
    assert len(rec) == nrec                                          # no model run
    a2 = run_alpha_loader(od, r.json()["run"], shot.w, shot.h)(start)
    assert a2[d_ < -2.5].max() == 0                                 # reach 2 px: the halo cut off
    st = {s["id"]: s["state"] for s in api.get("/api/object/obj/stages").json()["stages"]}
    assert st["videomama"] == "done"
    # a model setting change cannot be refinished
    assert api.put("/api/object/obj/videomama", json={"overlap": 0}).status_code == 200
    assert api.post("/api/object/obj/videomama/refinish").status_code == 409


def test_installer_videomama(tmp_path, monkeypatch):
    from engine import installer
    import engine.tools_install as ti
    # tiny stand-ins for the GB-sized files (the presence check compares sizes)
    monkeypatch.setattr(V, "VMM_FILES", [(s, r, f, 0.0) for s, r, f, _g in V.VMM_FILES])
    monkeypatch.setattr(ti, "find_tool", lambda name, cfg=None: "git")
    cfg = {"models_dir": str(tmp_path / "models"), "comfy_dir": str(tmp_path / "comfy")}
    (tmp_path / "comfy" / "custom_nodes").mkdir(parents=True)
    calls = []

    def run(cmd, **kw):   # git clone -> make the folder; pip -> ok
        calls.append(cmd)
        if "clone" in cmd:
            Path(cmd[-1]).mkdir(parents=True)

        class R:
            returncode, stdout, stderr = 0, "", ""
        return R()
    got = []

    def dl(url, dst):
        got.append(url)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"0123456789")
    res = installer.install_videomama(cfg, download=dl, run=run)
    assert res["success"] and res["restart_comfy"] and len(got) == len(V.VMM_FILES)
    assert all(m["present"] for m in V.models_status(Path(cfg["models_dir"])))
    assert any("ComfyUI-VideoMaMa" in str(c[-1]) for c in calls if "clone" in c)
