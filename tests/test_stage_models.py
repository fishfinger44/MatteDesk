# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""Model gate of the stages (user rule 2026-10-16): a stage whose model is not downloaded / installed is unavailable –
locked in the stage bar with the reason (the Doctor's button); a done result stays usable. File checks only."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from engine import stage_models as G   # noqa: E402


def _touch(p: Path, size: int = 1):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as fh:
        fh.write(b"0" * size)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("MD_MODEL_GATE", "1")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    import engine.videomama as V
    import engine.ltx_alpha as L
    monkeypatch.setattr(V, "VMM_FILES", [(s, r, f, 0.0) for s, r, f, _g in V.VMM_FILES])
    monkeypatch.setattr(L, "LTX_MODELS", {k: (a, b, c, 0.0) for k, (a, b, c, _g) in L.LTX_MODELS.items()})
    cfg = {"models_dir": str(tmp_path / "models"), "comfy_dir": str(tmp_path / "comfy")}
    (tmp_path / "comfy" / "custom_nodes").mkdir(parents=True)
    return tmp_path, cfg


def test_gate_per_stage(env):
    tmp, cfg = env
    md = Path(cfg["models_dir"])
    g = G.model_gate(cfg)
    assert set(g) == {"detect", "crops", "core", "cotracker", "matanyone", "videomama", "vitmatte", "ltx"}
    assert "Doktor" in g["videomama"]["why"] and "ComfyUI-VideoMaMa" in g["videomama"]["why"]
    _touch(md / "checkpoints" / "sam3.1_multiplex_fp16.safetensors")
    _touch(md / "cotracker" / "scaled_offline.pth")
    _touch(md / "matanyone2" / "matanyone2.pth")
    _touch(tmp / "hf" / "hub" / "models--hustvl--vitmatte-base-composition-1k" / "snapshots" / "abc" / "config.json")
    g = G.model_gate(cfg)
    assert set(g) == {"videomama", "ltx", "matanyone"}         # MatAnyone2 weights alone: the node packs too (issue 12)
    assert g["matanyone"]["missing"] == ["węzeł ComfyUI-MatAnyone2", "węzeł ComfyUI-MatAnyone2-Keyframes"]
    (tmp / "comfy" / "custom_nodes" / "comfyui_matanyone2").mkdir()      # ComfyUI-Manager's folder name counts
    (tmp / "comfy" / "custom_nodes" / "ComfyUI-MatAnyone2-Keyframes").mkdir()
    g = G.model_gate(cfg)
    assert set(g) == {"videomama", "ltx"}
    assert G._matanyone({**cfg, "comfy_dir": ""}) == []        # no comfy_dir: no verdict on nodes, weights decide
    import engine.videomama as V
    import engine.ltx_alpha as L
    for sub, _r, fn, _g in V.VMM_FILES:
        _touch(md / "videomama" / sub / fn)
    assert "videomama" in G.model_gate(cfg)                     # weights alone are not enough: the node too
    (tmp / "comfy" / "custom_nodes" / V.NODE_PACK).mkdir()
    for _k, (folder, fn, _repo, _gb) in L.LTX_MODELS.items():
        _touch(md / folder / fn)
    assert G.model_gate(cfg) == {}


def test_matanyone_pack_found_by_node_class(env):
    """MatteDesk-dev issue 13: ComfyUI-Manager clones spiritform/comfy-matanyone2 as `comfy-matanyone2` (or any name) –
    the pack counts when its .py registers the node class; a disabled pack or a mere mention does not."""
    tmp, cfg = env
    _touch(Path(cfg["models_dir"]) / "matanyone2" / "matanyone2.pth")
    cn = tmp / "comfy" / "custom_nodes"
    (cn / "ComfyUI-MatAnyone2-Keyframes").mkdir()
    (cn / "other-pack").mkdir()
    (cn / "other-pack" / "x.py").write_text("# uses LoadMatAnyone2Model in a workflow\n", encoding="utf-8")
    (cn / "matanyone2.disabled").mkdir()
    (cn / "matanyone2.disabled" / "nodes.py").write_text("class LoadMatAnyone2Model:\n    pass\n", encoding="utf-8")
    assert G._matanyone(cfg) == ["węzeł ComfyUI-MatAnyone2"]
    (cn / "my_matanyone").mkdir()
    (cn / "my_matanyone" / "nodes.py").write_text(
        "class LoadMatAnyone2Model:\n    pass\nNODE_CLASS_MAPPINGS = {'LoadMatAnyone2Model': LoadMatAnyone2Model}\n",
        encoding="utf-8")
    assert G._matanyone(cfg) == []
    assert G.pack_dir(cfg, "ComfyUI-MatAnyone2") == cn / "my_matanyone"
    import shutil
    shutil.rmtree(cn / "my_matanyone")
    (cn / "comfy-matanyone2").mkdir()                         # Manager's folder name, by name alone
    assert G._matanyone(cfg) == []


def test_pack_scan_sees_a_pack_added_in_the_same_mtime_tick(tmp_path):
    """The scan cache must not hide a pack cloned while custom_nodes' own mtime stays the same (fast install / coarse
    filesystem clock): the cache key is the pack folders, not the parent's mtime."""
    import os
    cn = tmp_path / "custom_nodes"
    (cn / "other-pack").mkdir(parents=True)
    st = cn.stat()
    assert G.find_pack(cn, "ComfyUI-MatAnyone2", "LoadMatAnyone2Model") is None
    (cn / "my_matanyone").mkdir()
    (cn / "my_matanyone" / "nodes.py").write_text("class LoadMatAnyone2Model:\n    pass\n", encoding="utf-8")
    os.utime(cn, ns=(st.st_atime_ns, st.st_mtime_ns))         # parent mtime as before the clone
    assert G.find_pack(cn, "ComfyUI-MatAnyone2", "LoadMatAnyone2Model") == cn / "my_matanyone"


def test_gate_off_and_no_models_dir(env, monkeypatch):
    _tmp, cfg = env
    g = G.model_gate({"comfy_dir": cfg["comfy_dir"]})
    assert "models_dir" in g["matanyone"]["why"]
    monkeypatch.setenv("MD_MODEL_GATE", "0")
    assert G.model_gate(cfg) == {}


def test_apply_gate_locks_step_keeps_done_result():
    info = {"stages": [{"id": "matanyone", "state": "done", "why": ""}, {"id": "videomama", "state": "todo", "why": ""},
                       {"id": "vitmatte", "state": "locked", "why": "x"}],
            "steps": [{"id": "matanyone", "state": "done", "why": ""}, {"id": "videomama", "state": "todo", "why": ""}]}
    gate = {"videomama": {"missing": ["a"], "why": "Brak modelu VideoMaMa – Doktor"},
            "matanyone": {"missing": ["b"], "why": "Brak modelu MatAnyone2 – Doktor"}}
    G.apply_gate(info, gate, {"matanyone": ["matanyone"], "videomama": ["videomama"]})
    st = {s["id"]: s for s in info["stages"]}
    assert st["matanyone"]["state"] == "done"                     # an existing result stays usable (export, bases)
    assert st["videomama"]["state"] == "locked" and "Doktor" in st["videomama"]["why"]
    steps = {s["id"]: s for s in info["steps"]}
    assert steps["matanyone"]["state"] == "locked" and steps["videomama"]["state"] == "locked"   # cannot be opened / run
    assert set(info["models_missing"]) == {"videomama", "matanyone"}


@pytest.fixture
def proj(tmp_path, monkeypatch):
    from engine.pipeline import ObjectPipeline
    from test_zone_matte import _api_project
    monkeypatch.setattr(ObjectPipeline, "_zone_tracker", lambda self: None)
    return _api_project(tmp_path, monkeypatch)


def test_api_stages_and_require(proj, env, monkeypatch):
    app_module, api, shot, pipe, frames, start = proj
    tmp, cfg = env
    md = Path(cfg["models_dir"])
    for p in ("checkpoints/sam3.1_multiplex_fp16.safetensors", "cotracker/scaled_offline.pth"):
        _touch(md / p)
    _touch(tmp / "hf" / "hub" / "models--hustvl--vitmatte-base-composition-1k" / "snapshots" / "abc" / "config.json")
    real = app_module.load_config
    monkeypatch.setattr(app_module, "load_config", lambda *a, **k: {**real(*a, **k), **cfg})
    d = api.get("/api/object/obj/stages").json()
    steps = {s["id"]: s for s in d["steps"]}
    for sid in ("matanyone", "videomama", "ltx"):
        assert steps[sid]["state"] == "locked" and "Doktor" in steps[sid]["why"], sid
    assert steps["sam3"]["state"] != "locked" and steps["export"]["state"] != "locked"
    assert set(d["models_missing"]) >= {"matanyone", "videomama", "ltx"}
    r = api.post("/api/object/obj/finalize", json={"stage": "matanyone"})
    assert r.status_code == 409 and "MatAnyone2" in r.json()["detail"]


def test_vitmatte_stage_open_with_birefnet_only(env):
    """Stage 5 needs one edge model: BiRefNet_HR-matting / Lucida alone (no ViTMatte, commercial work) unlock it too."""
    tmp, cfg = env
    assert "vitmatte" in G.model_gate(cfg)
    _touch(tmp / "hf" / "hub" / "models--egeorcun--lucida" / "snapshots" / "abc" / "model.safetensors")
    assert "vitmatte" not in G.model_gate(cfg)


def test_edge_engine_menu_and_switch(proj, env, monkeypatch):
    """Stage 5 engine (user decision 2026-10-21): ViTMatte by default; BiRefNet when only it is installed; switching
    (menu shown only with both installed) moves the object's ViTMatte zones to the BiRefNet default model and back."""
    import shutil
    from engine.zones import Zone, load_zones, save_zone
    app_module, api, shot, pipe, frames, start = proj
    tmp, cfg = env
    real = app_module.load_config
    monkeypatch.setattr(app_module, "load_config", lambda *a, **k: {**real(*a, **k), **cfg})
    d = app_module._objects().dir("obj")
    save_zone(d, Zone("z_01", "add", "matte", start, matting="vitmatte", params={"region": "outline", "model_px": 504}))
    save_zone(d, Zone("z_02", "add", "matte", start, matting="vitmatte", params={"region": "outline", "vitmatte_model": "small"}))
    vm_cache = tmp / "hf" / "hub" / "models--hustvl--vitmatte-base-composition-1k"
    _touch(vm_cache / "snapshots" / "abc" / "config.json")
    s = api.get("/api/object/obj/stages").json()
    assert s["edge_engines"] == {"vitmatte": True, "birefnet": False} and s["edge_engine"] == "vitmatte"
    assert api.put("/api/object/obj/edge_engine", json={"engine": "birefnet"}).status_code == 409   # not installed
    _touch(tmp / "hf" / "hub" / "models--ZhengPeng7--BiRefNet_HR-matting" / "snapshots" / "abc" / "model.safetensors")
    s = api.get("/api/object/obj/stages").json()
    assert s["edge_engines"] == {"vitmatte": True, "birefnet": True} and s["edge_engine"] == "vitmatte"   # both: ViTMatte
    r = api.put("/api/object/obj/edge_engine", json={"engine": "birefnet"}).json()
    assert r["edge_engine"] == "birefnet" and sorted(r["zones_changed"]) == ["z_01", "z_02"]
    zs = {z.zone_id: z.params for z in load_zones(d)}
    assert zs["z_01"]["vitmatte_model"] == "birefnet_hr_matting" and "model_px" not in zs["z_01"]
    assert api.get("/api/object/obj/stages").json()["edge_engine"] == "birefnet"
    assert app_module._edge_engine_default_model("obj") == "birefnet_hr_matting"   # new zones follow the stage engine
    r = api.put("/api/object/obj/edge_engine", json={"engine": "vitmatte"}).json()
    assert all("vitmatte_model" not in z.params for z in load_zones(d))
    shutil.rmtree(vm_cache)                                   # only BiRefNet left: the stage is BiRefNet, no menu
    s = api.get("/api/object/obj/stages").json()
    assert s["edge_engines"] == {"vitmatte": False, "birefnet": True} and s["edge_engine"] == "birefnet"


def test_birefnet_stage_no_matanyone_zones(proj, env, monkeypatch):
    """BiRefNet stage (user report 2026-10-21): the zone engine list offers no ViTMatte / MatAnyone2 – a MatAnyone2 zone
    moves to BiRefNet on the switch, a zone switched to the per-frame engine gets the BiRefNet model, MatAnyone2 = 409."""
    from engine.zones import Zone, load_zones, save_zone
    app_module, api, shot, pipe, frames, start = proj
    tmp, cfg = env
    real = app_module.load_config
    monkeypatch.setattr(app_module, "load_config", lambda *a, **k: {**real(*a, **k), **cfg})
    d = app_module._objects().dir("obj")
    save_zone(d, Zone("z_01", "add", "matte", start, matting="matanyone", params={"region": "outline"}))
    save_zone(d, Zone("z_02", "add", "matte", start, matting="chroma", params={"region": "outline"}))
    _touch(tmp / "hf" / "hub" / "models--hustvl--vitmatte-base-composition-1k" / "snapshots" / "abc" / "config.json")
    _touch(tmp / "hf" / "hub" / "models--egeorcun--lucida" / "snapshots" / "abc" / "model.safetensors")
    r = api.put("/api/object/obj/edge_engine", json={"engine": "birefnet"}).json()
    assert r["zones_changed"] == ["z_01"]
    z1 = {z.zone_id: z for z in load_zones(d)}["z_01"]
    assert z1.matting == "vitmatte" and z1.params["vitmatte_model"] == "birefnet_hr_matting"
    assert api.patch("/api/object/obj/zones/z_02", json={"matting": "matanyone"}).status_code == 409
    assert api.patch("/api/object/obj/zones/z_02", json={"matting": "vitmatte"}).status_code == 200
    assert {z.zone_id: z for z in load_zones(d)}["z_02"].params["vitmatte_model"] == "birefnet_hr_matting"
    api.put("/api/object/obj/edge_engine", json={"engine": "vitmatte"})
    assert api.patch("/api/object/obj/zones/z_02", json={"matting": "matanyone"}).status_code == 200   # ViTMatte stage: allowed


# --- Cleanup 3D engines (docs/PLAN_CLEANUP_3D.md, P3) -----------------------------------------------------------------
@pytest.fixture
def small_klein(monkeypatch):
    monkeypatch.setattr(G, "KLEIN_FILES", {k: (a, b, c, d, 4) for k, (a, b, c, d, _n) in G.KLEIN_FILES.items()})
    monkeypatch.setattr(G, "KLEIN_LORA", {k: (a, b, c, d, 4) for k, (a, b, c, d, _n) in G.KLEIN_LORA.items()})


def test_cleanup3d_engines_reasons(env, small_klein):
    tmp, cfg = env
    md = Path(cfg["models_dir"])
    e = G.cleanup3d_engines(cfg)
    assert set(e) == {"lama", "qwen21_edit", "klein_restore"} and not e["lama"]["ok"] and not e["klein_restore"]["ok"]
    assert e["lama"]["reason"].startswith("Brak modelu LaMa") and "Doktor → „Zainstaluj”" in e["lama"]["reason"]
    r = e["klein_restore"]["reason"]
    assert r.startswith("Brak modelu FLUX 3 Image Klein + LoRA Restore: ") and "(+2)" in r
    assert "Doktor → „Zainstaluj FLUX 3 Image Klein” i „Zainstaluj LoRA Restore (FLUX 3 Image Klein)”" in r
    assert len(e["klein_restore"]["missing"]) == 4
    _touch(md / "inpaint" / "big-lama.pt")
    for folder, fn, *_ in G.KLEIN_FILES.values():
        _touch(md / folder / fn, 4)
    e = G.cleanup3d_engines(cfg)
    assert e["lama"] == {"ok": True, "reason": "", "missing": []}
    assert not e["klein_restore"]["ok"] and e["klein_restore"]["missing"] == ["loras/flux-3-image-klein-restore.safetensors"]
    assert e["klein_restore"]["reason"].startswith("Brak modelu LoRA Restore (FLUX 3 Image Klein): loras/")
    assert "„Zainstaluj FLUX 3 Image Klein”" not in e["klein_restore"]["reason"]
    folder, fn, *_ = G.KLEIN_LORA["lora"]
    _touch(md / folder / fn, 4)
    assert G.cleanup3d_engines(cfg)["klein_restore"] == {"ok": True, "reason": "", "missing": []}


def test_cleanup3d_qwen21_gate(env, monkeypatch):
    """Qwen-Image-2.1 (user 2026-11-10): three files of Comfy-Org/Qwen-Image-2.1 (the ones remove_test.py mode q21 ran)."""
    tmp, cfg = env
    md = Path(cfg["models_dir"])
    assert {k: v[1] for k, v in G.QWEN21_FILES.items()} == {
        "vae": "qwen_image_2.1_vae_bf16.safetensors", "text_encoder": "qwen3vl_8b_int8_convrot.safetensors",
        "unet": "qwen_image_2.1_int8_convrot.safetensors"}
    assert all(v[2] == "Comfy-Org/Qwen-Image-2.1" for v in G.QWEN21_FILES.values())
    monkeypatch.setattr(G, "QWEN21_FILES", {k: (a, b, c, d, 4) for k, (a, b, c, d, _n) in G.QWEN21_FILES.items()})
    e = G.cleanup3d_engines(cfg)["qwen21_edit"]
    assert not e["ok"] and len(e["missing"]) == 3 and "(+1)" in e["reason"]
    assert e["reason"].startswith("Brak modelu Qwen-Image-2.1: ") and e["reason"].endswith(
        "Doktor → „Zainstaluj Qwen-Image-2.1”")
    rows = G.qwen21_status(md)
    assert rows[0]["url"] == ("https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main/vae/"
                              "qwen_image_2.1_vae_bf16.safetensors")
    for folder, fn, *_ in G.QWEN21_FILES.values():
        _touch(md / folder / fn, 4)
    folder, fn, *_ = G.QWEN21_FILES["unet"]
    _touch(md / folder / fn, 1)                                   # truncated = not there
    assert G.cleanup3d_engines(cfg)["qwen21_edit"]["missing"] == [f"{folder}/{fn}"]
    _touch(md / folder / fn, 4)
    assert G.cleanup3d_engines(cfg)["qwen21_edit"] == {"ok": True, "reason": "", "missing": []}
    assert "models_dir" in G.cleanup3d_engines({"comfy_dir": cfg["comfy_dir"]})["qwen21_edit"]["reason"]


def test_cleanup3d_engines_truncated_file_and_no_models_dir(env, small_klein, monkeypatch):
    tmp, cfg = env
    md = Path(cfg["models_dir"])
    for folder, fn, *_ in list(G.KLEIN_FILES.values()) + list(G.KLEIN_LORA.values()):
        _touch(md / folder / fn, 4)
    folder, fn, *_ = G.KLEIN_FILES["unet"]
    _touch(md / folder / fn, 1)                                   # much smaller than expected = not there
    assert G.cleanup3d_engines(cfg)["klein_restore"]["missing"] == [f"{folder}/{fn}"]
    e = G.cleanup3d_engines({"comfy_dir": cfg["comfy_dir"]})
    assert "models_dir" in e["lama"]["reason"] and "models_dir" in e["klein_restore"]["reason"]
    monkeypatch.setenv("MD_MODEL_GATE", "0")
    assert all(v["ok"] for v in G.cleanup3d_engines({}).values())
    assert G.cleanup3d_solve({})["ok"]


def test_cleanup3d_engines_match_contract_and_solve(env, monkeypatch):
    from engine.cleanup3d.types import ENGINES
    from engine import installer
    tmp, cfg = env
    assert set(G.cleanup3d_engines(cfg)) == set(ENGINES)
    monkeypatch.setattr(installer, "COLMAP_DIR", tmp / "bin" / "colmap")
    s = G.cleanup3d_solve(cfg)
    assert not s["ok"] and s["reason"] == "Brak programu COLMAP (CUDA) – Doktor → „Zainstaluj COLMAP (CUDA)”"
    _touch(tmp / "bin" / "colmap" / "bin" / "colmap.exe")
    assert G.cleanup3d_solve(cfg)["ok"]


def test_matanyone_running_comfy_decides(env, monkeypatch):
    """MatteDesk-dev issue 13 after 0.64: the Doctor (asking the running ComfyUI) said MatAnyone2 was installed, the
    stage gate (looking at comfy_dir on disk) kept it locked. When ComfyUI answers, its nodes and its checkpoint list
    decide; when it does not, the disk does."""
    _tmp, cfg = env
    monkeypatch.setenv("MD_GATE_COMFY", "1")
    G._COMFY_CACHE.clear()
    loader = {"input": {"required": {"checkpoint": [["matanyone2.pth"], {"default": "matanyone2.pth"}]}}}
    answers = {"LoadMatAnyone2Model": loader, "MatAnyone2RunKeyframes": {"input": {}}}
    calls = []

    def probe(url, node, timeout):
        calls.append(node)
        return answers.get(node, {}) if answers is not None else None
    monkeypatch.setattr(G, "_probe_object_info", probe)
    assert G._matanyone(cfg) == []                     # nothing on disk, ComfyUI has the nodes and the weights
    n = len(calls)
    assert G._matanyone(cfg) == [] and len(calls) == n  # cached
    G._COMFY_CACHE.clear()
    answers = {"LoadMatAnyone2Model": {"input": {"required": {"checkpoint": [[]]}}}}   # no keyframes node, no weights
    assert G._matanyone(cfg) == ["węzeł ComfyUI-MatAnyone2-Keyframes", "matanyone2/matanyone2.pth"]
    G._COMFY_CACHE.clear()
    answers = None                                     # ComfyUI off: the disk decides
    assert G._matanyone(cfg) == ["węzeł ComfyUI-MatAnyone2", "węzeł ComfyUI-MatAnyone2-Keyframes",
                                 "matanyone2/matanyone2.pth"]
