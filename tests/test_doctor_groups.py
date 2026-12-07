# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""Doctor layout (user decision 2026-12-06): categories like the phases, one block per engine (doctor.DOCTOR_GROUPS)."""

from pathlib import Path

import doctor

ROOT = Path(__file__).resolve().parents[1]


def test_every_component_has_an_engine_block():
    # every model / node / tool row the module filter knows belongs to an engine block (never the „Inne” leftovers)
    missing = [n for n in doctor.MODULE_OF if n not in doctor.GROUP_OF]
    assert not missing, missing
    assert len(doctor.GROUP_OF) == sum(len(g[4]) for g in doctor.DOCTOR_GROUPS), "an item in two blocks"
    cats = [c for c, _ in doctor.DOCTOR_CATEGORIES]
    assert all(g[0] in cats for g in doctor.DOCTOR_GROUPS)
    assert len({g[1] for g in doctor.DOCTOR_GROUPS}) == len(doctor.DOCTOR_GROUPS)


def test_engine_parts_share_one_block():
    g = {k: names for _, k, _, _, names in doctor.DOCTOR_GROUPS}
    assert {"ComfyUI-MatAnyone2", "ComfyUI-MatAnyone2-Keyframes", "Model: MatAnyone2", "MatAnyone2 VRAM Patch"} <= set(g["matanyone2"])
    assert {"SAM 3.1 Core Nodes", "Model: SAM 3.1"} <= set(g["sam3"])
    assert {doctor.KLEIN_ITEM, doctor.KLEIN_LORA_ITEM} <= set(g["flux3_klein"])


def test_unknown_items_go_to_other_and_order_follows_the_table():
    items = [doctor.CheckItem(name=n, category="x", status="ok", message="") for n in ("Model: SAM 3.1", "Nowa rzecz", "Python Version")]
    gs = doctor.doctor_groups(items)
    assert [g["key"] for g in gs] == ["mattedesk", "other", "sam3"]
    assert gs[1]["items"] == ["Nowa rzecz"] and gs[1]["category"] == "system"


def test_ui_renders_blocks_with_one_install_button():
    js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    for s in ("doctor-install-grp", "Zainstaluj wszystko", 'class="doc-grp st-', "data.groups", "grpActs"):
        assert s in js, s


def test_block_size_counts_missing_actions_once():
    it = lambda n, st, act: doctor.CheckItem(name=n, category="x", status=st, message="", action=act,
                                             install_gb=doctor.INSTALL_GB.get((act or "").replace("install_", "", 1)))
    items = [it("ComfyUI-MatAnyone2", "error", "install_matanyone2_node"), it("ComfyUI-MatAnyone2-Keyframes", "error", "install_nodes"),
             it("Model: MatAnyone2", "error", "install_matanyone2_weights"), it("MatAnyone2 VRAM Patch", "ok", None),
             it("ComfyUI-PlateMatte", "error", "install_nodes"), it("Aktualizacja ComfyUI", "info", "install_comfy_update")]
    g = {x["key"]: x for x in doctor.doctor_groups(items)}
    assert g["matanyone2"]["size_gb"] == round(0.02 + 0.01 + 0.14, 2)
    assert g["comfyui"]["size_gb"] == 0          # the ComfyUI update is its own action, never in a block's download


def test_locked_stage_names_its_doctor_block():
    from engine import stage_models as sm
    keys = {g[1] for g in doctor.DOCTOR_GROUPS}
    assert set(sm.INSTALL_GROUP) == set(sm.CHECKS) and set(sm.INSTALL_GROUP.values()) <= keys
    info = {"stages": [{"id": "videomama", "state": "todo"}], "steps": [{"id": "videomama", "state": "todo"}]}
    gate = {"videomama": {"missing": ["x"], "why": "w", "model": "VideoMaMa", "install": "videomama"}}
    out = sm.apply_gate(info, gate, {"videomama": ["videomama"]})
    assert out["steps"][0]["install"] == "videomama" and out["stages"][0]["install"] == "videomama"
    js = (ROOT / "static" / "objects.js").read_text(encoding="utf-8")
    assert js.count("offerStageInstall(x.install") == 2   # phase item and stage tab
