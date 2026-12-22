# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""UI v4 agent A1 (docs/PLAN_UI_PROSTY.md p. 1 + 2, 2026-12-04): the „Projekt ▾” menu, the start screen and the project
dialog modes. Text checks of static/project_menu.js, static/app.js and static/index.html (the flow itself was checked
in the browser)."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parent.parent / "static"
HTML = (STATIC / "index.html").read_text(encoding="utf-8")
PM = (STATIC / "project_menu.js").read_text(encoding="utf-8")
APP = (STATIC / "app.js").read_text(encoding="utf-8")


def test_loaded_after_objects_js_and_replaces_the_placeholder():
    scripts = re.findall(r'<script src="/static/([^"]+)"', HTML)
    assert scripts.index("project_menu.js") > scripts.index("objects.js") > scripts.index("app.js")
    assert "window.MD.openProjectDialog = (mode) => openDialog(mode || 'open')" in PM
    assert "DOMContentLoaded" in PM   # installed again after every script ran


def test_menu_items_and_shortcuts():
    for label in ("Nowy…", "Otwórz…", "Ostatnie", "Plate'y…", "Zapisz", "Zapisz jako…"):
        assert f"'{label}'" in PM or f'"{label}"' in PM, label
    assert "/api/project/recent" in PM and "/api/project/save" in PM
    assert "k === 's'" in PM and "k === 'o'" in PM and "k === 'n'" not in PM   # no Ctrl+N (the browser keeps it)
    for kbd in ("Ctrl+S", "Ctrl+Shift+S", "Ctrl+O"):
        assert f"<kbd>{kbd}</kbd>" in HTML, kbd                                # the Shortcuts window lists them
    menu = HTML.split('id="projectMenu"', 1)[1].split("</div>", 1)[0]           # the old „📁 Projekt” button = the menu now
    assert 'id="openProjectModalBtn"' in menu and "Projekt ▾" in menu


def test_start_screen_and_empty_panel():
    assert 'id="startScreen"' in HTML and "ssNewBtn" in PM and "ssOpenBtn" in PM
    assert "md-no-project" in PM
    m = re.search(r'<div class="stage-panel-empty" id="stagePanelEmpty">(.*?)</div>', HTML)
    assert m and m.group(1).strip() == ""                                      # nothing that duplicates the start screen


def test_project_dialog_folds_aux_plates_and_has_no_recent_list():
    assert 'id="recentProjectsGroup"' not in HTML and "loadRecentProjects" not in APP
    box = HTML.split('id="auxPlatesBox"', 1)[1].split("<!-- /auxPlatesBox -->", 1)[0]
    for i in ("inputCleanPlate", "inputBacklitPlate", "inputDepthPlate", "plateRepair-cleanplate",
              "plateRepair-backlit", "plateRepair-depth"):
        assert f'id="{i}"' in box, i
    before = HTML.split('id="auxPlatesBox"', 1)[0]
    assert 'id="inputBeautyPlate"' in before and 'id="plateRepair-beauty"' in before and 'id="frameNumberingGroup"' in before
    for r in ("beauty", "cleanplate", "backlit", "depth"):                      # agent A2 fills them – left empty here
        assert f'<div class="plate-repair" id="plateRepair-{r}"></div>' in HTML, r
    assert "showProjectModal(mode = 'open'" in APP and "syncAuxPlates" in APP
    assert "clear plate, backlit, głębia" in HTML


def test_new_object_only_after_new():
    assert "md-project-dialog-done" in APP and "md-project-dialog-done" in PM
    # the whole handler, up to its closing line (a fixed 600 characters cut it off once the 🔧 Naprawa branch came in)
    block = PM.split("addEventListener('md-project-dialog-done'", 1)[1].split("\n  });", 1)[0]
    assert "d.mode !== 'new'" in block and "openNewObject()" in block and "/api/objects" in block and "if (!list.length)" in block


def test_syntax_in_node():
    node = shutil.which("node")
    if not node:
        pytest.skip("node nie jest zainstalowany")
    for f in ("project_menu.js", "app.js"):
        r = subprocess.run([node, "--check", str(STATIC / f)], capture_output=True, text=True)
        assert r.returncode == 0, (f, r.stderr)


def test_open_goes_straight_to_the_manifest_picker_2026_12_05():
    """User 2026-12-05: „Otwórz…” (menu, Ctrl+O, start screen) opens the system file picker for the shot manifest at once –
    no dialog in between; the work folder = the manifest's folder (project.json inside matte_desk = its parent); a failed
    open falls back to the filled dialog."""
    pm = (STATIC / "project_menu.js").read_text(encoding="utf-8")
    assert "item('Otwórz…', 'Ctrl+O', () => openFile()" in pm
    assert "querySelector('#ssOpenBtn').addEventListener('click', () => openFile())" in pm
    assert "e.preventDefault(); e.stopPropagation();\n      openFile();" in pm.replace("\r\n", "\n")
    assert "kind: 'manifest'" in pm and "file === 'project.json'" in pm and "openProjectModal.style.display = 'flex'" in pm
    app_src = (STATIC.parent / "app.py").read_text(encoding="utf-8")
    assert 'kind: Optional[str] = ""' in app_src and '("Manifest ujęcia", "shot_manifest_*.json")' in app_src
