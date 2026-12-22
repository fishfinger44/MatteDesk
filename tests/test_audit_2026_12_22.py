# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fixes of the audit 2026-12-22: one „is ComfyUI there” question per GET /api/cleanup, the MergeMatte button's code
stays valid Python 2.7 (Nuke 11 / 12)."""
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))


class _Offline:
    """A ComfyUI that is not running: every node question would wait for a refused connection (~2 s on Windows)."""
    host, base_url = "127.0.0.1", "http://127.0.0.1:1"

    def __init__(self):
        self.probes = self.asked = 0

    def _listening(self, connect_timeout=3.0):
        self.probes += 1
        assert connect_timeout <= 0.5
        return False

    def get_object_info(self, *_a):
        self.asked += 1
        return None


def test_cleanup_panel_asks_an_offline_comfyui_once(tmp_path, monkeypatch):
    from test_zone_matte import _api_project
    app_module, api, *_ = _api_project(tmp_path, monkeypatch, n=2)
    off = _Offline()
    monkeypatch.setattr(app_module, "_comfy_client", lambda: off)
    r = api.get("/api/cleanup")
    assert r.status_code == 200, r.text
    assert off.probes == 1 and off.asked == 0
    assert any(m["id"] == "vace" for m in r.json()["model_info"])


def test_merge_matte_button_is_valid_python_27():
    """Python 2.7 refuses `del x` when a nested function reads x („can not delete variable referenced in nested scope”)."""
    tree = ast.parse((ROOT / "engine" / "merge_matte_button.py").read_text(encoding="utf-8"))
    bad = []
    for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
        nested = [n for n in ast.walk(fn) if isinstance(n, (ast.FunctionDef, ast.Lambda)) and n is not fn]
        used = {x.id for n in nested for x in ast.walk(n) if isinstance(x, ast.Name)}
        bad += [t.id for d in ast.walk(fn) if isinstance(d, ast.Delete) for t in d.targets
                if isinstance(t, ast.Name) and t.id in used]
    assert not bad
