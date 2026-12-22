# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""Headless run of the ViTMatte zone panel (static/zones.js) and the brush fixes (static/brush.js) in jsdom with a fake
API – tests/js/zones_harness.mjs.

Needs Node and jsdom: `cd tests/js && npm ci` (versions in tests/js/package-lock.json, node_modules outside git). Skipped
with that reason when either is missing – a skip here means the panels were NOT checked."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "tests" / "js" / "zones_harness.mjs"


def test_zone_panel_flow_in_jsdom():
    node = shutil.which("node")
    if not node:
        pytest.skip("node nie jest zainstalowany – harness jsdom panelu Strefy pominięty")
    probe = subprocess.run([node, "-e", "require('jsdom')"], capture_output=True, text=True, cwd=str(HARNESS.parent))
    if probe.returncode != 0:
        pytest.skip("brak pakietu jsdom – zainstaluj: cd tests/js && npm ci; panele Strefy / Pędzel NIE sprawdzone")
    r = subprocess.run([node, str(HARNESS)], capture_output=True, text=True, encoding="utf-8", cwd=str(ROOT), timeout=120)
    assert r.returncode == 0, f"harness zones.js:\n{r.stdout[-2000:]}\n{r.stderr[-4000:]}"
    assert "OK zones harness" in r.stdout


def test_sam3_points_undo_one_at_a_time():
    """Ctrl+Z on SAM 3.1 points removes the last point only (user 2026-12-09) – tests/js/points_undo.cjs runs the real
    history functions of static/objects.js in plain Node (no jsdom)."""
    node = shutil.which("node")
    if not node:
        pytest.skip("node nie jest zainstalowany – cofanie punktów SAM 3.1 NIE sprawdzone")
    r = subprocess.run([node, str(ROOT / "tests" / "js" / "points_undo.cjs")], capture_output=True, text=True,
                       encoding="utf-8", cwd=str(ROOT), timeout=60)
    assert r.returncode == 0 and "OK points undo" in r.stdout, f"{r.stdout}\n{r.stderr}"


def test_sam3_pending_point_marks_can_be_deleted():
    """Marks of points not computed yet (user 2026-12-16): cleared points leave no mark, 🔑✕ removes a pending one, drafts
    survive a key reload and never move to another object – tests/js/points_pending.cjs."""
    node = shutil.which("node")
    if not node:
        pytest.skip("node nie jest zainstalowany – znaczniki punktów SAM 3.1 NIE sprawdzone")
    r = subprocess.run([node, str(ROOT / "tests" / "js" / "points_pending.cjs")], capture_output=True, text=True,
                       encoding="utf-8", cwd=str(ROOT), timeout=60)
    assert r.returncode == 0 and "OK points pending" in r.stdout, f"{r.stdout}\n{r.stderr}"


def test_typing_in_a_dialog_above_the_progress_window():
    """A running job (proxy after „Create project”) must not swallow the keys typed into „＋ Nowy obiekt” (user
    2026-12-15) – tests/js/dialog_over_job.cjs runs the real static/ui.js + static/jobs.js in jsdom."""
    node = shutil.which("node")
    if not node:
        pytest.skip("node nie jest zainstalowany – klawiatura w oknie nad postępem NIE sprawdzona")
    probe = subprocess.run([node, "-e", "require('jsdom')"], capture_output=True, text=True, cwd=str(HARNESS.parent))
    if probe.returncode != 0:
        pytest.skip("brak pakietu jsdom – zainstaluj: cd tests/js && npm ci; klawiatura w oknie nad postępem NIE sprawdzona")
    r = subprocess.run([node, str(HARNESS.parent / "dialog_over_job.cjs")], capture_output=True, text=True,
                       encoding="utf-8", cwd=str(ROOT), timeout=60)
    assert r.returncode == 0 and "OK" in r.stdout, f"{r.stdout}\n{r.stderr}"


def test_unapplied_exposure_asks_before_any_model():
    """EV / γ sliders moved without „Zastosuj” (user 2026-12-21): every call that starts a model asks first – apply, the
    saved values, or nothing. tests/js/exposure_ask.cjs runs the real static/ui.js + static/exposure.js in jsdom."""
    node = shutil.which("node")
    if not node or not (HARNESS.parent / "node_modules" / "jsdom").exists():
        pytest.skip("node / jsdom not installed")
    r = subprocess.run([node, str(HARNESS.parent / "exposure_ask.cjs")], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
