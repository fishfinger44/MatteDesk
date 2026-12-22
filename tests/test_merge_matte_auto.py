# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""MergeMatte „auto wg tła” (engine/merge_matte_auto.py, user request 2026-12-06): synthetic plates only."""

import re

import numpy as np
import pytest

from engine import merge_matte as mm
from engine import merge_matte_auto as mma


def _scene(h=160, w=160, old=(1.0, 1.0, 1.0)):
    """A red disc with a 14 px soft edge shot against a bright old background (the plate's edge carries it)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot(yy - h / 2, xx - w / 2)
    a = np.clip((50 - r) / 14 + 0.5, 0, 1).astype(np.float32)
    f = np.array([0.7, 0.15, 0.1], np.float32)
    plate = a[..., None] * f + (1 - a[..., None]) * np.array(old, np.float32)
    return plate.astype(np.float32), a


def test_auto_lowers_background_in_edge_over_dark_bg():
    plate, a = _scene()
    base = {**mm.KNOB_DEFAULTS, "log_curve": "none"}
    res = mma.auto_knobs(plate, a, np.array([0.05, 0.07, 0.15], np.float32), base)
    assert set(res["knobs"]) == set(mma.AUTO_KNOBS)
    assert res["after"]["mean_abs"] < res["start"]["mean_abs"] * 0.7, res
    assert res["knobs"]["decon"] > 0          # the bright old sky is pulled out of the edge
    assert res["after"]["luma"] < res["start"]["luma"]   # the bright halo goes down


def test_auto_depends_on_the_background():
    plate, a = _scene()
    base = {**mm.KNOB_DEFAULTS, "log_curve": "none"}
    dark = mma.auto_knobs(plate, a, np.array([0.05, 0.05, 0.05], np.float32), base)
    white = mma.auto_knobs(plate, a, np.array([1.0, 1.0, 1.0], np.float32), base)
    # over the same bright background as on set there is far less to fix than over black
    assert white["start"]["mean_abs"] < dark["start"]["mean_abs"]
    assert white["knobs"] != dark["knobs"]


def test_auto_keeps_creative_knobs_and_needs_an_edge():
    plate, a = _scene()
    base = {**mm.KNOB_DEFAULTS, "log_curve": "none", "wrap": 0.3, "choke": 1.0}
    res = mma.auto_knobs(plate, a, np.array([0.0, 0.0, 0.0], np.float32), base)
    assert "wrap" not in res["knobs"] and "choke" not in res["knobs"]
    with pytest.raises(ValueError):
        mma.auto_knobs(plate, (a > 0.5).astype(np.float32), np.zeros(3, np.float32), base)


def test_auto_reports_progress_and_can_be_cancelled():
    plate, a = _scene()
    base = {**mm.KNOB_DEFAULTS, "log_curve": "none"}
    seen = []
    mma.auto_knobs(plate, a, np.zeros(3, np.float32), base, progress=lambda d, t: seen.append((d, t)))
    assert seen and seen[-1][0] == seen[-1][1] and all(d <= t for d, t in seen)
    assert [d for d, _ in seen] == sorted(d for d, _ in seen)

    class Stop(Exception):
        pass

    def cancel(d, t):
        if d > 3:
            raise Stop()
    with pytest.raises(Stop):
        mma.auto_knobs(plate, a, np.zeros(3, np.float32), base, progress=cancel)


def test_parallel_search_equals_serial():
    plate, a = _scene()
    base = {**mm.KNOB_DEFAULTS, "log_curve": "none"}
    bg = np.array([0.05, 0.07, 0.15], np.float32)
    assert mma.auto_knobs(plate, a, bg, base, workers=1)["knobs"] == mma.auto_knobs(plate, a, bg, base, workers=6)["knobs"]


# ---------------------------------------------------------------- the button of the Nuke node (user request 2026-12-21)
def test_button_is_self_contained_and_searches_like_the_engine():
    import ast
    from engine import merge_matte_nk as mmnk
    code = mmnk.button_code()
    tree = ast.parse(code)
    assert code.isascii() and "matte_desk" not in code.lower() and "numpy" not in code
    mods = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert mods == {"math", "shutil", "tempfile", "nuke"}
    assert not [n for n in ast.walk(tree) if isinstance(n, (ast.JoinedStr, ast.ImportFrom))]    # Python 2.7 of Nuke 11
    vals = {n.targets[0].id: n.value for n in ast.walk(tree) if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
    assert [(k, tuple(v)) for k, v in ast.literal_eval(vals["SEARCH"])] == [(k, tuple(v)) for k, v in mma.SEARCH]
    kw = lambda name: {k.arg: ast.literal_eval(k.value) for k in vals[name].keywords}
    assert kw("NEEDS") == mma.NEEDS
    assert kw("DEFAULTS") == {k: float(mm.KNOB_DEFAULTS[k]) for k in mma.AUTO_KNOBS}
    assert set(ast.literal_eval(vals["PX"])) == set(mm.PX_KNOBS)
    assert set(kw("DEFAULTS")) | set(ast.literal_eval(vals["OTHER"])) == set(mm.KNOB_RANGES) - {"mix"}


def test_button_builds_its_helpers_inside_the_group():
    from engine import merge_matte_nk as mmnk
    code = mmnk.button_code()
    assert code.index("nuke.nodeCopy(") < code.index("parent.end()") < code.index("node.begin()") < code.index("result = run()")
    t = mmnk.group_nk()
    assert 'nuke.toNode(i)' in code and "\n name BG\n" in t and "\n name FG\n" in t      # the inputs it reads


def test_button_code_survives_the_nuke_script():
    from engine import merge_matte_nk as mmnk
    line = next(ln for ln in mmnk.group_nk().splitlines() if "addUserKnob {22 auto_bg " in ln)
    txt = line[line.index(' T "') + 4:line.rindex('" +STARTLINE')]
    assert re.sub(r"\\(.)", lambda m: "\n" if m[1] == "n" else m[1], txt) == mmnk.button_code()


def test_edge_bands_do_not_depend_on_the_bg_alpha():
    """An opaque BG (a card: alpha 1) switched Darken / Match / Edge blur off: the comp's alpha had no edge any more."""
    from engine import merge_matte_nk as mmnk
    t = mmnk.group_nk()
    n = lambda name: next(b for b in t.split("\n}\n") if f"\n name {name}\n" in b)
    assert "Multiply {" in n("bg_no_alpha") and " channels alpha" in n("bg_no_alpha") and " value 0" in n("bg_no_alpha")
    assert "push $Nbg_no_alpha" in n("Dot_bg") and "push $NBG\n" in n("Dot_bg_alpha")
    assert " operation under" in n("bg_alpha_under") and "push $Nbg_alpha_back" in n("Output1")
