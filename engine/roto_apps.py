# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""engine/roto_apps.py - the curves of stage Roto (engine/roto.py) for After Effects (a .jsx script) and for the Fusion page of
DaVinci Resolve (a .setting, also pasted as text). User decision 2026-12-27; Nuke = engine/roto_nuke.py.

Neither program is on the workstation: the texts follow the After Effects Scripting Guide (Shape object) and .setting files saved
by Fusion, and tests/test_roto.py reads them back and draws them - opening them in the programs is still to be done.

Both key a whole path, so there is a key in every frame (a picture that stands still keeps only its first and last one).

  After Effects  one mask per shape on a white solid: Add / Subtract in the order of our list. The softness all points of a shape share
                 = Mask Feather, more at a point = a feather point (outwards only, so the path runs half of it further in there).
  Fusion         one Polygon per shape, each through the one before (Merge / Subtract), the last one masks a white Background.
                 One softness per shape: a Fusion polygon has no softness of its own at a point."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

import numpy as np

from engine.roto import Curves, widths
from engine.roto_nuke import ascii_name, names, outward, ramp, runs

RAMP = 1.386                     # our softness (a Gaussian) -> width of a straight ramp just as soft: sqrt(12) / 2.5


def _used(th: np.ndarray) -> List[int]:
    """Frames that need a key: all but those that stand between two frames of the same shape."""
    same = [np.abs(a - b).max() < 0.005 for a, b in zip(th[:-1], th[1:])]
    return [i for i in range(len(th)) if not (0 < i < len(th) - 1 and same[i - 1] and same[i])]


def jsx_text(c: Curves, layer: str, label: str) -> str:
    w, h = c.d["size"]
    nm = names(c.d["shapes"])
    r = lambda v: np.round(v, 2).tolist()                 # noqa: E731
    data = []
    for s in c.d["shapes"]:
        base = float(widths(s).min())
        extra = ramp(s, base)
        parts = runs(c, s)
        for i, (f, th) in enumerate(parts):
            p = th[:, :, 0] - (outward(th) * extra[None, :, None] / 2 if extra.any() else 0) + 0.5
            use = _used(th)
            data.append({"n": nm[s["id"]] + (f"_{i + 1}" if len(parts) > 1 else ""), "m": ("SUBTRACT" if s["hole"] else "ADD") if s["on"] else "NONE",
                         "f": f, "l": f + len(th) - 1, "s": round(base * RAMP, 1), "e": r(extra) if extra.any() else 0,
                         "k": [[f + t, r(p[t]), r(th[t, :, 1] - th[t, :, 0]), r(th[t, :, 2] - th[t, :, 0])] for t in use]})
    return """// MatteDesk – %(label)s
// After Effects: File → Scripts → Run Script File… with the plate's comp open (active).
// Plate frame FIRST = comp time 0; a comp of another size than the plate gets the shapes scaled.
(function () {
  var W = %(w)d, H = %(h)d, FIRST = %(first)d, NAME = %(name)s;
  var S = %(data)s;
  var comp = app.project.activeItem;
  if (!(comp && comp instanceof CompItem)) { alert("MatteDesk: otwórz kompozycję z plate'em (aktywną) i uruchom skrypt ponownie."); return; }
  var sx = comp.width / W, sy = comp.height / H, dt = comp.frameDuration;
  function xy(a) { var o = []; for (var i = 0; i < a.length; i++) o.push([a[i][0] * sx, a[i][1] * sy]); return o; }
  app.beginUndoGroup("MatteDesk: " + NAME);
  var L = comp.layers.addSolid([1, 1, 1], NAME, comp.width, comp.height, comp.pixelAspect, comp.duration);
  L.comment = %(label_js)s;
  var MODES = {ADD: MaskMode.ADD, SUBTRACT: MaskMode.SUBTRACT, NONE: MaskMode.NONE};
  for (var i = 0; i < S.length; i++) {
    var s = S[i], m = L.Masks.addProperty("ADBE Mask Atom"), times = [], vals = [];
    m.name = s.n; m.maskMode = MODES[s.m];
    for (var k = 0; k < s.k.length; k++) {
      var sh = new Shape();
      sh.vertices = xy(s.k[k][1]); sh.inTangents = xy(s.k[k][2]); sh.outTangents = xy(s.k[k][3]); sh.closed = true;
      if (s.e) {
        var seg = [], rel = [], rad = [], zero = [];
        for (var j = 0; j < s.e.length; j++) { seg.push(j); rel.push(0); rad.push(s.e[j] * sx); zero.push(0); }
        sh.featherSegLocs = seg; sh.featherRelSegLocs = rel; sh.featherRadii = rad;
        sh.featherTypes = zero; sh.featherInterps = zero; sh.featherTensions = zero; sh.featherRelCornerAngles = zero;
      }
      times.push((s.k[k][0] - FIRST) * dt); vals.push(sh);
    }
    var path = m.property("ADBE Mask Shape");
    if (vals.length == 1) path.setValue(vals[0]); else path.setValuesAtTimes(times, vals);
    if (s.s > 0) m.property("ADBE Mask Feather").setValue([s.s * sx, s.s * sy]);
    var op = m.property("ADBE Mask Opacity"), t0 = (s.f - FIRST) * dt, t1 = (s.l - FIRST) * dt;
    if (t0 > 0) { op.setValueAtTime(0, 0); op.setValueAtTime(t0, 100); }
    if (t1 + dt < comp.duration) { op.setValueAtTime(t0, 100); op.setValueAtTime(t1 + dt, 0); }
    for (var q = 1; q <= op.numKeys; q++) op.setInterpolationTypeAtKey(q, KeyframeInterpolationType.HOLD);
  }
  app.endUndoGroup();
})();
""" % {"label": label.replace("\n", " "), "w": w, "h": h, "first": int(c.d["coverage"][0][0]), "name": json.dumps(layer),
       "data": json.dumps(data, separators=(",", ":")), "label_js": json.dumps(label)}


def _n(v: float) -> str:
    s = f"{float(v):.7f}".rstrip("0").rstrip(".")
    return s if s not in ("", "-0") else "0"


def _polyline(th: np.ndarray, w: int, h: int) -> str:
    """Fusion counts from the middle of the picture, x in widths, y in heights and up; the handles from their point."""
    k = np.array([1.0 / w, -1.0 / h])
    p, i, o = (th[:, 0] + 0.5) * k + [-0.5, 0.5], (th[:, 1] - th[:, 0]) * k, (th[:, 2] - th[:, 0]) * k
    return "Polyline { Closed = true, Points = { %s } }" % ", ".join(
        "{ X = %s, Y = %s, LX = %s, LY = %s, RX = %s, RY = %s }" % tuple(map(_n, (*a, *b, *e))) for a, b, e in zip(p, i, o))


def fusion_text(c: Curves, node: str) -> Tuple[str, int]:
    """(.setting text, number of polygons)."""
    w, h = c.d["size"]
    nm = names(c.d["shapes"])
    tools: List[str] = []
    prev, x = "", 0
    size = f"MaskWidth = Input {{ Value = {w}, }}, MaskHeight = Input {{ Value = {h}, }}, PixelAspect = Input {{ Value = {{ 1, 1 }}, }}, UseFrameFormatSettings = Input {{ Value = 0, }}"
    for s in c.d["shapes"]:
        parts = runs(c, s)
        for i, (f, th) in enumerate(parts):
            t = ascii_name(f"{nm[s['id']]}_{i + 1}" if len(parts) > 1 else nm[s["id"]])
            t = t if t[0].isalpha() else "R_" + t
            last = f + len(th) - 1
            soft = float(np.median(widths(s)))
            keys = ", ".join("[%d] = { %d, Flags = { Linear = true, LockedY = true }, Value = %s }" % (f + k, n, _polyline(th[k], w, h))
                             for n, k in enumerate(_used(th)))
            level = ", ".join("[%d] = { %d, Flags = { Linear = true } }" % q for q in ((f - 1, 0), (f, 1), (last, 1), (last + 1, 0)))
            inp = ['Filter = Input { Value = FuID { "Gaussian" }, }', f"SoftEdge = Input {{ Value = {_n(soft / w)}, }}" if soft > 0 else "",
                   'PaintMode = Input { Value = FuID { "Subtract" }, }' if s["hole"] else "", size,
                   'ClippingMode = Input { Value = FuID { "None" }, }', f'Level = Input {{ SourceOp = "{t}Level", Source = "Value", }}',
                   f'Polyline = Input {{ SourceOp = "{t}Polyline", Source = "Value", }}', "Polyline2 = Input { Value = Polyline { }, Disabled = true, }",
                   f'EffectMask = Input {{ SourceOp = "{prev}", Source = "Mask", }}' if prev else ""]
            tools.append("%s = PolylineMask { %sNameSet = true, Inputs = { %s }, ViewInfo = OperatorInfo { Pos = { %d, 0 } }, }" % (
                t, "" if s["on"] else "PassThrough = true, ", ", ".join(q for q in inp if q), x))
            tools.append(f"{t}Polyline = BezierSpline {{ SplineColor = {{ Red = 173, Green = 255, Blue = 47 }}, NameSet = true, KeyFrames = {{ {keys} }} }}")
            tools.append(f"{t}Level = BezierSpline {{ SplineColor = {{ Red = 255, Green = 128, Blue = 64 }}, NameSet = true, KeyFrames = {{ {level} }} }}")
            prev, x = t, x + 110
    a, b = c.d["coverage"][0][0], c.d["coverage"][-1][1]
    tools.append(f'{node} = Background {{ NameSet = true, Inputs = {{ EffectMask = Input {{ SourceOp = "{prev}", Source = "Mask", }}, '
                 f"GlobalIn = Input {{ Value = {a}, }}, GlobalOut = Input {{ Value = {b}, }}, Width = Input {{ Value = {w}, }}, Height = Input {{ Value = {h}, }}, "
                 "UseFrameFormatSettings = Input { Value = 0, }, TopLeftRed = Input { Value = 1, }, TopLeftGreen = Input { Value = 1, }, "
                 f"TopLeftBlue = Input {{ Value = 1, }} }}, ViewInfo = OperatorInfo {{ Pos = {{ {x}, 66 }} }}, }}")
    return "{\n\tTools = ordered() {\n\t\t" + ",\n\t\t".join(tools) + "\n\t}\n}\n", x // 110
