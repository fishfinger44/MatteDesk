# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""engine/roto_nuke.py - the curves of stage Roto (engine/roto.py) as a Nuke Roto node (user decisions 2026-12-26 / 27: shapes
are corrected in MatteDesk, the program gets the finished result - with the key frames where MatteDesk has them).

One layer per shape, in the order of our list (a hole cuts what is under it), every point with its tangents, the corrections
already inside. The layer's own transform is free. A shape switched off comes along hidden.

Keys, two ways:
  every=False  the curve of a point has ONLY the user's key frames, as real positions, and the motion between them stands in the
               node's own hidden knobs: `curve + this.<knob>`, where the knob holds what the plain passage from key to key is
               short of - nothing at a key itself, so a key is where its point is. A key moved in Nuke acts up to the next key on
               either side and nowhere else (key type 16 = flat tangents: the passage is the same smooth step at any value).
               After a point is dropped the node counts the hidden motion again by itself (`CODE`, knobChanged), so a new key
               stays where the point was dropped and a deleted key takes its correction along, as in MatteDesk. The button does
               the same by hand and also writes a key without a correction.
  every=True   a key in every frame, no expressions, no button.

Soft edge: our edge is a Gaussian centred on the curve. What all points share is a Blur behind the Roto (its sigma = size / 2.36,
measured in Nuke 11.1v3); a point softer than that gets a feather, and since a Roto feather runs outwards only, its curve is drawn
half of the feather further in."""
from __future__ import annotations

import json
import re
import unicodedata
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from engine import roto_fit as F
from engine.band_export import HOLE_BM, _f, _q
from engine.ft_nuke import LAYER_ATTRS
from engine.roto import Curves, widths
from engine.roto_parts import LABEL as PART_LABEL

BLUR_SIZE = 2.36 / 2.5           # our softness (sigma = softness / 2.5, roto_fit.raster) -> size of a Nuke Blur
FEATHER_FROM = 2.0               # px: a narrower feather is not worth its own line
FLAT = 16                        # Nuke's key type with flat tangents (rendered in 11.1v3, 2026-12-27)


def ascii_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.replace("ł", "l").replace("Ł", "L")).encode("ascii", "ignore").decode()
    return re.sub(r"\W+", "_", s).strip("_") or "x"


def names(shapes: List[Dict[str, Any]]) -> Dict[str, str]:
    """{shape id: layer name}: the user's name, the body part or ksztalt_1 / otwor_2 with the number of the list, never twice
    the same."""
    out: Dict[str, str] = {}
    for s in shapes:
        n = ascii_name(s["name"] or PART_LABEL.get(s.get("part") or "", "")) if s["name"] or s.get("part") else \
            f"{'otwor' if s['hole'] else 'ksztalt'}_{int(s['id'][1:])}"
        out[s["id"]] = n if n not in out.values() else f"{n}_{s['id']}"
    return out


def runs(c: Curves, s: Dict[str, Any]) -> List[Tuple[int, np.ndarray]]:
    """[(first frame, (T, P, 3, 2))]: the shape with its corrections; a gap in its life starts another curve."""
    out: List[Tuple[int, List[np.ndarray]]] = []
    was = None
    for f in range(int(s["first"]), int(s["last"]) + 1):
        th = c.at(s["id"], f)
        if th is None:
            continue
        if was != f - 1 or not out:
            out.append((f, []))
        out[-1][1].append(th)
        was = f
    return [(f, np.array(t)) for f, t in out]


def shared_soft(shapes: Sequence[Dict[str, Any]]) -> float:
    """The softness every point has: the smallest one of the largest shape."""
    return float(widths(max(shapes, key=lambda s: s["area"])).min()) if shapes else 0.0


def ramp(s: Dict[str, Any], shared: float) -> np.ndarray:
    """(P,) width (px) of the straight ramp that makes `shared` as soft as the shape's points (sigmas add up squared)."""
    w = np.sqrt(12.0 * np.maximum(0.0, widths(s) ** 2 - shared ** 2)) / F.SOFT_K
    return np.where(w < FEATHER_FROM, 0.0, w)


def outward(th: np.ndarray) -> np.ndarray:
    """(T, P, 2): unit normals of the points, away from the inside."""
    a, b = th[:, :, 0] - th[:, :, 1], th[:, :, 2] - th[:, :, 0]
    u = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)       # noqa: E731
    d = u(u(a) + u(b))
    n = np.stack([d[..., 1], -d[..., 0]], -1)
    p = F.draw(th[len(th) // 2])
    area = np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(np.roll(p[:, 0], -1), p[:, 1])
    return n if area > 0 else -n


def key_frames(c: Curves, s: Dict[str, Any], first: int, last: int) -> List[int]:
    """The shape's key frames as MatteDesk has them, with the two frames where the corrections have faded out."""
    x = sorted({c.P.of(int(f)) for f in s["keys"]})
    own = {f for f in map(int, s["keys"]) if first <= f <= last}
    r = int(c.d["reach"])
    if x and r > 0:
        by = {c.P.of(f): f for f in range(last, first - 1, -1)}
        own |= {by[i] for i in (x[0] - r, x[-1] + r) if i in by}
    return sorted(own) or [first]


def passage(keys: Sequence[int], v: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Values at the frames `t` between keys with flat tangents (v (K, ...)), as Nuke goes."""
    k = np.asarray(keys, np.float64)
    if len(k) == 1:
        return np.repeat(v, len(t), 0)
    i = np.clip(np.searchsorted(k, t, "right") - 1, 0, len(k) - 2)
    u = np.clip((t - k[i]) / (k[i + 1] - k[i]), 0, 1)
    u = (u * u * (3 - 2 * u)).reshape((-1,) + (1,) * (v.ndim - 1))
    return v[i] * (1 - u) + v[i + 1] * u


class _Writer:
    """Numbers of one curve group -> its text; in the sparse way the hidden motion goes to `knobs`."""

    def __init__(self, first: int, prefix: str = "", keys: Sequence[int] = ()):
        self.first, self.prefix, self.keys = first, prefix, list(keys)
        self.knobs: List[Tuple[str, str]] = []
        self.at_keys: Dict[str, List[float]] = {}

    def pair(self, v: np.ndarray, tag: str, base: np.ndarray) -> str:
        """v (T, 2) -> `{x} {y}` of one point or tangent; base = the same without the corrections (its values at the keys go
        along, so the node knows what a key corrected)."""
        if not self.prefix:
            if len(v) == 1:
                return "{%s %s}" % (_f(v[0, 0]), _f(v[0, 1]))
            return "{{%s} {%s}}" % tuple(" ".join("{%d %s}" % (self.first + i, _f(x)) for i, x in enumerate(v[:, k])) for k in (0, 1))
        v = np.round(v, 2)
        kv = v[[k - self.first for k in self.keys]]
        rest = v - passage(self.keys, kv, np.arange(self.first, self.first + len(v)))
        out = []
        for a, x in enumerate("xy"):
            nm = f"{self.prefix}{tag}{x}"
            self.knobs.append((nm, "{{curve x%d %s}}" % (self.first, " ".join(_f(r) for r in rest[:, a]))))
            self.at_keys[f"{tag}{x}"] = [round(float(base[k - self.first, a]), 2) for k in self.keys]
            out.append('{"=curve\\ +\\ this.%s" {%s}}' % (nm, " ".join("{%d %s 0 1 0 1 %d}" % (k, _f(q), FLAT) for k, q in zip(self.keys, kv[:, a]))))
        return "{%s %s}" % tuple(out)


def _lines(th: np.ndarray, h: int, feather: np.ndarray) -> Dict[str, np.ndarray]:
    """{tag: (T, 2)} of every point: l / r = tangents, c = the point, f = its feather, in Nuke's coordinates."""
    n = outward(th) if feather.any() else np.zeros(th.shape[:2] + (2,))
    p0 = th[:, :, 0] - n * feather[None, :, None] / 2
    out = {}
    for j in range(th.shape[1]):
        p, i, o = th[:, j, 0], th[:, j, 1], th[:, j, 2]
        out[f"{j}l"], out[f"{j}r"] = (i - p) * [1, -1.0], (o - p) * [1, -1.0]
        out[f"{j}c"] = np.stack([p0[:, j, 0] + 0.5, h - p0[:, j, 1] - 0.5], 1)
        if feather[j]:
            out[f"{j}f"] = n[:, j] * [1, -1.0] * feather[j]
    return out


def _curvegroup(name: str, w: _Writer, th: np.ndarray, base: np.ndarray, h: int, attrs: List[str], feather: np.ndarray) -> str:
    v, b = _lines(th, h, feather), _lines(base, h, feather)
    cps, fe = [], []                                      # the feather line has the same tangents, else it cuts every arc
    for j in range(th.shape[1]):
        l, r = (w.pair(v[t], t, b[t]) for t in (f"{j}l", f"{j}r"))
        cps += [l, w.pair(v[f"{j}c"], f"{j}c", b[f"{j}c"]), r]
        fe += [l, w.pair(v[f"{j}f"], f"{j}f", b[f"{j}f"]) if feather[j] else "{}", r]
    a = attrs + [f"ltn {w.first}", f"ltm {w.first + len(th) - 1}", "ltt 4", "str 1"]      # 4 = a range of frames
    return "{curvegroup %s 512 bezier {{cc {f 8192} {p %s}} {cc {f 8192} {p %s}}} {tx 0 0} {a %s}}" % (
        name, " ".join(cps), " ".join(fe), " ".join(a))


# Python 2.7 and 3, in the node. The matte's own motion at frame t = passage(its values at the keys) + the hidden knob, so it can be
# had back whatever the keys; the keys the user left (dropped points included) become the shape's keys on that motion.
# md_auto runs on every change of the curves: it waits for the mouse button, then does only the shapes whose keys changed.
CODE = r'''
import json, nuke
def md_shapes(n):
    D = json.loads(n['md_dane'].value())
    def walk(e):
        for x in e:
            if x.__class__.__name__ == 'Layer':
                for y in walk(x): yield y
            elif getattr(x, 'name', '') in D: yield x
    return D, list(walk(n['curves'].rootLayer))
def md_curves(s, d):
    out = []; same = len(s) == 1 + max(int(t[:-2]) for t in d['at'])
    for j in range(len(s)):
        q = s[j]
        for tag, pts in (('c', (q.center,)), ('l', (q.leftTangent, q.featherLeftTangent)), ('r', (q.rightTangent, q.featherRightTangent)), ('f', (q.featherCenter,))):
            for k, x in enumerate('xy'):
                cv = [p.getPositionAnimCurve(k) for p in pts]
                t = '%d%s%s' % (j, tag, x) if same else str(cv[0].expressionString).split('this.' + d['p'])[-1]
                if t in d['at']: out.append((t, cv))
    return out
def md_times(c, a, b):
    return dict((int(round(c.getKey(i).time)), c.getKey(i)) for i in range(c.getNumberOfKeys()) if a <= int(round(c.getKey(i).time)) <= b)
def md_go(ks, vs, t):
    if t <= ks[0]: return vs[0]
    for i in range(1, len(ks)):
        if t <= ks[i]:
            u = float(t - ks[i - 1]) / (ks[i] - ks[i - 1]); u = u * u * (3 - 2 * u)
            return vs[i - 1] * (1 - u) + vs[i] * u
    return vs[-1]
def md_key(n, frame=None, names=None):
    nuke.Undo.disable()              # not a step of its own: undo gives the curves back and md_auto counts from them
    try: return md_count(n, frame, names)
    finally: nuke.Undo.enable()
def md_count(n, frame, names):
    D, every = md_shapes(n); some = [s for s in every if names and s.name in names] or every
    for s in some:
        d = D[s.name]; a, b = d['life']; known = d['keys']; T = range(a, b + 1)
        C = [(t, cv, dict((f, k.value) for f, k in md_times(cv[0], a, b).items())) for t, cv in md_curves(s, d)]
        have = set(f for _, _, h in C for f in h)
        keys = sorted(have | (set([frame]) if frame is not None and a <= frame <= b else set())) or [a]
        for t, cv, h in C:
            kn = n[str(d['p'] + t)]; an = kn.animation(0); old = d['at'][t]; hid = dict((f, an.evaluate(f)) for f in T)
            base = dict((f, md_go(known, old, f) + hid[f]) for f in T)
            mine = [f for f in known if f in h]; vals = [h[f] for f in mine]
            new = [h[f] if f in h else (md_go(mine, vals, f) + hid[f] if mine else base[f]) for f in keys]
            at = [base[f] for f in keys]
            kn.fromScript('{curve x%d %s}' % (a, ' '.join('%.3f' % (base[f] - md_go(keys, at, f)) for f in T)))
            for c in cv:
                c.removeAllKeys()
                for f, v in zip(keys, new): c.addKey(f, v)
                for i in range(c.getNumberOfKeys()):          # addKey leaves slopes and handles of its own
                    k = c.getKey(i); k.interpolationType = 16; k.lslope = k.rslope = 0; k.la = k.ra = 1
                c.expressionString = str('curve + this.' + d['p'] + t); c.useExpression = True
            d['at'][t] = [round(v, 3) for v in at]
        d['keys'] = keys
    n['md_dane'].setValue(json.dumps(D)); n['curves'].changed()
    return sorted(s.name for s in some)
def md_changed(n):
    D, every = md_shapes(n); out = []
    for s in every:
        d = D[s.name]
        for t, cv in md_curves(s, d):
            ks = [md_times(c, *d['life']) for c in cv]
            if any(sorted(k) != d['keys'] or any(x.interpolationType != 16 or x.lslope or x.rslope or x.la != 1 or x.ra != 1 for x in k.values()) for k in ks):
                out.append(s.name); break
    return out
def md_auto(n):
    st = nuke.__dict__.setdefault('md_roto', {}); me = n.fullName()
    if st.get(me): return
    try:
        try: from PySide2 import QtCore, QtWidgets as W
        except ImportError: from PySide6 import QtCore, QtWidgets as W
        if W.QApplication.instance() is None: return
    except ImportError: return
    st[me] = 1
    def go():
        if W.QApplication.mouseButtons() != QtCore.Qt.NoButton: return QtCore.QTimer.singleShot(50, go)
        try:
            m = nuke.toNode(me); some = md_changed(m) if m else []
            if some: md_key(m, None, some)
        finally: st[me] = 0
    QtCore.QTimer.singleShot(50, go)
'''.strip()
RUN = "n = nuke.thisNode(); ns = {}; exec(n['md_kod'].value(), ns); "
PRESS = RUN + "ns['md_key'](n, int(nuke.frame()), [e.name for e in n['curves'].getSelected()])"
CHECK = RUN + "ns['md_auto'](n)"                         # updateUI (next frame, ...): a change Nuke did not report, e.g. an undo
AUTO = "if nuke.thisKnob().name() == 'curves': " + CHECK
HINT = ("Klucze = te same klatki co w MatteDesku. Przesun punkt w dowolnej klatce: klucz wstawi sie sam,\\n"
        "a poprawka dziala do sasiednich kluczy. Skasowany klucz = kształt wraca do maski.\\n"
        "Przycisk: klucz bez poprawki w tej klatce (zaznaczone kształty) i ponowne przeliczenie.").replace("ł", "l")


def _py(code: str) -> str:
    return '"%s"' % json.dumps(code)[1:-1].replace("[", "\\[").replace("$", "\\$")


def nk_text(c: Curves, node: str, label: str, every: bool = True) -> Tuple[str, Dict[str, int]]:
    """(clipboard / .nk text, {shapes, curves, keys}): Roto + Blur."""
    w, h = c.d["size"]
    shapes = c.d["shapes"]
    nm = names(shapes)
    shared = shared_soft(shapes)
    layers, n, knobs, data, n_keys = [], 0, [], {}, 0
    for s in reversed(shapes):                            # Nuke: the first one of the list lies on top
        attrs = [f"bm {HOLE_BM}"] if s["hole"] else []
        parts, cg = runs(c, s), []
        for i, (f, th) in enumerate(parts):
            keys = [] if every else key_frames(c, s, f, f + len(th) - 1)
            wr = _Writer(f, "" if every else f"m{n}_", keys)
            name = nm[s["id"]] + ("_krzywa" if len(parts) == 1 else f"_krzywa_{i + 1}")
            cg.append(_curvegroup(name, wr, th, np.array([c.rest(s["id"], q) for q in range(f, f + len(th))]), h, attrs, ramp(s, shared)))
            knobs += wr.knobs
            n_keys += len(keys) or len(th)
            data[name] = {"p": wr.prefix, "life": [f, f + len(th) - 1], "keys": keys, "at": wr.at_keys}
            n += 1
        if cg:
            layers.append("{layer %s {f 0} {t %s %s} {a %s%s} %s}" % (nm[s["id"]], _f(w / 2), _f(h / 2), LAYER_ATTRS,
                                                                     "" if s["on"] else " vis 0", " ".join(cg)))
    curves = "{{{v x3f99999a} {f 0} {n {layer Root {f 0} {t %s %s} {a %s} %s}}}}" % (_f(w / 2), _f(h / 2), LAYER_ATTRS, " ".join(layers))
    fmt = f'"{w} {h} 0 0 {w} {h} 1 MatteDesk_{w}x{h}"'
    lines = ["set cut_paste_input [stack 0]", "version 11.1 v3", "Roto {", " inputs 0", f" format {fmt}", " output alpha",
             f" curves {curves}", f" name {node}", f" label {_q(label)}"]
    if not every:
        lines += [" knobChanged %s" % _py(AUTO), " updateUI %s" % _py(CHECK), " addUserKnob {20 MatteDesk}", ' addUserKnob {26 md_opis l "" T "%s"}' % HINT,
                  ' addUserKnob {22 md_klucz l "Klucz w tej klatce / przelicz" T %s +STARTLINE}' % _py(PRESS),
                  ' addUserKnob {22 md_kod l "" T %s +INVISIBLE}' % _py(CODE),
                  ' addUserKnob {1 md_dane l "" +INVISIBLE}', " md_dane %s" % json.dumps(json.dumps(data, separators=(",", ":"))).replace("[", "\\[")]
        for k, v in knobs:
            lines += [" addUserKnob {7 %s +INVISIBLE}" % k, f" {k} {v}"]
    lines.append("}")
    if shared > 0:
        lines += ["Blur {", " channels alpha", f" size {_f(shared * BLUR_SIZE)}", f" name {node}_miekkosc", "}"]
    return "\n".join(lines) + "\n", {"shapes": len(layers), "curves": n, "keys": n_keys}
