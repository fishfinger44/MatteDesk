# MatteDesk - Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
# The button "match edge to BG" of the MergeMatte Nuke group (user request 2026-12-21). engine/merge_matte_nk.py writes this
# file INTO the node, so the node needs nothing but Nuke. The same search as engine/merge_matte_auto.py ("auto wg tla"),
# measured with Nuke's own nodes: a copy of the group is computed on the two inputs scaled to 150 k px, the distance of its
# soft edge from a clean edge a * F + (1 - a) * BG is averaged by a CurveTool. The helper nodes live INSIDE the group (the
# user's node graph shows nothing, user request 2026-12-21) and are deleted at the end.
# Python 2.7 (Nuke 11) ... 3; ASCII only; one function (the code of a knob has no module globals to rely on).
def match_edge(node):
    import math
    import shutil
    import tempfile
    import nuke
    SEARCH = (("decon", (0.0, 0.25, 0.5, 0.75, 1.0)), ("decon_spread", (10.0, 20.0, 30.0, 50.0, 80.0)),
              ("darken", (0.0, 0.25, 0.5, 0.75, 1.0)), ("darken_width", (2.0, 4.0, 8.0, 14.0, 22.0)),
              ("match", (0.0, 0.25, 0.5, 0.75, 1.0)), ("match_exposure", (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0)))
    NEEDS = dict(decon_spread="decon", darken_width="darken", match_exposure="match")
    DEFAULTS = dict(decon=0.0, decon_spread=30.0, darken=0.0, darken_width=8.0, match=0.0, match_exposure=0.0)
    OTHER = ("choke", "soften", "match_saturation", "match_width", "wrap", "wrap_size", "flare", "flare_threshold",
             "flare_softness", "bleed", "bleed_size", "edge_blur")
    PX = ("choke", "soften", "decon_spread", "darken_width", "match_width", "wrap_size", "bleed_size", "edge_blur")
    MIN_GAIN, MAX_PX, SPREAD, PAD = 0.02, 150000.0, 30.0, 110
    if node.input(0) is None or node.input(1) is None:
        return nuke.message("MergeMatte: connect both inputs, BG and FG.")
    frame = nuke.frame()
    W, H = node.input(1).width(), node.input(1).height()
    parent = nuke.toNode(node.fullName().rpartition(".")[0]) or nuke.root()
    base = dict((k, float(node[k].value())) for k in tuple(DEFAULTS) + OTHER)
    tmp = tempfile.mkdtemp(prefix="mergematte_").replace("\\", "/")
    made, count = [], [0]
    task = nuke.ProgressTask("MergeMatte: match edge to BG")

    def make(cls, src, **knobs):
        n = getattr(nuke.nodes, cls)()
        made.append(n)
        for i, s in enumerate(src):
            n.setInput(i, s)
        for k, v in knobs.items():
            n[k].setValue(v)
        return n

    def bake(src, name):            # render once, so the graph above the node is not computed for every try
        w = make("Write", [src], file=tmp + "/" + name + ".exr", file_type="exr", raw=True, channels="rgba")
        w["datatype"].setValue("32 bit float")
        nuke.execute(w, int(frame), int(frame))
        return make("Read", [], file=tmp + "/" + name + ".exr", raw=True)

    def expr(src, r, g, b, a, two=False):
        return make("MergeExpression" if two else "Expression", src, expr0=r, expr1=g, expr2=b, expr3=a)

    def size(src, w, h):
        return make("Reformat", [src], type="to box", box_fixed=True, box_width=w, box_height=h, resize="distort")

    def average(src, w, h):         # mean of r, g, b, a over the picture
        c = make("CurveTool", [src], operation="Avg Intensities", channels="rgba")
        c["ROI"].setValue((0, 0, w, h))
        nuke.execute(c, int(frame), int(frame))
        out = [c["intensitydata"].getValueAt(int(frame), i) for i in range(4)]
        made.remove(c)
        nuke.delete(c)
        return out

    def view(src, gain):            # ACEScg -> display sRGB, one exposure for everything
        m = ((1.70505, -0.62179, -0.08326), (-0.13026, 1.14080, -0.01055), (-0.02400, -0.12897, 1.15297))
        lin = ["clamp((%f*r%+f*g%+f*b)*%.8g)" % (x[0], x[1], x[2], gain) for x in m]
        return expr([src], *(["%s<=0.0031308?12.92*%s:1.055*pow(%s,1/2.4)-0.055" % (x, x, x) for x in lin] + ["a"]))

    def run():
        # 1. both inputs of this frame, FG format
        fg, bg = [bake(make("Crop", [nuke.toNode(i)], box=(0, 0, W, H), reformat=True), n) for i, n in (("FG", "fg"), ("BG", "bg"))]
        # 2. the box around the soft edge (on a small picture)
        s = min(1.0, 1024.0 / max(W, H))
        w, h = max(1, int(round(W * s))), max(1, int(round(H * s)))
        band = expr([size(fg, w, h)], "a>0.05&&a<0.95", "a>=0.95", "0", "1")
        got = average(band, w, h)
        if got[0] * w * h < 0.5:
            raise ValueError("the FG alpha has no soft edge, there is nothing to match")
        if got[1] * w * h < 0.5:
            raise ValueError("the FG alpha has no solid inside, there is no object colour to compare with")
        side = []
        for value, full in (("x+1", w), ("%d-x" % w, w), ("y+1", h), ("%d-y" % h, h)):
            m = make("CurveTool", [expr([band], *(["r*(%s)" % value] * 3 + ["1"]))], operation="Max Luma Pixel")
            m["ROI"].setValue((0, 0, w, h))
            nuke.execute(m, int(frame), int(frame))
            side.append(max(m["maxlumapixvalue"].getValueAt(int(frame), i) for i in range(3)))
        x1, x0, y1, y0 = side[0] / s + PAD, W - side[1] / s - PAD, side[2] / s + PAD, H - side[3] / s - PAD
        x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(W, int(math.ceil(x1))), min(H, int(math.ceil(y1)))
        # 3. that box scaled to MAX_PX
        s = min(1.0, math.sqrt(MAX_PX / float((x1 - x0) * (y1 - y0))))
        w, h = max(1, int(round((x1 - x0) * s))), max(1, int(round((y1 - y0) * s)))
        fg, bg = [bake(size(make("Crop", [n], box=(x0, y0, x1, y1), reformat=True), w, h), nm) for n, nm in ((fg, "fgs"), (bg, "bgs"))]
        # 4. exposure of the measure: 95 % of the picture below 0.8
        lum = "(0.2126*%sr+0.7152*%sg+0.0722*%sb)"
        la, lb = lum % (("A",) * 3), lum % (("B",) * 3)
        lo, hi = -14.0, 10.0
        for _ in range(12):
            t = 2.0 ** ((lo + hi) / 2)
            v = average(expr([bg, fg], "Aa>=0.95&&%s>%.8g" % (la, t), "%s>%.8g" % (lb, t), "Aa>=0.95", "1", True), w, h)
            if (v[0] + v[1]) / (v[2] + 1.0) > 0.05:
                lo = (lo + hi) / 2
            else:
                hi = (lo + hi) / 2
        gain = 0.8 / 2.0 ** ((lo + hi) / 2)
        # 5. the clean edge: the inside colour spread outwards, over the BG; alpha = the edge band
        plate = view(make("Unpremult", [fg]), gain)
        solid = expr([plate], *(["a>=0.95?%s:0" % c for c in "rgb"] + ["a>=0.95"]))
        spread = make("Blur", [solid], channels="rgba", size=SPREAD * s, filter="gaussian")
        inside = expr([spread, plate], *(["Ba>0.001?B%s/Ba:A%s" % (c, c) for c in "rgb"] + ["Aa"]), two=True)

        def clean(k):
            f = inside
            if k["choke"] or k["soften"]:
                f = make("FilterErode", [f], channels="alpha", filter="gaussian", size=k["choke"] * s)
                f = make("Blur", [f], channels="alpha", filter="gaussian", size=k["soften"] * s)
            c = expr([view(bg, gain), f], *(["A%s*Aa+B%s*(1-Aa)" % (c, c) for c in "rgb"] + ["0"]), two=True)
            return expr([c, plate], "Br", "Bg", "Bb", "Aa>0.05&&Aa<0.95", two=True)

        # 6. the copy of this group on the small inputs
        old = set(n.fullName() for n in nuke.allNodes())
        nuke.nodePaste(tmp + "/group.nk")
        copy = [n for n in nuke.allNodes() if n.fullName() not in old][0]
        made.append(copy)
        copy.setSelected(False)
        copy.setInput(0, bg)
        copy.setInput(1, fg)
        for k in tuple(base) + ("mix", "bypass"):
            copy[k].clearAnimated()
            copy[k].setExpression("0")
            copy[k].clearAnimated()
        copy["mix"].setValue(1)
        copy["bypass"].setValue(False)
        shown = view(copy, gain)
        neutral = dict(DEFAULTS, **dict((k, 0.0) for k in OTHER))
        ideals = [bake(clean(k), nm) for k, nm in ((neutral, "ideal0"), (base, "ideal"))]
        diff = [expr([i, shown], *(["fabs(A%s-B%s)*Ba" % (c, c) for c in "rgb"] + ["Ba"]), two=True) for i in ideals]

        def measure(k, which=1):
            for n, v in k.items():
                copy[n].setValue(v * s if n in PX else v)
            v = average(diff[which], w, h)
            count[0] += 1
            task.setProgress(min(99, int(count[0] * 100 / 46.0)))
            if task.isCancelled():
                raise KeyboardInterrupt
            return round(100.0 * (v[0] + v[1] + v[2]) / 3 / max(v[3], 1e-9), 2)

        log = "log_curve" if "log_curve" in copy.knobs() else "log"      # groups made before 2026-11-03 have the bool `log`
        curve = copy[log].getValue()
        copy[log].setValue(0)
        before = measure(dict(neutral, match_saturation=1.0), 0)
        copy[log].setValue(int(curve))
        # 7. one knob after another, two passes at most (as engine/merge_matte_auto.py)
        cur = dict(base, decon=0.0, darken=0.0, match=0.0, match_exposure=0.0)
        best = measure(cur)
        for _ in range(2):
            changed = False
            for k, values in SEARCH:
                if k in NEEDS and cur[NEEDS[k]] == 0:
                    continue
                r, v = min((measure(dict(cur, **dict([(k, v)]))), v) for v in values if v != cur[k])
                if r < best - (0.0 if v == DEFAULTS[k] else MIN_GAIN) or (v == DEFAULTS[k] and r <= best):
                    cur[k], best, changed = v, r, True
            if not changed:
                break
        return before, best, cur

    undo, result, error = nuke.Undo(), None, None
    undo.disable()                  # the helper nodes do not belong to the undo history
    inside_group = False
    try:
        parent.begin()              # the copy is taken before any helper node exists in the group
        try:
            selected = nuke.selectedNodes()
            for n in selected:
                n.setSelected(False)
            node.setSelected(True)
            nuke.nodeCopy(tmp + "/group.nk")
            node.setSelected(False)
            for n in selected:
                n.setSelected(True)
        finally:
            parent.end()
        node.begin()
        inside_group = True
        for n in nuke.selectedNodes():
            n.setSelected(False)
        result = run()
    except KeyboardInterrupt:
        pass
    except Exception as e:
        error = str(e)
    finally:
        for n in reversed(made):
            nuke.delete(n)
        if inside_group:
            node.end()
        undo.enable()
        shutil.rmtree(tmp, ignore_errors=True)
        task = None                 # closes the progress window; no `del`: a SyntaxError in Python 2.7 (used in measure)
    if error:
        return nuke.message("MergeMatte: " + error)
    if result is None:              # cancelled
        return
    before, after, best = result
    undo.begin("MergeMatte: match edge to BG")
    try:
        kept = [k for k, _ in SEARCH if node[k].hasExpression()]     # a knob driven by an expression is left alone
        for k, _ in SEARCH:
            if k not in kept:
                node[k].setValue(best[k])
        node["auto_info"].setValue("F%d: background left in the edge %.1f %% -> %.1f %%" % (frame, before, after)
                                   + (" (expression kept: %s)" % ", ".join(kept) if kept else ""))
    finally:
        undo.end()
