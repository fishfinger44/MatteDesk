# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""engine/plate_chain.py - the repair chain of a plate (UI v4, docs/PLAN_UI_PROSTY.md section 2).

One chain per plate, in this order (matte system rule: repair once, then the repaired plate everywhere):
    QA (frame check) -> `_fix` written after the user's decisions -> deflicker / denoise -> align (cleanplate only,
    measured on the repaired plate) / camera 2D (beauty) / depth (DepthCrafter, only when no ready map).
QA flags need the user's decision per frame: the chain STOPS at "czeka na decyzje QA" and never guesses.
Backlit is never aligned (same motion-control pass as beauty, 1:1 – user decisions 2026-11-03 / 2026-11-10).
The alignment is only MEASURED here; writing `<plate>_align` stays the user's decision in the „Plate'y” view.

Pure logic (no I/O): `status` turns the plate's options + facts (from /api/project/stages and project.json) into the
step list; `run_plate` executes the runnable steps through a callback. The routes are in api/plate_chain.py.
"""
from __future__ import annotations

from typing import Any, Awaitable, Callable, Dict, List, Optional

KINDS = ("beauty", "cleanplate", "backlit", "depth")

# options of each plate (project.json `plate_repair.<plate>`). The beauty's denoise is NOT here: it is the
# plate-to-mask denoise of the project (`mask_plate_denoise`, SPEC 4b – the models get it, RGB stays the original).
DEFAULTS: Dict[str, Dict[str, bool]] = {
    "beauty": {"qa": True, "proxy": True, "deflicker": False, "camera": False},
    "cleanplate": {"qa": True, "denoise": False, "deflicker": False, "align": True},
    "backlit": {"qa": True, "denoise": False, "deflicker": False},
    "depth": {"compute": False},
}
# a NEW project starts with the frame check (QA) off on every plate (user decision 2026-12-08) – written into its
# project.json once at creation, so projects opened before keep the DEFAULTS above
NEW_PROJECT: Dict[str, Dict[str, bool]] = {k: {"qa": False} for k, v in DEFAULTS.items() if "qa" in v}

LABELS = {"qa": "Kontrola klatek", "fix": "Naprawa (_fix)", "proxy": "Proxy 1920 px", "clean": "Deflicker / odszumianie", "align": "Wyrównanie do beauty",
          "camera": "Kamera 2D", "depth": "Głębia (DepthCrafter)"}

# step states: off (not chosen) · todo (will run) · wait (user's decision needed – the chain stops) · blocked (missing
# model) · review (done, the result waits for the user's look – does not stop the chain) · done
PASS = ("done", "off", "review")


class ChainError(RuntimeError):
    """A step that cannot run (or ran without effect) – the chain of this plate stops with this message."""


def options(kind: str, saved: Optional[Dict[str, Any]] = None) -> Dict[str, bool]:
    """The plate's options: defaults + the saved ones (unknown keys dropped)."""
    base = dict(DEFAULTS.get(kind, {}))
    for k, v in (saved or {}).items():
        if k in base:
            base[k] = bool(v)
    return base


def clean_mode(kind: str, opts: Dict[str, bool]) -> Optional[Dict[str, Any]]:
    """The deflicker / denoise run of the chain (None = no cleaning step). Deflicker alone = gain maps + Nuke Group (the
    beauty's gain maps feed the plate to mask, SPEC 4b); denoise rebuilds pixels -> full EXR next to the original
    (`<plate>_clean`, written only after the user's confirmation)."""
    defl = bool(opts.get("deflicker"))
    dn = bool(opts.get("denoise")) and kind in ("cleanplate", "backlit")
    if not (defl or dn):
        return None
    return {"enable_stage1": defl, "enable_stage2": defl, "enable_stage4": defl, "enable_denoise": dn,
            "export_mode": "exr_deflicker_dn" if dn else "nuke_group", "writes_exr": dn}


def _step(sid: str, state: str, note: str = "") -> Dict[str, Any]:
    return {"id": sid, "label": LABELS[sid], "state": state, "note": note}


def status(kind: str, opts: Dict[str, bool], facts: Dict[str, Any]) -> Dict[str, Any]:
    """Steps of plate `kind` with their states + the chain state.

    facts: present (plate set in the project), qa (gate of engine.plate_qa.gate_state: state, undecided, ...),
    flagged (number of flagged frames of the report), proxy_done / proxy_note (beauty), clean {done, stale}, align {measured, stale, needs_correction,
    applied}, camera_done, depth_done, depth_given, depth_missing (why the model is missing, "" = installed)."""
    steps: List[Dict[str, Any]] = []
    if kind == "depth":
        if facts.get("depth_given"):
            steps.append(_step("depth", "done", "gotowa mapa głębi"))
        elif not opts.get("compute"):
            steps.append(_step("depth", "off"))
        elif facts.get("depth_done"):
            steps.append(_step("depth", "done", "policzona"))
        elif facts.get("depth_missing"):
            steps.append(_step("depth", "blocked", facts["depth_missing"]))
        else:
            steps.append(_step("depth", "todo"))
        return _overall(steps, present=True)

    present = bool(facts.get("present"))
    if opts.get("qa"):
        g = facts.get("qa") or {"state": "none"}
        st = g.get("state", "none")
        nfl = int(facts.get("flagged") or 0)
        if st in ("none", "other"):
            steps.append(_step("qa", "todo", "plik plate'u zmieniony – sprawdzić ponownie" if st == "other" else ""))
            steps.append(_step("fix", "todo"))
        else:
            steps.append(_step("qa", "done", f"oflagowane: {nfl}" if nfl else "bez uszkodzeń"))
            if st == "undecided":
                steps.append(_step("fix", "wait", f"czeka na decyzje QA ({len(g.get('undecided') or [])} kl.)"))
            elif st == "pending":
                steps.append(_step("fix", "todo", "decyzje gotowe – zapis _fix"))
            elif st == "fixed":
                steps.append(_step("fix", "done", "plate naprawiony (_fix)"))
            elif st == "kept":
                steps.append(_step("fix", "done", "flagi zostawione świadomie"))
            else:
                steps.append(_step("fix", "done", "nic do naprawy"))
    else:
        steps.append(_step("qa", "off"))
    if kind == "beauty":   # proxies after the repair (a `_fix` re-renders the changed frames' proxies anyway)
        steps.append(_step("proxy", ("done" if facts.get("proxy_done") else "todo") if opts.get("proxy") else "off",
                           facts.get("proxy_note") or ""))
    if clean_mode(kind, opts):
        c = facts.get("clean") or {}
        steps.append(_step("clean", "done" if c.get("done") and not c.get("stale") else "todo",
                           "plate zmieniony po czyszczeniu – ponownie" if c.get("stale") else ""))
    else:
        steps.append(_step("clean", "off"))
    if kind == "cleanplate":
        a = facts.get("align") or {}
        if not opts.get("align"):
            steps.append(_step("align", "off"))
        elif a.get("measured") and not a.get("stale"):
            if a.get("applied"):
                steps.append(_step("align", "done", "zapisany _align"))
            elif a.get("needs_correction"):
                steps.append(_step("align", "review", "zmierzone – przesunięty: przejrzyj i zapisz _align"))
            else:
                steps.append(_step("align", "done", "zgodny z beauty"))
        else:
            steps.append(_step("align", "todo", "zmierz ponownie" if a.get("stale") else ""))
    if kind == "beauty":
        steps.append(_step("camera", ("done" if facts.get("camera_done") else "todo") if opts.get("camera") else "off"))
    return _overall(steps, present=present)


def _overall(steps: List[Dict[str, Any]], present: bool) -> Dict[str, Any]:
    states = [s["state"] for s in steps]
    if not present:
        state = "absent"
    elif "wait" in states:
        state = "waiting"
    elif "todo" in states:
        state = "todo"
    elif "blocked" in states:
        state = "blocked"
    elif "review" in states:
        state = "review"
    elif all(s == "off" for s in states):
        state = "off"
    else:
        state = "done"
    nxt = None
    if present:
        for s in steps:
            if s["state"] in PASS:
                continue
            if s["state"] == "todo":
                nxt = s["id"]
            break
    return {"steps": steps, "state": state, "next": nxt}


async def run_plate(get_status: Callable[[], Dict[str, Any]], do_step: Callable[[str], Awaitable[None]],
                    check: Callable[[], None] = lambda: None, max_steps: int = 8) -> Dict[str, Any]:
    """Run the plate's runnable steps in order until it is done or stops (QA decisions, missing model, review).
    `do_step(id)` runs one step (async, raises on failure); `check()` = the job's cancel point („Przerwij”).
    A step still next after running = ChainError (never loop on a step that does nothing). The failing step's id is in
    `ChainError.step` / the `step` attribute set on any exception raised by do_step."""
    ran: List[str] = []
    for _ in range(max_steps):
        st = get_status()
        nxt = st.get("next")
        if not nxt:
            return {"ran": ran, "state": st["state"], "status": st}
        check()
        try:
            await do_step(nxt)
        except Exception as e:
            try:
                e.step = nxt   # type: ignore[attr-defined]
            except AttributeError:
                pass
            raise
        ran.append(nxt)
        if get_status().get("next") == nxt:
            err = ChainError(f"{LABELS.get(nxt, nxt)}: krok nic nie zmienił")
            err.step = nxt   # type: ignore[attr-defined]
            raise err
    st = get_status()
    return {"ran": ran, "state": st["state"], "status": st}
