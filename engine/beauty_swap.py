# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""engine/beauty_swap.py - replacing the beauty plate of an open project with another clip (user decision 2026-12-08).

Every object is cut from the beauty, so a different beauty clip makes all of them meaningless: its keys, masks and
results are for other pixels (and often another length / resolution). Replacing it therefore:

- deletes every object and group (`objects/*` – keys, cores, stage results, Final Touch) for good, through
  `engine.deletion` (the UI shows the list and the size first; exports in the export folder stay),
- deletes what was computed from the old beauty only: its proxies (`proxy/beauty`) and its frame check
  (`plate_qa/beauty.json`, the QA decisions / `_fix` record),
- sets the new beauty in project.json (`plates_added.beauty` – the shot manifest is never written) together with the
  clip's frame range / size (`shot_override`, applied by `ShotProject.effective_manifest`), and drops the work area,
  so the timeline follows the new clip.

  is_swap(proj, raw, work_dir) -> bool       is `raw` another clip than the current beauty (its _fix / source included)?
  plan(proj) -> dict                          what would be deleted: objects (name, keys, bytes), extra paths, total
  apply(proj, pattern, info) -> dict          do it; returns {deleted: [...], freed_bytes}
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from engine import deletion
from engine.ingest import MediaInspector, is_video_file

OVERRIDE_KEYS = ("first", "last", "plate_w", "plate_h", "fps", "source_type", "bit_depth")


def _norm(p: Optional[str]) -> str:
    return str(p or "").replace("\\", "/").strip().rstrip("/").lower()


def video_pattern(path: str, work_dir) -> str:
    """The sequence `engine.ingest.video_to_sequence` decodes a video plate into (without decoding it)."""
    stem = Path(str(path)).stem
    return str(Path(work_dir) / "source" / stem / f"{stem}_####.png").replace("\\", "/")


def resolved(raw: str, work_dir) -> str:
    raw = (raw or "").strip()
    if is_video_file(raw):
        return video_pattern(raw, work_dir)
    return MediaInspector.resolve_sequence_pattern(raw).get("pattern", raw)


def current_patterns(proj) -> List[str]:
    """Every spelling of the current beauty: the manifest's, the effective one (e.g. the QA `_fix`), the fix source."""
    return [_norm(p) for p in _current_raw(proj)]


def _current_raw(proj) -> List[str]:
    # after a swap (shot_override) the manifest's clip is another clip too – going back to it is a swap again
    raw = None if proj.data.get("shot_override") else (proj.manifest.get("plates") or {}).get("beauty")
    out = [raw, proj.effective_manifest().get("plates", {}).get("beauty")]
    fx = (proj.data.get("plate_fix") or {}).get("beauty") or {}
    out += [fx.get("source"), fx.get("pattern")]
    return [str(p) for p in out if p]


def range_mismatch(proj, pattern: str) -> bool:
    """The clip on disk has another frame count / size than the project's range - a beauty replaced before the swap
    existed (2026-12-08, Krzysztof: plates_added.beauty = a 2676-frame clip, timeline still 1-32 of the old one)."""
    info = MediaInspector.resolve_sequence_pattern(pattern) or {}
    m = proj.effective_manifest()
    n = int(info.get("frame_count") or 0)
    if not n:
        return False   # not decoded / missing: nothing to compare
    want = int(m.get("last", 0)) - int(m.get("first", 0)) + 1
    if n != want:
        return True
    w, h = info.get("width"), info.get("height")
    return bool(w and h and m.get("plate_w") and (int(w), int(h)) != (int(m["plate_w"]), int(m.get("plate_h") or 0)))


def is_swap(proj, raw: str, work_dir) -> bool:
    if not (raw or "").strip():
        return False
    cur = current_patterns(proj)
    if not cur:
        return False
    pat = resolved(raw, work_dir)
    if _norm(pat) not in cur and _norm(raw) not in cur:
        return not is_relink(proj, pat)
    return range_mismatch(proj, pat)


def _gone(p: str) -> bool:
    if "#" not in p and "%0" not in p:
        return not Path(p).exists()
    return not MediaInspector.resolve_sequence_pattern(p).get("frame_count")


def is_relink(proj, pattern: str) -> bool:
    """The same clip at a new path (project moved from another machine): the current beauty is gone from disk and
    the new one has the same file name, frame range and size. Not a swap - objects stay."""
    cur = _current_raw(proj)
    if not cur or not all(_gone(p) for p in cur):
        return False
    if Path(_norm(pattern)).name not in {Path(_norm(p)).name for p in cur}:
        return False
    info = MediaInspector.resolve_sequence_pattern(pattern) or {}
    return bool(info.get("frame_count")) and not range_mismatch(proj, pattern)


def _objects_dir(proj) -> Path:
    return Path(proj.work_dir) / "objects"


def _extra_paths(proj) -> List[Path]:
    w = Path(proj.work_dir)
    return [w / "proxy" / "beauty", w / "plate_qa" / "beauty.json"]


def plan(proj) -> Dict[str, Any]:
    objs = []
    od = _objects_dir(proj)
    if od.is_dir():
        for d in sorted(x for x in od.iterdir() if x.is_dir()):
            keys = d / "keys"
            nk = len(list(keys.glob("k_*.json"))) if keys.is_dir() else 0
            objs.append({"name": d.name, "keys": nk, "bytes": deletion.size_of(d)})
    extra = [{"path": str(p).replace("\\", "/"), "bytes": deletion.size_of(p)} for p in _extra_paths(proj) if p.exists()]
    total = sum(o["bytes"] for o in objs) + sum(e["bytes"] for e in extra)
    return {"objects": objs, "extra": extra, "freed_bytes": total, "freed": deletion.human(total)}


def apply(proj, pattern: str, info: Dict[str, Any]) -> Dict[str, Any]:
    """Delete the objects + old-beauty data, then set the new beauty and its range / size in project.json."""
    p = plan(proj)
    w = Path(proj.work_dir)
    freed = 0
    od = _objects_dir(proj)
    for o in p["objects"]:
        freed += deletion.remove(od / o["name"], inside=w)
    for e in _extra_paths(proj):
        freed += deletion.remove(e, inside=w)
    d = proj.data
    ov = {"first": info.get("first_frame"), "last": info.get("last_frame"), "plate_w": info.get("width"),
          "plate_h": info.get("height"), "fps": info.get("fps"), "source_type": info.get("source_type"),
          "bit_depth": info.get("bit_depth")}
    d["shot_override"] = {k: v for k, v in ov.items() if v is not None}
    for key in ("plate_repair_done", "plate_fix", "plate_changed"):
        (d.get(key) or {}).pop("beauty", None)
    d.pop("work_area", None)
    d.setdefault("plates_added", {})["beauty"] = pattern
    hidden = d.setdefault("plates_hidden", [])
    if "beauty" in hidden:
        hidden.remove("beauty")
    proj.refresh_summary()
    proj.save()
    return {"deleted": [o["name"] for o in p["objects"]], "freed_bytes": freed, "freed": deletion.human(freed)}


def needs_confirm(proj) -> bool:
    """Ask the user only when objects are deleted (the old proxies / QA are recomputable): none -> straight on."""
    return bool(plan(proj).get("objects"))
