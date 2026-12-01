# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""Scan a moved / orphaned MatteDesk work folder and recover the shot (user decision 2026-11-24).

A shot opens through its manifest (`shot_manifest_*.json`), and the tool folder `<work>/matte_desk/` is found
next to it. When the user moves `matte_desk/` somewhere else (or the manifest is lost), the folder still holds
every object and every computed result, but nothing opens it. This module:

- `scan(path)`   – reads the tool folder (`project.json`, `objects/*/object.json`, `outputs.json`) and says which
                   objects exist and what is computed; finds candidates for the beauty plate (the old manifest,
                   the old shot folder, `matte_desk/source/`).
- `recover(path, beauty)` – creates the missing manifest in the new shot folder (only when there is none – the
                   wizard rule: an existing manifest is user input and never written) and repoints the tool's own
                   files (`project.json` plates added in the tool, `outputs.json` paths) from the old location.
                   The caller then opens the folder the normal way (`/api/project/open_or_create`).

Read-only on everything except: the new manifest file and the tool's `project.json` / `outputs.json`.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from engine.jsonio import read_state, write_json

STAGE_LABELS = {
    "matanyone": "MatAnyone2",
    "videomama": "VideoMaMa",
    "vitmatte": "ViTMatte",
    "ltx": "LTX-2.5",
}


class RecoverError(ValueError):
    """Recovery refused (message for the user, Polish)."""


def _norm(p: Union[str, Path]) -> str:
    return str(p).replace("\\", "/").rstrip("/")


def _read(p: Path) -> Optional[Dict[str, Any]]:
    try:
        d = read_state(p)
    except Exception:
        return None
    return d if isinstance(d, dict) else None


def _subdir_name() -> str:
    from engine.project import work_subdir_name
    return work_subdir_name()


def locate(path: Union[str, Path]) -> Tuple[Optional[Path], Optional[Path]]:
    """(shot folder, tool folder) for a path that is either the shot folder or the tool folder itself.
    The tool folder is recognised by its project.json. (None, None) = no MatteDesk data here."""
    p = Path(path)
    if not p.is_dir():
        return None, None
    sub = _subdir_name()
    if (p / sub / "project.json").is_file():
        return p, p / sub
    if (p / "project.json").is_file() and (p / "objects").is_dir():
        return p.parent, p
    return None, None


def _count_files(d: Path) -> int:
    try:
        return sum(1 for e in os.scandir(d) if e.is_file() and not e.name.endswith(".json"))
    except OSError:
        return 0


def _runs(od: Path) -> List[str]:
    try:
        return sorted(e.name for e in os.scandir(od / "runs") if e.is_dir() and e.name.startswith("v"))
    except OSError:
        return []


def object_summary(od: Path, exported: Dict[str, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    obj = _read(od / "object.json")
    if obj is None:
        return None
    tool = obj.get("tool") or {}
    stage_runs = tool.get("stage_runs") or {}
    keys = 0
    try:
        keys = sum(1 for e in os.scandir(od / "keys") if e.is_file() and e.name.endswith(".json"))
    except OSError:
        pass
    name = obj.get("name") or od.name
    is_group = obj.get("kind") == "group"
    computed: List[str] = []
    core_frames = _count_files(od / "core")
    if core_frames:
        computed.append("SAM 3.1")
    if _count_files(od / "core_fix"):
        computed.append("CoTracker3")
    for k in stage_runs:
        computed.append(STAGE_LABELS.get(k, k))
    if (od / "final_touch" / "final_touch.json").is_file() or (od / "final_touch.json").is_file():
        computed.append("Final Touch")
    return {
        "name": name,
        "folder": od.name,
        "kind": "group" if is_group else "object",
        "members": list(obj.get("members") or []) if is_group else [],
        "group": obj.get("group") or None,
        "core_frames": core_frames,
        "keys": keys,
        "runs": _runs(od),
        "active_run": tool.get("active_run"),
        "computed": computed,
        "exported": name in exported,
    }


def _seq_candidates(d: Path, shot: str, first: int, last: int, why: str) -> List[Dict[str, Any]]:
    from engine.ingest import MediaInspector
    out = []
    for s in MediaInspector.scan_directory(d):
        n = int(s.get("frame_count") or 0)
        score = (2 if shot and shot.lower() in Path(s["pattern"]).name.lower() else 0) + \
                (2 if (s.get("first_frame"), s.get("last_frame")) == (first, last) else 0) + \
                (1 if n == last - first + 1 else 0)
        out.append({"pattern": s["pattern"], "first": s.get("first_frame"), "last": s.get("last_frame"),
                    "frames": n, "why": why, "score": score})
    return out


def beauty_candidates(root: Path, tool: Path, pj: Dict[str, Any],
                      old_manifest: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Possible beauty plates, best first. The old manifest's beauty (if still on disk) wins."""
    shot = str(pj.get("shot") or "")
    first, last = int(pj.get("first_frame") or 1), int(pj.get("last_frame") or 1)
    cands: List[Dict[str, Any]] = []
    if old_manifest:
        b = ((old_manifest.get("plates") or {}).get("beauty") or "").strip()
        if b:
            from engine.ingest import MediaInspector
            info = MediaInspector.resolve_sequence_pattern(b)
            if info.get("exists") and info.get("frame_count"):
                cands.append({"pattern": info.get("pattern", b), "first": info.get("first_frame"),
                              "last": info.get("last_frame"), "frames": info.get("frame_count"),
                              "why": "stary manifest", "score": 10})
    dirs: List[Tuple[Path, str]] = []
    for key, why in (("manifest_path", "folder starego manifestu"), ("work_dir", "stary folder ujęcia")):
        v = pj.get(key)
        if v:
            d = Path(v).parent
            if d.is_dir() and _norm(d) != _norm(root):
                dirs.append((d, why))
    dirs.append((root, "folder ujęcia"))
    src = tool / "source"
    if src.is_dir():
        dirs += [(d, "matte_desk/source") for d in sorted(src.iterdir()) if d.is_dir() and "beauty" in d.name.lower()]
    seen = {c["pattern"] for c in cands}
    for d, why in dirs:
        for c in _seq_candidates(d, shot, first, last, why):
            if c["pattern"] not in seen:
                seen.add(c["pattern"])
                cands.append(c)
    cands.sort(key=lambda c: -c["score"])
    return [c for c in cands if c["score"] > 0]


def scan(path: Union[str, Path]) -> Dict[str, Any]:
    """What MatteDesk data is in `path` (shot folder or its tool folder). Never writes."""
    root, tool = locate(path)
    if tool is None:
        return {"found": False}
    pj = _read(tool / "project.json") or {}
    manifests = sorted(root.glob("shot_manifest_*.json"))
    old_mp = pj.get("manifest_path") or ""
    old_manifest = None
    if old_mp and Path(old_mp).is_file() and Path(old_mp).parent.resolve() != root.resolve():
        old_manifest = _read(Path(old_mp))
    old_work = pj.get("work_dir") or ""
    moved = bool(old_work) and _norm(Path(old_work)).lower() != _norm(tool.resolve()).lower()
    outputs = _read(tool / "outputs.json") or {}
    exported = {o.get("name"): o for o in (outputs.get("objects") or []) if isinstance(o, dict)}
    objects = []
    od_root = tool / "objects"
    if od_root.is_dir():
        for od in sorted(od_root.iterdir(), key=lambda d: d.name.lower()):
            if od.is_dir():
                s = object_summary(od, exported)
                if s:
                    objects.append(s)
    return {
        "found": True,
        "work_root": _norm(root.resolve()),
        "tool_dir": _norm(tool.resolve()),
        "manifest_found": bool(manifests),
        "shot": pj.get("shot") or root.name,
        "first": pj.get("first_frame"),
        "last": pj.get("last_frame"),
        "plate_w": pj.get("plate_w"),
        "plate_h": pj.get("plate_h"),
        "fps": pj.get("fps"),
        "colorspace": pj.get("colorspace"),
        "moved": moved,
        "old_work_dir": old_work,
        "old_manifest_path": old_mp,
        "old_manifest_exists": old_manifest is not None,
        "objects": objects,
        "beauty_candidates": [] if manifests else beauty_candidates(root, tool, pj, old_manifest),
        "recoverable": not manifests and bool(pj.get("plate_w") and pj.get("plate_h")),
    }


def _remap(value: str, old_prefix: str, new_prefix: str) -> str:
    v = _norm(value)
    if old_prefix and v.lower().startswith(old_prefix.lower() + "/"):
        return new_prefix + v[len(old_prefix):]
    return value


def _remap_tree(obj: Any, old_prefix: str, new_prefix: str) -> Any:
    if isinstance(obj, dict):
        return {k: _remap_tree(v, old_prefix, new_prefix) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_remap_tree(v, old_prefix, new_prefix) for v in obj]
    if isinstance(obj, str):
        return _remap(obj, old_prefix, new_prefix)
    return obj


def recover(path: Union[str, Path], beauty: str = "") -> Dict[str, Any]:
    """Create the missing manifest in the shot folder and repoint the tool's files. Returns
    {work_root, manifest_path, beauty, remapped: [...], missing: [...]}. Raises RecoverError."""
    from engine.ingest import MediaInspector, ProjectCreator
    root, tool = locate(path)
    if tool is None:
        raise RecoverError("W tym katalogu nie ma danych MatteDesk (matte_desk/project.json)")
    if any(root.glob("shot_manifest_*.json")):
        raise RecoverError("Manifest ujęcia już jest w tym katalogu – otwórz go normalnie")
    pj = _read(tool / "project.json") or {}
    shot = str(pj.get("shot") or root.name)
    first, last = int(pj.get("first_frame") or 1), int(pj.get("last_frame") or 1)
    pw, ph = pj.get("plate_w"), pj.get("plate_h")
    if not (pw and ph):
        raise RecoverError("project.json nie ma rozdzielczości ujęcia – utwórz projekt kreatorem")

    old_mp = pj.get("manifest_path") or ""
    old_manifest = _read(Path(old_mp)) if old_mp and Path(old_mp).is_file() else None
    beauty = (beauty or "").strip()
    if not beauty:
        c = beauty_candidates(root, tool, pj, old_manifest)
        if not c:
            raise RecoverError("Nie znaleziono plate'u beauty – wskaż go")
        beauty = c[0]["pattern"]
    info = MediaInspector.resolve_sequence_pattern(beauty)
    if not info.get("exists") or not info.get("frame_count"):
        raise RecoverError(f"Plate beauty nie istnieje: {beauty}")
    beauty = info.get("pattern", beauty)
    if (info.get("first_frame"), info.get("last_frame")) != (first, last):
        raise RecoverError(f"Klatki plate'u {info.get('first_frame')}–{info.get('last_frame')} ≠ projektu {first}–{last}")
    if info.get("width") and info.get("height") and (int(info["width"]), int(info["height"])) != (int(pw), int(ph)):
        raise RecoverError(f"Rozdzielczość plate'u {info['width']}×{info['height']} ≠ projektu {pw}×{ph}")

    target = root / f"shot_manifest_{shot}.json"
    if old_manifest:
        # a copy of the user's old manifest with the new shot folder (the old file stays untouched)
        m = dict(old_manifest)
        m["plates"] = dict(m.get("plates") or {})
        m["plates"]["beauty"] = beauty
        m["work"] = _norm(root.resolve())
        m["_help"] = f"Recovered by MatteDesk from {old_mp}"
        if target.exists():
            raise RecoverError(f"Plik już istnieje: {target}")
        write_json(target, m, indent=2, ensure_ascii=False)
    else:
        ProjectCreator().create_manifest(
            shot_name=shot, work_dir=_norm(root.resolve()), beauty_pattern=beauty, first_frame=first,
            last_frame=last, plate_w=int(pw), plate_h=int(ph), fps=float(pj.get("fps") or 24.0),
            colorspace=str(pj.get("colorspace") or "ACES2065-1"),
            source_type=info.get("source_type") or "exr_seq", bit_depth=int(info.get("bit_depth") or 16))

    # repoint the tool's own files: old tool folder -> new, old shot folder -> new (only paths missing on disk)
    remapped: List[str] = []
    missing: List[str] = []
    old_tool = _norm(pj.get("work_dir") or "")
    new_tool = _norm(tool.resolve())
    old_root = _norm(Path(old_tool).parent) if old_tool else ""
    new_root = _norm(root.resolve())

    def fix(v: str) -> str:
        if not isinstance(v, str) or not v:
            return v
        for op, np_ in ((old_tool, new_tool), (old_root, new_root)):
            nv = _remap(v, op, np_)
            if nv != v:
                if _exists_pattern(v):
                    return v           # the old path still works – keep it
                if _exists_pattern(nv):
                    remapped.append(f"{v} → {nv}")
                    return nv
        if not _exists_pattern(v):
            missing.append(v)
        return v

    added = pj.get("plates_added") or {}
    if added:
        pj["plates_added"] = {k: fix(v) for k, v in added.items()}
        write_json(tool / "project.json", pj, indent=2, ensure_ascii=False)
    outputs = _read(tool / "outputs.json")
    if outputs and old_tool and old_tool.lower() != new_tool.lower():
        write_json(tool / "outputs.json", _remap_tree(outputs, old_tool, new_tool), indent=2, ensure_ascii=False)
    return {"work_root": new_root, "manifest_path": _norm(target), "beauty": beauty,
            "remapped": remapped, "missing": missing}


def _exists_pattern(v: str) -> bool:
    if "#" not in v and "%0" not in v:
        return Path(v).exists()
    from engine.ingest import MediaInspector
    info = MediaInspector.resolve_sequence_pattern(v)
    return bool(info.get("exists") and info.get("frame_count"))
