# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""engine/project.py - Shot project state, kept apart from the user's shot manifest.

Rules (CLAUDE.md, SPEC sections 4, 16):
- `shot_manifest_<shot>.json` is user input and READ-ONLY. The tool never writes to an existing manifest.
  A manifest is written only by the new-shot wizard, when none exists yet (`ProjectCreator.create_manifest`).
- Everything the tool decides or adds (extra plates, `_align` / `_deflicker` variants, hidden plates)
  lives in `<work>/<work_subdir>/project.json` (default subdir `matte_desk`, from defaults.json).
- The rest of the app reads an *effective manifest*: the manifest with project.json overrides applied
  (manifest dict is deep-copied, never mutated).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

from engine.jsonio import StateFileError, read_state, write_json  # noqa: F401 - StateFileError: its public name here too

PROJECT_SCHEMA = "matte_desk/project@1.0"
DEFAULT_WORK_SUBDIR = "matte_desk"


def load_defaults(defaults_path: Optional[Path] = None) -> Dict[str, Any]:
    repo_dir = Path(__file__).resolve().parent.parent
    p = Path(defaults_path) if defaults_path else repo_dir / "defaults.json"
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def work_subdir_name(defaults: Optional[Dict[str, Any]] = None) -> str:
    d = defaults if defaults is not None else load_defaults()
    return str(d.get("project", {}).get("work_subdir", DEFAULT_WORK_SUBDIR)) or DEFAULT_WORK_SUBDIR


def resolve_plate_size(manifest: Dict[str, Any]) -> Tuple[int, int]:
    """Plate resolution from the manifest (`plate_w` / `plate_h`).

    No hard-coded fallback: if the manifest lacks the fields, the beauty plate header is read.
    Raises ValueError when the size cannot be determined.
    """
    w, h = manifest.get("plate_w"), manifest.get("plate_h")
    if w and h:
        return int(w), int(h)
    beauty = (manifest.get("plates") or {}).get("beauty", "")
    if beauty:
        from engine.ingest import MediaInspector  # local import: ingest imports cv2 at module load

        info = MediaInspector.resolve_sequence_pattern(beauty)
        if info.get("width") and info.get("height"):
            return int(info["width"]), int(info["height"])
    raise ValueError("Manifest nie podaje rozdzielczości (plate_w / plate_h) i nie da się jej odczytać z plate'u beauty")


def _relink_moved(work_dir: Path, data: Dict[str, Any], old_tool: str) -> None:
    """The tool folder was moved (another machine / drive): repoint the tool's own paths that pointed into the old
    tool folder and no longer exist (plates_added, outputs.json). Paths that still exist are kept."""
    from engine.project_scan import _exists_pattern, _norm, _remap, _remap_tree
    new_tool = _norm(work_dir.resolve())
    old = _norm(old_tool) if old_tool else ""
    if not old or old.lower() == new_tool.lower() or Path(old).is_dir():
        return
    added = data.get("plates_added") or {}
    for k, v in list(added.items()):
        if isinstance(v, str) and v:
            nv = _remap(v, old, new_tool)
            if nv != v and not _exists_pattern(v):
                added[k] = nv
    op = work_dir / "outputs.json"
    outputs = read_state(op)
    if outputs:
        write_json(op, _remap_tree(outputs, old, new_tool), indent=2, ensure_ascii=False)


def merged_manifest(manifest: Dict[str, Any], data: Dict[str, Any]) -> Dict[str, Any]:
    """The shot manifest with the changes kept in project.json (plates added / hidden, exposure, another clip)."""
    m = copy.deepcopy(manifest)
    plates = dict(m.get("plates") or {})
    for name in data.get("plates_hidden", []):
        plates.pop(name, None)
    plates.update(data.get("plates_added", {}))
    m["plates"] = plates
    if data.get("plate_exposure"):   # EV + gamma of the picture shown and given to the models (engine/exposure.py)
        m["plate_exposure"] = copy.deepcopy(data["plate_exposure"])
    # the beauty replaced by another clip (engine/beauty_swap.py, 2026-12-08): its range / size / fps
    m.update({k: v for k, v in (data.get("shot_override") or {}).items() if v is not None})
    return m


class ShotProject:
    """A shot opened in MatteDesk: read-only manifest + tool state in project.json."""

    def __init__(self, manifest_path: Union[str, Path], manifest: Dict[str, Any], work_dir: Path, data: Dict[str, Any]):
        self.manifest_path = Path(manifest_path)
        self._manifest = manifest
        self.work_dir = Path(work_dir)
        self.data = data

    # ------------------------------------------------------------------ open / save
    @classmethod
    def open(cls, manifest_path: Union[str, Path], defaults: Optional[Dict[str, Any]] = None) -> "ShotProject":
        m_path = Path(manifest_path)
        if not m_path.exists():
            raise FileNotFoundError(f"Manifest not found: {m_path}")
        with open(m_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        defaults = defaults if defaults is not None else load_defaults()
        work_root = Path(manifest.get("work") or m_path.parent)
        if manifest.get("work") and not work_root.is_dir():
            # project moved from another machine (manifest's `work` = the old path, e.g. another user's home):
            # the shot folder is where the manifest is now (the manifest itself stays read-only)
            work_root = m_path.parent
        work_dir = work_root / work_subdir_name(defaults)
        for sub in ("", "proxy", "objects", "export"):
            (work_dir / sub).mkdir(parents=True, exist_ok=True)

        pj = work_dir / "project.json"
        data: Dict[str, Any] = read_state(pj) or {}
        if not data:   # a new project: the plates' frame check (QA) off by default (user decision 2026-12-08)
            from engine.plate_chain import NEW_PROJECT
            data["plate_repair"] = {k: dict(v) for k, v in NEW_PROJECT.items()}
        data.setdefault("schema", PROJECT_SCHEMA)
        data.setdefault("plates_added", {})
        data.setdefault("plates_hidden", [])
        old_tool = str(data.get("work_dir") or "")
        data["manifest_path"] = str(m_path.resolve()).replace("\\", "/")
        data["work_dir"] = str(work_dir.resolve()).replace("\\", "/")
        _relink_moved(work_dir, data, old_tool)

        proj = cls(m_path, manifest, work_dir, data)
        proj._refresh_summary(defaults)
        proj.save()
        return proj

    def refresh_summary(self) -> None:
        """Summary fields (range, size, fps) again from the effective manifest – after `shot_override` changed."""
        self._refresh_summary(load_defaults())

    def _refresh_summary(self, defaults: Dict[str, Any]) -> None:
        m = self.effective_manifest()   # a replaced beauty's range / size (shot_override) wins over the manifest
        plate_w, plate_h = resolve_plate_size(self.effective_manifest())
        self.data.update({
            "shot": m.get("shot", "unknown"),
            "colorspace": m.get("colorspace", defaults.get("project", {}).get("colorspace", "ACES2065-1")),
            "fps": m.get("fps", 24),
            "first_frame": int(m.get("first", 1)),
            "last_frame": int(m.get("last", 1)),
            "plate_w": plate_w,
            "plate_h": plate_h,
        })

    def save(self) -> Path:
        pj = self.work_dir / "project.json"
        write_json(pj, self.data, indent=2, ensure_ascii=False)
        return pj

    # ------------------------------------------------------------------ views
    @property
    def manifest(self) -> Dict[str, Any]:
        """Raw manifest (copy – callers cannot mutate the original)."""
        return copy.deepcopy(self._manifest)

    def effective_manifest(self) -> Dict[str, Any]:
        return merged_manifest(self._manifest, self.data)

    @property
    def plate_size(self) -> Tuple[int, int]:
        return int(self.data["plate_w"]), int(self.data["plate_h"])

    def plate_origin(self, name: str) -> str:
        if name in self.data.get("plates_added", {}):
            return "project"
        if name in (self._manifest.get("plates") or {}):
            return "manifest"
        return ""

    # ------------------------------------------------------------------ plate edits (project.json only)
    def set_plate(self, name: str, pattern: str) -> None:
        added = self.data.setdefault("plates_added", {})
        before = added.get(name) or (self._manifest.get("plates") or {}).get(name)
        if before and Path(before) != Path(pattern):
            # another file: its aligned version belongs to the old one and would still be used first (2026-12-15);
            # the files on disk stay
            added.pop(f"{name}_align", None)
        added[name] = pattern
        hidden = self.data.setdefault("plates_hidden", [])
        if name in hidden:
            hidden.remove(name)
        self.save()

    def remove_plate(self, name: str) -> None:
        added = self.data.setdefault("plates_added", {})
        added.pop(name, None)
        added.pop(f"{name}_align", None)
        if name in (self._manifest.get("plates") or {}):
            hidden = self.data.setdefault("plates_hidden", [])
            if name not in hidden:
                hidden.append(name)
        self.save()

    def to_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(self.data)
