# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""„Projekt → Zapisz jako…” (UI v4, docs/PLAN_UI_PROSTY.md decision 1, 2026-12-04).

Copies the tool folder `<work>/matte_desk/` of the open shot into a new shot folder `<target>/matte_desk/`:

- mode "full"  – everything (results, caches, proxies): the copy opens with every stage computed;
- mode "light" – settings + keys only: every `*.json` outside the result / cache folders, the whole `keys/` and
                 `zones/` folders (key masks are PNGs) and the `.last_*` counters (version numbers never repeat).
                 The objects' `tool.stage_runs` / `active_run` are cleared – the results have to be computed again.

The shot manifest is user input and is never written: the new shot folder gets a NEW file – a copy of the manifest
with `work` = the new folder (the same rule as engine/project_scan.recover). A target that already holds a manifest
or a non-empty tool folder is refused.

Absolute paths inside the copied JSON files that point into the old tool folder are rewritten to the new one when
the file exists in the copy (always in "full"; in "light" e.g. `proxy/` is not copied, the old path stays and is
reported). Paths into the old shot folder outside the tool folder (`<plate>_align` next to the plate, `<work>/inpaint`,
renumbered sources…) are kept and reported – they keep working while the old folder exists.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from engine.jsonio import read_state, write_json

# folders with results / caches – not part of the "light" copy (recomputed from the settings and keys)
RESULT_DIRS = {
    "runs", "cache", "core", "core_fix", "core_soft", "preview", "stage_preview", "band_export", "zones_cache",
    "vmm_raw", "comfy_io", "proxy", "export", "source", "mask12", "ltx_raw", "thumbs",
}
# folders copied whole in "light" (small: key masks / zone strokes)
KEEP_DIRS = {"keys", "zones"}

MODES = ("full", "light")


class SaveAsError(ValueError):
    """Save-as refused (message for the user, Polish)."""


def _norm(p: Union[str, Path]) -> str:
    return str(p).replace("\\", "/").rstrip("/")


def _walk(tool: Path):
    """(path, relative parts, size, light?) of every file under the tool folder."""
    for dirpath, dirnames, filenames in os.walk(tool):
        rel_dir = Path(dirpath).relative_to(tool).parts
        for fn in filenames:
            p = Path(dirpath) / fn
            try:
                size = p.stat().st_size
            except OSError:
                continue
            yield p, rel_dir + (fn,), size, _is_light(rel_dir, fn)


def _is_light(rel_dir: Tuple[str, ...], fn: str) -> bool:
    if any(d in KEEP_DIRS for d in rel_dir):
        return not any(d in RESULT_DIRS for d in rel_dir[:_first(rel_dir, KEEP_DIRS)])
    if any(d in RESULT_DIRS for d in rel_dir):
        return False
    return fn.endswith(".json") or fn.startswith(".last_")


def _first(parts: Tuple[str, ...], names) -> int:
    for i, d in enumerate(parts):
        if d in names:
            return i
    return len(parts)


def sizes(tool_dir: Union[str, Path]) -> Dict[str, Any]:
    """Bytes / files of both variants: {full: {bytes, files}, light: {bytes, files}}."""
    tool = Path(tool_dir)
    out = {"full": {"bytes": 0, "files": 0}, "light": {"bytes": 0, "files": 0}}
    if tool.is_dir():
        for _p, _rel, size, light in _walk(tool):
            out["full"]["bytes"] += size
            out["full"]["files"] += 1
            if light:
                out["light"]["bytes"] += size
                out["light"]["files"] += 1
    return out


def _exists_pattern(v: str) -> bool:
    if "#" not in v and "%0" not in v:
        return Path(v).exists()
    from engine.ingest import MediaInspector
    info = MediaInspector.resolve_sequence_pattern(v)
    return bool(info.get("exists") and info.get("frame_count"))


def _under(v: str, prefix: str) -> bool:
    return bool(prefix) and (v.lower() == prefix.lower() or v.lower().startswith(prefix.lower() + "/"))


class _Remapper:
    """Rewrites strings that point into the old tool folder; collects the paths left pointing to the old place."""

    def __init__(self, old_tool: str, new_tool: str, old_root: str, check_exists: bool):
        self.old_tool, self.new_tool, self.old_root = old_tool, new_tool, old_root
        self.check_exists = check_exists
        self.rewritten: List[str] = []
        self.outside: List[str] = []
        self.report = False

    def str(self, v: str) -> str:
        n = _norm(v) if ("/" in v or "\\" in v) else v
        if _under(n, self.old_tool):
            nv = self.new_tool + n[len(self.old_tool):]
            if not self.check_exists or _exists_pattern(nv):
                if self.report:
                    self.rewritten.append(f"{v} → {nv}")
                return nv
            if self.report:
                self.outside.append(v)
            return v
        if self.report and _under(n, self.old_root):
            self.outside.append(v)
        return v

    def tree(self, obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: self.tree(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self.tree(v) for v in obj]
        if isinstance(obj, str):
            return self.str(obj)
        return obj


def _check_target(target: Path, old_root: Path, old_tool: Path, sub: str) -> None:
    t = _norm(target.resolve()).lower()
    if t == _norm(old_root.resolve()).lower():
        raise SaveAsError("To jest folder otwartego projektu – wybierz inny folder")
    if _under(t, _norm(old_tool.resolve()).lower()):
        raise SaveAsError("Nowy folder nie może leżeć w folderze narzędzia otwartego projektu")
    if target.exists() and not target.is_dir():
        raise SaveAsError(f"To nie jest folder: {target}")
    if target.is_dir() and any(target.glob("shot_manifest_*.json")):
        raise SaveAsError("W tym folderze jest już manifest ujęcia – wybierz pusty folder (manifest ujęcia jest tylko do odczytu)")
    nt = target / sub
    if nt.is_dir() and any(nt.iterdir()):
        raise SaveAsError(f"Folder {nt} nie jest pusty – wybierz inny")


def _clear_results(obj: Dict[str, Any]) -> Dict[str, Any]:
    tool = obj.get("tool")
    if isinstance(tool, dict):
        tool.pop("stage_runs", None)
        tool["active_run"] = ""
        tool["final_valid"] = False
        tool["status"] = "do przeliczenia"
    return obj


def manifest_file_name(name: Optional[str], default: str) -> str:
    """The copy's manifest file name (user 2026-12-05: folder AND file name are chosen). Opening a shot finds its manifest
    by `shot_manifest_*.json`, so the name keeps that form: the prefix and `.json` are added when missing; no folders."""
    n = (name or "").strip().replace("\\", "/").split("/")[-1]
    if not n:
        return default
    if n.lower().endswith(".json"):
        n = n[:-5]
    if not n.lower().startswith("shot_manifest_"):
        n = "shot_manifest_" + n
    if n == "shot_manifest_" or any(c in n for c in '<>:"|?*'):
        raise SaveAsError(f"Zła nazwa pliku manifestu: {name}")
    return n + ".json"


def save_as(manifest_path: Union[str, Path], tool_dir: Union[str, Path], target_root: Union[str, Path],
            mode: str = "full", progress: Optional[Callable[..., None]] = None,
            manifest_name: Optional[str] = None) -> Dict[str, Any]:
    """Copy the tool folder into `<target_root>/<work_subdir>/` + a new manifest copy in `target_root`.

    Returns {work_root, manifest_path, mode, files, bytes, rewritten: [...], outside: [...]}. Raises SaveAsError.
    `progress(step, done, total)` is called per file (it may raise to cancel; the partial copy is then removed)."""
    if mode not in MODES:
        raise SaveAsError(f"Nieznany wariant zapisu: {mode}")
    from engine.project import work_subdir_name
    manifest_path = Path(manifest_path)
    tool = Path(tool_dir)
    old_root = tool.parent
    sub = work_subdir_name()
    target = Path(target_root)
    if not str(target_root).strip():
        raise SaveAsError("Podaj folder nowego projektu")
    if not tool.is_dir():
        raise SaveAsError(f"Brak folderu narzędzia: {tool}")
    manifest = read_state(manifest_path)
    if not isinstance(manifest, dict):
        raise SaveAsError(f"Nie da się odczytać manifestu ujęcia: {manifest_path}")
    _check_target(target, old_root, tool, sub)
    new_name = manifest_file_name(manifest_name, manifest_path.name)

    new_tool = target / sub
    files = [(p, rel, size) for p, rel, size, light in _walk(tool) if mode == "full" or light]
    total = len(files)
    remap = _Remapper(_norm(tool.resolve()), _norm(new_tool.resolve()), _norm(old_root.resolve()),
                      check_exists=(mode == "light"))
    created_root = not target.exists()
    copied = 0
    try:
        new_tool.mkdir(parents=True, exist_ok=True)
        # 1) bytes as they are
        for i, (p, rel, size) in enumerate(files):
            if progress:
                progress("Kopiowanie plików projektu", i, total)
            dst = new_tool.joinpath(*rel)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            copied += size
        if mode == "light":   # empty skeleton the project opens with
            for d in ("proxy", "objects", "export"):
                (new_tool / d).mkdir(exist_ok=True)
        # 2) JSON paths: old tool folder -> new (after the copy, so "light" can check what exists in it)
        for p, rel, _size in files:
            if not rel[-1].endswith(".json"):
                continue
            dst = new_tool.joinpath(*rel)
            try:
                data = read_state(dst)
            except Exception:
                continue          # not the tool's JSON (or broken) – copied as it is
            if data is None:
                continue
            is_project = rel == ("project.json",)
            remap.report = is_project
            if is_project and isinstance(data, dict):   # set directly below – not reported
                new = remap.tree({k: v for k, v in data.items() if k not in ("work_dir", "manifest_path")})
                new["work_dir"] = _norm(new_tool.resolve())
                new["manifest_path"] = _norm((target / new_name).resolve())
            else:
                new = remap.tree(data)
            if mode == "light" and len(rel) == 3 and rel[0] == "objects" and rel[2] == "object.json" and isinstance(new, dict):
                new = _clear_results(new)
            if new != data:
                write_json(dst, new, indent=2, ensure_ascii=False)
        # 3) the new manifest (a new file; the user's manifest stays untouched)
        remap.report = True
        m = remap.tree({k: v for k, v in manifest.items() if k not in ("work", "_help")})
        m["work"] = _norm(target.resolve())
        m["_help"] = f"Saved as by MatteDesk from {_norm(manifest_path)}"
        new_manifest = target / new_name
        write_json(new_manifest, m, indent=2, ensure_ascii=False)
        if progress:
            progress("Kopiowanie plików projektu", total, total)
    except BaseException:
        shutil.rmtree(new_tool, ignore_errors=True)
        if created_root:
            shutil.rmtree(target, ignore_errors=True)
        raise
    return {
        "work_root": _norm(target.resolve()),
        "manifest_path": _norm(new_manifest.resolve()),
        "mode": mode,
        "files": total,
        "bytes": copied,
        "rewritten": sorted(set(remap.rewritten)),
        "outside": sorted(set(remap.outside)),
    }
