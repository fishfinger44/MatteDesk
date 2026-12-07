# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""engine/config.py - Tool configuration, per machine.

Layers (later wins):
  1. built-in defaults (no machine paths)
  2. `config.json`        – in the repo, shared by all machines (no machine paths)
  3. `config.local.json`  – this machine only (gitignored): comfy_dir, models_dir, comfy_port, ffmpeg_path, ...
  4. autodetect for empty values: ComfyUI Desktop base path from its own settings
     (%APPDATA%\\ComfyUI\\config.json -> "basePath"), models_dir = <comfy_dir>/models.

Paths may be relative: they are resolved against the MatteDesk repo folder (e.g. "../ComfyUI").
`python doctor.py --write-local` writes what it detected into config.local.json.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

REPO_DIR = Path(__file__).resolve().parent.parent
SHARED = REPO_DIR / "config.json"
LOCAL = REPO_DIR / "config.local.json"

DEFAULTS: Dict[str, Any] = {
    "comfy_flavor": "desktop",
    "feature_cleanup3d": True,     # engine/features.py: Cleanup 3D steps C2–C6 (the public copy writes false)
    "feature_experiments": False,  # engine/features.py: stage „Eksperymenty” hidden (UI v4, user 2026-12-04)
    "comfy_dir": "",
    "comfy_host": "127.0.0.1",
    "comfy_port": 8000,
    "comfy_python": "",
    "comfy_autostart": True,      # start the chosen ComfyUI with MatteDesk when it is not running
    "models_dir": "",
    "ffmpeg_path": "ffmpeg",
    "git_path": "git",            # the Doctor clones node packs from GitHub (engine/tools_install.py)
    "backend_host": "127.0.0.1",
    "backend_port": 8765,
    "sam3_checkpoint": "sam3.1_multiplex_fp16.safetensors",
    "align_device": "auto",       # plate alignment: auto (GPU in ComfyUI's Python when it runs) | gpu | cpu
    "mb_device": "auto",          # motion blur of the alpha (the same GPU worker): auto | gpu | cpu
    "denoise_device": "auto",     # plate denoise of stage 0 (the same GPU worker, engine/denoise_gpu.py): auto | gpu | cpu
    "gpu_idle_release_s": 180,    # engine/gpu_manager: our GPU workers unused this long are closed (0 = never)
}

PATH_KEYS = ("comfy_dir", "models_dir", "comfy_python", "ffmpeg_path", "git_path", "depth_workflow", "ltx_alpha_workflow",
             # weights MatteDesk downloads outside ComfyUI's model folders (Hugging Face cache: ViTMatte, BiRefNet,
             # Sapiens2 …) – weights_dir(); empty = the HF_HOME variable, else <models_dir>/huggingface
             "hf_home",
             # Cleanup 3D P12: VOID / SeedVR2 in their own Python environments (engine/cleanup3d/void_engine.TOOL_KEYS)
             "void_python", "void_repo", "void_models", "seedvr2_python", "seedvr2_repo", "seedvr2_models")


def resolve_path(v: str, base: Path = REPO_DIR) -> str:
    """Relative path -> absolute against `base`. A bare program name (e.g. "ffmpeg") stays as is (PATH lookup)."""
    if not v:
        return v
    p = Path(os.path.expandvars(os.path.expanduser(v)))
    if p.is_absolute() or (len(v) > 1 and v[1] == ":"):
        return str(p).replace("\\", "/")
    if "/" not in v and "\\" not in v:
        return v
    return str((base / p).resolve()).replace("\\", "/")


def _read(p: Path) -> Dict[str, Any]:
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return _migrate(d) if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


# ComfyUI variants: "desktop" (ComfyUI Desktop app) | "git" (ComfyUI from git, `python main.py`). Before 2026-10-15
# the git variant was called "portable" with its profile in `comfy_portable` – old config.local.json files still load.
FLAVORS = ("desktop", "git")
_OLD_FLAVORS = {"portable": "git"}


def normalize_flavor(v: Any) -> str:
    v = str(v or "desktop").lower()
    return _OLD_FLAVORS.get(v, v)


def _migrate(d: Dict[str, Any]) -> Dict[str, Any]:
    """Old key names -> current ones (comfy_flavor "portable" -> "git", `comfy_portable` -> `comfy_git`)."""
    d = dict(d)
    if "comfy_flavor" in d and d["comfy_flavor"] not in ("", None):
        d["comfy_flavor"] = normalize_flavor(d["comfy_flavor"])
    if "comfy_portable" in d:
        old = d.pop("comfy_portable")
        d.setdefault("comfy_git", old)
    return d


def desktop_base_path(appdata: Optional[str] = None) -> Optional[str]:
    """ComfyUI Desktop keeps its base path (models/, custom_nodes/, user/) in %APPDATA%/ComfyUI/config.json."""
    root = appdata if appdata is not None else os.environ.get("APPDATA", "")
    if not root:
        return None
    base = _read(Path(root) / "ComfyUI" / "config.json").get("basePath")
    return str(base) if base else None


# Path checks that never raise. Windows 11 (build 26100+, RedirectionGuard) refuses to follow a junction it does not
# trust with OSError WinError 448, which Path.is_dir / exists do NOT swallow – a Desktop 2 folder moved to another
# drive behind a junction crashed the whole Doctor (MatteDesk-dev issue 11). Such a folder counts as missing.
def safe_is_dir(p: Any) -> bool:
    try:
        return bool(p) and Path(p).is_dir()
    except (OSError, ValueError):
        return False


def safe_is_file(p: Any) -> bool:
    try:
        return bool(p) and Path(p).is_file()
    except (OSError, ValueError):
        return False


def safe_exists(p: Any) -> bool:
    try:
        return bool(p) and Path(p).exists()
    except (OSError, ValueError):
        return False


def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except (OSError, ValueError):
        return 0.0


def safe_glob(root: Any, pattern: str) -> list:
    """Matches of `pattern` under `root`, newest first; [] when the folder is missing or cannot be read."""
    if not safe_is_dir(root):
        return []
    try:
        found = list(Path(root).glob(pattern))
    except (OSError, ValueError):
        return []
    return sorted(found, key=_mtime, reverse=True)


def _read_any(p: Path) -> Any:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def desktop2_candidates(appdata: Optional[str] = None, localappdata: Optional[str] = None):
    """Comfy Desktop 2 install folders (`.../ComfyUI`), best first, and Desktop 2's settings.json:
    ([(comfy_dir, install record or {}), ...], settings). Installs listed in
    %APPDATA%/Comfy Desktop/installations.json (most recently launched first – they may live on any drive), then
    any `*/ComfyUI/main.py` under settings `installDir` (default %LOCALAPPDATA%/Comfy-Desktop/ComfyUI-Installs).
    One source for the config autodetect and the headless start (engine/comfy_launch.desktop2_install)."""
    ad = appdata if appdata is not None else os.environ.get("APPDATA", "")
    la = localappdata if localappdata is not None else os.environ.get("LOCALAPPDATA", "")
    root = Path(ad) / "Comfy Desktop" if ad else None
    settings = (_read_any(root / "settings.json") if root else None)
    settings = settings if isinstance(settings, dict) else {}
    installs = (_read_any(root / "installations.json") if root else None)
    installs = [i for i in (installs if isinstance(installs, list) else [])
                if isinstance(i, dict) and i.get("installPath") and i.get("sourceId") != "cloud"
                and i.get("status", "installed") == "installed"]
    installs.sort(key=lambda i: i.get("lastLaunchedAt") or 0, reverse=True)
    cands = [(Path(i["installPath"]) / "ComfyUI", i) for i in installs]
    seen = {os.path.normcase(os.path.normpath(str(c[0]))) for c in cands}
    roots = [settings.get("installDir") or ""]
    if la:
        roots.append(str(Path(la) / "Comfy-Desktop" / "ComfyUI-Installs"))
    for r in roots:
        for m in safe_glob(r, "*/ComfyUI/main.py"):
            k = os.path.normcase(os.path.normpath(str(m.parent)))
            if k not in seen:
                seen.add(k)
                cands.append((m.parent, {}))
    return cands, settings


def desktop2_paths(appdata: Optional[str] = None, localappdata: Optional[str] = None) -> Dict[str, str]:
    """New ComfyUI Desktop ("Comfy Desktop 2"): code in an install's ComfyUI folder (custom_nodes/, user/) – see
    desktop2_candidates – models in a shared folder named by `base_path` in
    %APPDATA%/Comfy Desktop/instance-model-paths/*.yaml. Returns {"comfy_dir", "models_dir"} for what was found."""
    out: Dict[str, str] = {}
    ad = appdata if appdata is not None else os.environ.get("APPDATA", "")
    for d, _inst in desktop2_candidates(appdata, localappdata)[0]:
        if safe_is_file(d / "main.py"):
            out["comfy_dir"] = str(d).replace("\\", "/")
            break
    if ad:
        yamls = safe_glob(Path(ad) / "Comfy Desktop" / "instance-model-paths", "*.yaml")
        for y in yamls:
            try:
                for line in y.read_text(encoding="utf-8", errors="ignore").splitlines():
                    s = line.strip()
                    if s.startswith("base_path:"):
                        out["models_dir"] = s.split(":", 1)[1].strip().strip("'\"").replace("\\", "/")
                        break
            except OSError:
                continue
            if "models_dir" in out:
                break
    return out


def load_config(shared: Optional[Path] = None, local: Optional[Path] = None, appdata: Optional[str] = None,
                localappdata: Optional[str] = None) -> Dict[str, Any]:
    # module paths resolved at call time (tests redirect LOCAL with monkeypatch)
    if localappdata is None and appdata is not None:
        localappdata = ""   # explicit appdata (tests) -> do not peek at the real %LOCALAPPDATA%
    shared = SHARED if shared is None else shared
    local = LOCAL if local is None else local
    cfg = dict(DEFAULTS)
    sources = {k: "default" for k in cfg}
    for name, p in (("config.json", shared), ("config.local.json", local)):
        for k, v in _read(p).items():
            if v not in ("", None):
                cfg[k] = v
                sources[k] = name
    cfg["comfy_flavor"] = normalize_flavor(cfg.get("comfy_flavor"))
    git = cfg["comfy_flavor"] == "git"
    desktop_models = cfg.get("models_dir") or ""   # top-level keys describe ComfyUI Desktop
    if git:
        # ComfyUI from git: own profile `comfy_git` {comfy_dir, comfy_port, models_dir, comfy_python,
        # shared_models}; the top-level (Desktop) paths must not leak into it.
        prof = cfg.get("comfy_git") if isinstance(cfg.get("comfy_git"), dict) else {}
        cfg.update(comfy_dir="", models_dir="", comfy_python="", comfy_port=8188)
        for k in ("comfy_dir", "models_dir", "comfy_python", "comfy_port"):
            if prof.get(k) not in ("", None):
                cfg[k], sources[k] = prof[k], "config.local.json (comfy_git)"
        if prof.get("shared_models") and not cfg["models_dir"]:
            d2 = desktop2_paths(appdata, localappdata)
            shared_dir = desktop_models or d2.get("models_dir") or ""
            if shared_dir:
                cfg["models_dir"], sources["models_dir"] = shared_dir, "wspólne z ComfyUI Desktop"
    for k in PATH_KEYS:
        if isinstance(cfg.get(k), str):
            cfg[k] = resolve_path(cfg[k])
    if not git and not cfg.get("comfy_dir"):
        base = desktop_base_path(appdata)
        if base:
            cfg["comfy_dir"], sources["comfy_dir"] = base, "autodetect (ComfyUI Desktop)"
    if not git and (not cfg.get("comfy_dir") or not cfg.get("models_dir")):
        d2 = desktop2_paths(appdata, localappdata)
        if not cfg.get("comfy_dir") and d2.get("comfy_dir"):
            cfg["comfy_dir"], sources["comfy_dir"] = d2["comfy_dir"], "autodetect (Comfy Desktop 2)"
        if not cfg.get("models_dir") and d2.get("models_dir"):
            cfg["models_dir"], sources["models_dir"] = d2["models_dir"], "autodetect (Comfy Desktop 2, instance-model-paths)"
    if not cfg.get("models_dir") and cfg.get("comfy_dir"):
        cfg["models_dir"] = str(Path(cfg["comfy_dir"]) / "models").replace("\\", "/")
        sources["models_dir"] = "comfy_dir/models"
    cfg["_sources"] = sources
    return cfg


USER_HF_HOME = os.environ.get("HF_HOME", "")   # the variable as the process started (before apply_weights_dir)


def weights_dir(cfg: Dict[str, Any]) -> Tuple[str, str]:
    """(folder, source) of the weights MatteDesk keeps outside ComfyUI's model folders = the Hugging Face cache
    (HF_HOME) of MatteDesk and its GPU workers. User decision 2026-11-10 (the HF cache in the user profile on C: was
    wiped while freeing disk space): the Doctor's choice (config.local `hf_home`) > the HF_HOME variable >
    <models_dir>/huggingface (next to ComfyUI's models, on the drive the user picked for models) > the HF default."""
    if cfg.get("hf_home"):
        return str(cfg["hf_home"]).replace("\\", "/"), "config.local.json"
    if USER_HF_HOME:
        return USER_HF_HOME.replace("\\", "/"), "zmienna HF_HOME"
    if cfg.get("models_dir"):
        return (str(Path(cfg["models_dir"]) / "huggingface")).replace("\\", "/"), "folder modeli ComfyUI"
    return str(Path.home() / ".cache" / "huggingface").replace("\\", "/"), "domyślny Hugging Face"


def apply_weights_dir(cfg: Dict[str, Any]) -> str:
    """HF_HOME of this process (and so of every worker it starts) = weights_dir(cfg); returns it."""
    d, _src = weights_dir(cfg)
    os.environ["HF_HOME"] = d
    os.environ.pop("HF_HUB_CACHE", None)
    return d


def write_local(values: Dict[str, Any], local: Optional[Path] = None) -> Path:
    """Merge values into config.local.json (this machine only)."""
    local = LOCAL if local is None else local
    cur = _read(local)
    cur.update({k: v for k, v in values.items() if not k.startswith("_")})
    local.write_text(json.dumps(cur, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return local


PROFILE_KEYS = ("comfy_dir", "models_dir", "comfy_port", "comfy_python")


def write_local_active(values: Dict[str, Any], local: Optional[Path] = None) -> Path:
    """Like write_local, but machine-path keys go to the ACTIVE ComfyUI profile: top level for Desktop, the
    `comfy_git` block for ComfyUI from git (so switching the flavor never overwrites the other one's paths)."""
    local = LOCAL if local is None else local
    cur = _read(local)
    if normalize_flavor(cur.get("comfy_flavor") or _read(SHARED).get("comfy_flavor")) == "git":
        prof = dict(cur.get("comfy_git") or {})
        prof.update({k: v for k, v in values.items() if k in PROFILE_KEYS})
        values = {**{k: v for k, v in values.items() if k not in PROFILE_KEYS}, "comfy_git": prof}
    return write_local(values, local)


def set_comfy_flavor(flavor: str, profile: Optional[Dict[str, Any]] = None, local: Optional[Path] = None) -> Path:
    """Switch between ComfyUI Desktop and ComfyUI from git; `profile` = the git variant's profile (merged)."""
    flavor = normalize_flavor(flavor)
    if flavor not in FLAVORS:
        raise ValueError("flavor: desktop | git")
    local = LOCAL if local is None else local
    vals: Dict[str, Any] = {"comfy_flavor": flavor}
    if profile is not None:
        prof = dict(_read(local).get("comfy_git") or {})
        prof.update(profile)
        vals["comfy_git"] = prof
    return write_local(vals, local)


DESKTOP_KEYS = ("comfy_dir", "models_dir", "comfy_port")


def desktop_autodetect(appdata: Optional[str] = None, localappdata: Optional[str] = None) -> Dict[str, Any]:
    """What load_config would find for ComfyUI Desktop with no paths set (the Doctor shows it as the default)."""
    out: Dict[str, Any] = {}
    base = desktop_base_path(appdata)
    if base:
        out["comfy_dir"] = base.replace("\\", "/")
    d2 = desktop2_paths(appdata, localappdata)
    out.setdefault("comfy_dir", d2.get("comfy_dir", ""))
    out["models_dir"] = d2.get("models_dir") or (str(Path(out["comfy_dir"]) / "models").replace("\\", "/")
                                                 if out["comfy_dir"] else "")
    out["comfy_port"] = 8188 if d2 else DEFAULTS["comfy_port"]
    return out


def set_desktop_paths(values: Dict[str, Any], local: Optional[Path] = None) -> Path:
    """Doctor: ComfyUI Desktop folders / port (top level of config.local.json). An empty value removes the key,
    so the path is autodetected again. A folder must exist; the ComfyUI folder must hold main.py or custom_nodes/."""
    local = LOCAL if local is None else local
    cur = _read(local)
    for k in DESKTOP_KEYS:
        if k not in values:
            continue
        v = values[k]
        if v in ("", None, 0):
            cur.pop(k, None)
            continue
        if k == "comfy_port":
            v = int(v)
            if not 1 <= v <= 65535:
                raise ValueError("port: 1–65535")
        else:
            v = str(v).strip().strip('"').replace("\\", "/")
            p = Path(resolve_path(v))
            if not p.is_dir():
                raise ValueError(f"Nie ma folderu: {v}")
            if k == "comfy_dir" and not ((p / "main.py").is_file() or (p / "custom_nodes").is_dir()):
                raise ValueError(f"To nie jest folder ComfyUI (brak main.py i custom_nodes/): {v}")
        cur[k] = v
    local.write_text(json.dumps(cur, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return local


RECENT_MAX = 5


def _same_dir(a: str, b: str) -> bool:
    return os.path.normcase(os.path.normpath(a)) == os.path.normcase(os.path.normpath(b))


def remember_work_dir(work_dir: str, local: Optional[Path] = None, keep: int = RECENT_MAX) -> Dict[str, Any]:
    """Shot folder opened in the tool -> config.local.json: `last_work_dir` + `recent_work_dirs` (newest first,
    no duplicates, at most `keep`). The shot manifest is not touched."""
    local = LOCAL if local is None else local
    wd = str(work_dir).replace("\\", "/").rstrip("/")
    old = _read(local).get("recent_work_dirs") or []
    recent = [wd] + [d for d in old if isinstance(d, str) and d and not _same_dir(d, wd)]
    vals = {"last_work_dir": wd, "recent_work_dirs": recent[:keep]}
    write_local(vals, local)
    return vals
