# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""engine/gpu_users.py - who else uses the GPU (user request 2026-12-14).

Case: an LTX-2.5 batch took 3 h (1386 s per step) instead of ~2 min (7.4 s per step) – background test processes
(CoTracker3 / alignment on CUDA) shared the card; the GPU manager (engine/gpu_manager.py) coordinates only MatteDesk's
own works, it does not see other programs. This module lists the OTHER processes that hold GPU memory or compute on it,
so the user can close them:
  * a job that took the GPU lease (GpuManager._acquire -> Jobs.mark_gpu) is watched by `watch_tick` (thread in app.py):
    the list goes into the job (`gpu_foreign`), the progress window shows it from the start and while it runs;
  * `GET /api/gpu/users` (api/gpu_users.py) – „Sprawdź ponownie” in the progress window and the Doctor row
    „Co teraz używa GPU”.
Windows only: per-process counters „GPU Process Memory\\Dedicated Usage” and „GPU Engine\\Utilization Percentage”
(engtype Compute / Cuda) – nvidia-smi shows N/A per process under WDDM. One PowerShell call, ~1 s; elsewhere / without
the counters: `available: False` and nothing is said.
Own = this process, its children (workers), the process on Comfy's port and its children. System processes that draw
the desktop and browsers below BROWSER_GB are not reported (they always hold a little)."""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Set

FOREIGN_GB = 0.5          # another program holding at least this much dedicated GPU memory is reported
COMPUTE_PCT = 5.0         # ... or computing on the GPU (Compute / Cuda engines) at least this much
BROWSER_GB = 1.5          # browsers (the MatteDesk window itself is one) only from this much
CACHE_S = 8.0             # readings reused this long (the progress window and the watch ask often)
WATCH_S = 20.0            # a running GPU job is checked this often

# drawing the desktop / shell: always a little GPU memory, never the cause of a slow job
SYSTEM = {"dwm", "csrss", "explorer", "shellexperiencehost", "startmenuexperiencehost", "searchhost", "textinputhost",
          "wudfhost", "lockapp", "applicationframehost", "systemsettings", "crossdeviceresume", "shellhost",
          "widgets", "widgetservice", "rtkuwp", "nvcontainer", "nvidia overlay", "nvidia share", "idle", "system"}
BROWSERS = {"chrome", "msedge", "msedgewebview2", "firefox", "opera", "brave", "vivaldi", "claude"}

_PS = r"""
$m=@{};$c=@{}
(Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | % {
  if($_.InstanceName -match '^pid_(\d+)_'){ $p=[int]$matches[1]; $m[$p]=[double]$m[$p]+$_.CookedValue } }
(Get-Counter '\GPU Engine(*engtype_Compute*)\Utilization Percentage','\GPU Engine(*engtype_Cuda*)\Utilization Percentage' -ErrorAction SilentlyContinue).CounterSamples | % {
  if($_.InstanceName -match '^pid_(\d+)_'){ $p=[int]$matches[1]; $c[$p]=[double]$c[$p]+$_.CookedValue } }
$out=@(); foreach($p in @($m.Keys)+@($c.Keys) | Sort-Object -Unique){
  $n=(Get-Process -Id $p -ErrorAction SilentlyContinue).ProcessName
  $out+=[pscustomobject]@{pid=$p;name=$n;bytes=[double]$m[$p];compute=[double]$c[$p]} }
ConvertTo-Json -Compress -InputObject @($out)
"""


def read_processes(run: Optional[Callable[..., Any]] = None) -> Optional[List[Dict[str, Any]]]:
    """[{pid, name, gb, compute}] of every process with GPU memory or compute; None where the counters are missing."""
    if run is None and os.name != "nt":
        return None
    try:
        out = (run or subprocess.run)(["powershell", "-NoProfile", "-Command", _PS], capture_output=True, text=True,
                                      timeout=30, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        data = json.loads((out.stdout or "").strip() or "null")
    except Exception:
        return None
    if data is None:
        return None
    if isinstance(data, dict):
        data = [data]
    res = []
    for d in data:
        try:
            res.append({"pid": int(d.get("pid")), "name": str(d.get("name") or "?"),
                        "gb": round(float(d.get("bytes") or 0) / 2 ** 30, 2),
                        "compute": round(float(d.get("compute") or 0), 1)})
        except (TypeError, ValueError):
            continue
    return res


def own_pids(comfy_port: Optional[int] = None) -> Set[int]:
    """This process, its children (our workers), and the process on Comfy's port with its children."""
    pids: Set[int] = {os.getpid()}
    roots = [os.getpid()]
    if comfy_port:
        try:
            from engine.sysinfo import pid_on_port
            cp = pid_on_port(int(comfy_port))
            if cp:
                roots.append(cp)
                pids.add(cp)
        except Exception:
            pass
    try:
        import psutil
        for r in roots:
            try:
                pids.update(c.pid for c in psutil.Process(r).children(recursive=True))
            except Exception:
                pass
    except Exception:
        pass
    return pids


def label(pid: int, name: str) -> str:
    """„python (pytest)” – a bare interpreter name says nothing; its script / module is added (psutil)."""
    if str(name).lower() not in ("python", "pythonw", "python3", "node", "java"):
        return name
    try:
        import psutil
        args = psutil.Process(pid).cmdline()[1:]
    except Exception:
        return name
    for i, a in enumerate(args):
        if a == "-m" and i + 1 < len(args):
            return f"{name} ({args[i + 1][:40]})"
        if a == "-c":
            return f"{name} (-c)"
        if not a.startswith("-"):
            return f"{name} ({os.path.basename(a)[:40]})"
    return name


def foreign(procs: Iterable[Dict[str, Any]], own: Set[int]) -> List[Dict[str, Any]]:
    """The processes worth telling the user about, biggest first."""
    res = []
    for p in procs:
        if p["pid"] in own:
            continue
        n = str(p.get("name") or "").lower()
        if n in SYSTEM:
            continue
        limit = BROWSER_GB if n in BROWSERS else FOREIGN_GB
        if p.get("gb", 0) >= limit or (n not in BROWSERS and p.get("compute", 0) >= COMPUTE_PCT):
            res.append({**p, "name": label(p["pid"], p.get("name") or "?")})
    return sorted(res, key=lambda p: (-p.get("gb", 0), -p.get("compute", 0)))


def describe(items: List[Dict[str, Any]]) -> str:
    """„Nuke 2,1 GB, python 1,3 GB (liczy 40 %)” – one line for warnings."""
    parts = []
    for p in items:
        s = f"{p['name']} {p['gb']:.1f} GB".replace(".", ",")
        if p.get("compute", 0) >= COMPUTE_PCT:
            s += f" (liczy {p['compute']:.0f} %)"
        parts.append(s)
    return ", ".join(parts)


_lock = threading.Lock()
_cache: Dict[str, Any] = {}


def _comfy_port() -> Optional[int]:
    try:
        from engine.config import load_config
        return int(load_config().get("comfy_port") or 8188)
    except Exception:
        return None


def current(fresh: bool = False, read: Optional[Callable[[], Optional[List[Dict[str, Any]]]]] = None,
            own: Optional[Set[int]] = None, clock: Callable[[], float] = time.monotonic) -> Dict[str, Any]:
    """{available, foreign: [...], text, t}: the other programs on the GPU now (cached CACHE_S unless `fresh`)."""
    with _lock:
        if not fresh and _cache and clock() - _cache["_at"] < CACHE_S and read is None:
            return {k: v for k, v in _cache.items() if k != "_at"}
    if os.environ.get("MD_GPU_USERS", "1") == "0" and read is None:
        procs = None
    else:
        procs = (read or read_processes)()
    if procs is None:
        res = {"available": False, "foreign": [], "text": "", "t": time.time()}
    else:
        f = foreign(procs, own if own is not None else own_pids(_comfy_port()))
        res = {"available": True, "foreign": f, "text": describe(f), "t": time.time()}
    with _lock:
        if read is None:
            _cache.clear()
            _cache.update(res, _at=clock())
    return res


def watch_tick(jobs: Any = None, check: Optional[Callable[[], Dict[str, Any]]] = None) -> Optional[Dict[str, Any]]:
    """One pass of the watch: when a running job uses the GPU, read the other programs and store them in the job
    (`Jobs.set_gpu_foreign`). Returns the reading (None when no GPU job runs)."""
    if jobs is None:
        from engine.jobs import JOBS as jobs
    ids = [j["id"] for j in jobs.running() if j.get("gpu")]
    if not ids:
        return None
    r = (check or current)()
    if not r.get("available"):
        return r
    for jid in ids:
        jobs.set_gpu_foreign(jid, r["foreign"])
    return r


def start_watch(stop: Optional[threading.Event] = None) -> threading.Thread:
    """Background thread: a job that just took the GPU is checked at once, then every WATCH_S."""
    from engine.jobs import JOBS
    ev = stop or threading.Event()

    def loop():
        checked: Dict[int, float] = {}
        while not ev.wait(1.0):
            try:
                now = time.monotonic()
                gpu_jobs = [j["id"] for j in JOBS.running() if j.get("gpu")]
                if any(now - checked.get(j, -1e9) >= WATCH_S for j in gpu_jobs):
                    watch_tick(JOBS)
                    for j in gpu_jobs:
                        checked[j] = now
                for j in [k for k in checked if k not in gpu_jobs]:
                    checked.pop(j, None)
            except Exception:
                pass
    th = threading.Thread(target=loop, daemon=True, name="gpu-users-watch")
    th.start()
    return th
