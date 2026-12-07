# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""engine/comfy_launch.py - start ComfyUI when MatteDesk starts and ComfyUI is not running (user decision 2026-10-14).

Which ComfyUI: the one chosen in the Doctor (`comfy_flavor`):
- desktop  -> a Comfy Desktop 2 install (%APPDATA%/Comfy Desktop/installations.json, code in
              %LOCALAPPDATA%/Comfy-Desktop/ComfyUI-Installs/<name>/ComfyUI): its server is started headless – the
              install's `.venv` python `-s main.py` with Desktop's model-paths yaml, shared input / output folders and
              the install's launchArgs, exactly as Desktop runs it, plus `--listen <comfy_host> --port <comfy_port>`,
              in its own console window. The Desktop 2 app itself only opens its launcher and waits for a click; it
              has no CLI flag or deep link that starts an install (checked in app.asar v1.1.7: deep links are only
              install-update / open-settings; the `autoLaunchOnStartup` setting opens the install window).
              No Desktop 2 install -> the older ComfyUI Desktop app (`comfy_desktop_exe` in config, else
              %LOCALAPPDATA%/Programs/...), which starts its own server (port from its settings, usually 8188),
- git -> ComfyUI from git: `<comfy python> main.py --port <comfy_port>` in `comfy_dir`, in its own console window
              (logs visible, closing the window stops ComfyUI).
`comfy_autostart` (config.local.json, default true) switches the start-up launch off; the Doctor also has a button.
One local ComfyUI (user decision 2026-12-03, MatteDesk-dev issue 18): before any start (autostart, Doctor button,
"Przeładuj") a ComfyUI already running on another local port – or a `main.py` process of this install still starting –
is used instead: its port goes into config.local.json (`find_running`, `adopt_port`). A running ComfyUI of another
install is not started next to either (failed state with the reason). A Desktop 2 install is started on its own
launchArgs port when it has one. Never closed when MatteDesk closes.
`comfy_cpu_affinity` (config.local.json, optional hex mask, e.g. "FFFFF0FF") pins a ComfyUI started from its own
console window to those logical CPUs (Windows; children started later inherit it).
STATE is polled by the UI (GET /api/comfy/launch): idle | starting | running | failed.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

STATE: Dict[str, Any] = {"state": "idle"}
_LOCK = threading.Lock()

HOW_GIT = "ComfyUI z gita"
HOW_PORTABLE = "ComfyUI portable"
HOW_DESKTOP2 = "Comfy Desktop 2 (serwer bez okna aplikacji)"
HOW_DESKTOP = "ComfyUI Desktop"


def comfy_url(cfg: Dict[str, Any]) -> str:
    return f"http://{cfg.get('comfy_host') or '127.0.0.1'}:{int(cfg.get('comfy_port') or 8188)}"


def comfy_alive(cfg: Dict[str, Any], timeout: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(urllib.request.Request(comfy_url(cfg) + "/system_stats",
                                                           headers={"User-Agent": "MatteDesk"}), timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def desktop_exe(cfg: Dict[str, Any]) -> Optional[Path]:
    cands = [cfg.get("comfy_desktop_exe") or ""]
    la = os.environ.get("LOCALAPPDATA", "")
    if la:
        cands += [Path(la) / "Programs" / "Comfy Desktop" / "Comfy Desktop.exe",
                  Path(la) / "Programs" / "@comfyorgcomfyui-electron" / "ComfyUI.exe"]
    from engine.config import safe_exists
    for c in cands:
        if c and safe_exists(c):
            return Path(c)
    return None


def _venv_python(comfy_dir: Path) -> Optional[Path]:
    from engine.config import safe_exists
    for rel in (".venv/Scripts/python.exe", ".venv/bin/python"):
        if safe_exists(comfy_dir / rel):
            return comfy_dir / rel
    return None


def _norm(p: Any) -> str:
    return os.path.normcase(os.path.normpath(str(p)))


def desktop2_install(cfg: Dict[str, Any], appdata: Optional[str] = None,
                     localappdata: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """A Comfy Desktop 2 install whose server can be started headless, as Desktop itself starts it:
    {comfy_dir, python, yaml, input_dir, output_dir, launch_args, id}; None when there is none.
    Which install: `comfy_dir` from config when it is a Desktop 2 install, else the most recently launched local one."""
    from engine.config import desktop2_candidates, safe_glob, safe_is_dir, safe_is_file
    ad = appdata if appdata is not None else os.environ.get("APPDATA", "")
    la = localappdata if localappdata is not None else os.environ.get("LOCALAPPDATA", "")
    root = Path(ad) / "Comfy Desktop" if ad else None
    cands, settings = desktop2_candidates(ad, la)
    cands = list(cands)   # type: List[Tuple[Path, Dict[str, Any]]]
    want = cfg.get("comfy_dir") or ""
    if want:   # the folder chosen in config wins when it is a Desktop 2 install (main.py + its own .venv)
        hit = [c for c in cands if _norm(c[0]) == _norm(want)] or [(Path(want), {})]
        cands = hit + cands
    yamls = safe_glob(root / "instance-model-paths", "*.yaml") if root else []
    shared = Path(la) / "Comfy-Desktop" / "ComfyUI-Shared" if la else None
    for d, inst in cands:
        py = _venv_python(d)
        if not (py and safe_is_file(d / "main.py")):
            continue
        own = [y for y in yamls if inst.get("id") and y.stem == inst["id"]]
        io: Dict[str, Optional[str]] = {}
        for key, setting in (("input", "inputDir"), ("output", "outputDir")):
            v = settings.get(setting) or (str(shared / key) if shared else "")
            io[key + "_dir"] = v if safe_is_dir(v) else None
        try:
            extra = shlex.split(str(inst.get("launchArgs") or ""), posix=False)
        except ValueError:
            extra = []
        return {"comfy_dir": d, "python": py, "yaml": (own or yamls or [None])[0], "launch_args": extra,
                "id": inst.get("id"), **io}
    return None


def _arg_port(args: List[str]) -> Optional[int]:
    """The port of the last `--port N` / `--port=N` in a command line (None = none)."""
    port = None
    for i, a in enumerate(args):
        v = a[len("--port="):] if a.startswith("--port=") else (args[i + 1] if a == "--port" and i + 1 < len(args) else None)
        if v is not None and str(v).strip('"').isdigit():
            port = int(str(v).strip('"'))
    return port


def _desktop2_argv(cfg: Dict[str, Any], inst: Dict[str, Any]) -> List[str]:
    """Desktop 2's own command line (`python -s main.py <launchArgs> --extra-model-paths-config ...
    --input-directory ... --output-directory ...`) + our host / port (last, so they win over launchArgs).
    The port is the install's own `--port` from launchArgs when it has one (MatteDesk-dev issue 18: Desktop ran its
    server on 8000, MatteDesk appended `--port 8189` from config and started a second server of the same install)."""
    argv = [str(inst["python"]), "-s", "main.py", *inst.get("launch_args", [])]
    if inst.get("yaml"):
        argv += ["--extra-model-paths-config", str(inst["yaml"])]
    if inst.get("input_dir"):
        argv += ["--input-directory", str(inst["input_dir"])]
    if inst.get("output_dir"):
        argv += ["--output-directory", str(inst["output_dir"])]
    port = _arg_port(list(inst.get("launch_args") or [])) or int(cfg.get("comfy_port") or 8188)
    return argv + ["--listen", str(cfg.get("comfy_host") or "127.0.0.1"), "--port", str(port)]


def _launch_cmd(cfg: Dict[str, Any]):
    """(argv, cwd, how) for the chosen ComfyUI, or raises RuntimeError with what is missing."""
    flavor = str(cfg.get("comfy_flavor") or "desktop").lower()
    if flavor in ("git", "portable"):   # "portable" = old name of the git variant
        d = Path(cfg.get("comfy_dir") or "")
        if not (d / "main.py").exists():
            raise RuntimeError(f"Nie ma {d / 'main.py'} – ustaw folder ComfyUI z gita w Doktorze.")
        from engine.comfy_portable import embedded_python
        from engine.installer import comfy_python
        port = ["--port", str(int(cfg.get("comfy_port") or 8188))]
        emb = None if cfg.get("comfy_python") else embedded_python(d)
        if emb is not None:   # official portable package: the same flags as its run_nvidia_gpu.bat
            return [str(emb), "-s", "main.py", "--windows-standalone-build"] + port, str(d), HOW_PORTABLE
        py = comfy_python(cfg)
        return [str(py) if py else "python", "main.py"] + port, str(d), HOW_GIT
    inst = desktop2_install(cfg)
    if inst is not None:
        return _desktop2_argv(cfg, inst), str(inst["comfy_dir"]), HOW_DESKTOP2
    exe = desktop_exe(cfg)
    if exe is None:
        raise RuntimeError("Nie znaleziono instalacji Comfy Desktop 2 ani aplikacji ComfyUI Desktop – uruchom ComfyUI "
                           "ręcznie albo ustaw `comfy_dir` / `comfy_desktop_exe` w config.local.json.")
    return [str(exe)], str(exe.parent), HOW_DESKTOP


def _affinity_mask(cfg: Dict[str, Any]) -> int:
    v = cfg.get("comfy_cpu_affinity")
    if v in (None, "", 0):
        return 0
    try:
        return int(v, 16) if isinstance(v, str) else int(v)
    except ValueError:
        return 0


def _set_affinity(proc: Any, mask: int) -> bool:
    """Pin the started process (and the children it starts later) to `mask` (Windows; elsewhere a no-op)."""
    if os.name != "nt" or not mask or getattr(proc, "_handle", None) is None:
        return False
    import ctypes
    return bool(ctypes.windll.kernel32.SetProcessAffinityMask(int(proc._handle), ctypes.c_size_t(mask)))


# ---------------------------------------------------------------------------- one local ComfyUI (user decision 2026-12-03)
# MatteDesk-dev issue 18: Comfy Desktop served on 8000, config said 8189 -> the autostart saw "nothing" and started a
# second server of the SAME install (same .venv, custom_nodes, models, GPU: locked logs / cv2.pyd, double VRAM).
# Rule: a ComfyUI already running (or starting) on this computer is used, never a second one started next to it.
# Its port is adopted into config.local.json; a running ComfyUI of ANOTHER install is not started next to either.

PORT_LISTENERS: List[Callable[[int], None]] = []   # app.py: refresh its cached ComfyClient after a port change


def _save_port(port: int) -> None:
    from engine.config import write_local_active
    write_local_active({"comfy_port": int(port)})


def adopt_port(cfg: Dict[str, Any], port: int) -> Dict[str, Any]:
    """Make `port` MatteDesk's ComfyUI port (config.local.json of the active profile + listeners). Returns cfg updated."""
    port = int(port)
    if int(cfg.get("comfy_port") or 8188) != port:
        _save_port(port)
        for fn in list(PORT_LISTENERS):
            try:
                fn(port)
            except Exception:  # noqa: BLE001 – a listener never breaks the start
                pass
    return {**cfg, "comfy_port": port}


# --- who owns the process (user decision 2026-12-03: robust whatever the settings) -----------------------------------
# MatteDesk manages (closes / starts again) ONLY a ComfyUI server it started itself: its PID + start time are kept in
# OWNED_FILE (survives a MatteDesk restart, a reused PID does not match). Any other ComfyUI – Comfy Desktop's, one
# started by hand, a remote one – is external: MatteDesk only connects to it.
OWNED_FILE = Path(__file__).resolve().parents[1] / ".comfy_owned.json"
# Comfy Desktop 2 / the older ComfyUI Desktop app (Electron: main and helper processes share the name). Desktop 2 with
# onAppClose = quit (default) has no process while it is closed, so a running one = the app is open and owns ComfyUI.
DESKTOP_APP_NAMES = ("comfy desktop.exe", "comfyui.exe")


def _psutil():
    try:
        import psutil
        return psutil
    except ImportError:
        return None


def _record_owned(proc: Any, port: Optional[int], comfy_dir: str, how: str) -> None:
    import json
    pid = getattr(proc, "pid", None)
    if not isinstance(pid, int):
        return
    ps = _psutil()
    try:
        ct = ps.Process(pid).create_time() if ps else None
    except Exception:  # noqa: BLE001
        ct = None
    try:
        OWNED_FILE.write_text(json.dumps({"pid": pid, "create_time": ct, "port": port, "comfy_dir": comfy_dir,
                                          "how": how, "at": time.time()}), encoding="utf-8")
    except OSError:
        pass


def clear_owned() -> None:
    try:
        OWNED_FILE.unlink(missing_ok=True)
    except OSError:
        pass


def owned() -> Optional[Dict[str, Any]]:
    """The ComfyUI server MatteDesk started, while it still runs: {pid, port, comfy_dir, how, …}; None otherwise
    (no record, or the process is gone / the PID now belongs to another process -> the record is dropped)."""
    import json
    try:
        o = json.loads(OWNED_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    ps = _psutil()
    try:
        p = ps.Process(int(o["pid"])) if ps else None
        if p is None or (o.get("create_time") and abs(p.create_time() - float(o["create_time"])) > 1.0):
            raise LookupError
    except Exception:  # noqa: BLE001 – gone, reused or unreadable: not ours any more
        clear_owned()
        return None
    return o


def is_owned_pid(pid: Optional[int]) -> bool:
    """`pid` is the server MatteDesk started or one of its children (the .venv python launcher starts the real one)."""
    o = owned()
    if not o or not pid:
        return False
    if int(pid) == int(o["pid"]):
        return True
    ps = _psutil()
    try:
        return any(par.pid == int(o["pid"]) for par in ps.Process(int(pid)).parents()) if ps else False
    except Exception:  # noqa: BLE001
        return False


def desktop_app_running() -> bool:
    """Comfy Desktop (or the older ComfyUI Desktop app) is open on this computer."""
    ps = _psutil()
    if ps is None:
        return False
    for p in ps.process_iter(["name"]):
        try:
            if (p.info.get("name") or "").lower() in DESKTOP_APP_NAMES:
                return True
        except Exception:  # noqa: BLE001
            continue
    return False


DESKTOP_OWNS = ("Comfy Desktop jest otwarty – to on uruchamia ComfyUI. Uruchom instalację w Comfy Desktop, "
                "MatteDesk połączy się z nią sam.")


def start_blockers(cfg: Dict[str, Any]) -> Optional[str]:
    """Why MatteDesk must not start a ComfyUI server now (None = it may): Comfy Desktop is open (it owns the install),
    or our port accepts connections without answering (a ComfyUI busy computing is not a closed one)."""
    if str(cfg.get("comfy_flavor") or "desktop").lower() == "desktop" and desktop_app_running():
        return DESKTOP_OWNS
    if comfy_probe(cfg) == "busy":
        return (f"Port {int(cfg.get('comfy_port') or 8188)} przyjmuje połączenia, ale ComfyUI nie odpowiada (może liczy) – "
                "MatteDesk nie uruchamia drugiego. Poczekaj albo sprawdź okno ComfyUI.")
    return None


def _comfy_processes() -> List[Dict[str, Any]]:
    """Local `python … main.py` processes: [{pid, comfy_dir, ports (listening)}]. psutil; [] without it."""
    try:
        import psutil
    except ImportError:
        return []
    out: List[Dict[str, Any]] = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if not (p.info.get("name") or "").lower().startswith("python"):
                continue
            cmd = p.info.get("cmdline") or []
            main = next((a for a in cmd if a.replace("\\", "/").lower().endswith("main.py")), None)
            if not main:
                continue
            d = Path(main).parent if Path(main).is_absolute() else Path(p.cwd())
            conns = getattr(p, "net_connections", None) or p.connections
            ports = sorted({c.laddr.port for c in conns(kind="tcp") if c.status == psutil.CONN_LISTEN and c.laddr})
            out.append({"pid": p.pid, "comfy_dir": str(d), "ports": ports})
        except (psutil.Error, OSError, ValueError):
            continue
    return out


def _alive_ports(cfg: Dict[str, Any], ports: List[int]) -> List[int]:
    """Which of `ports` answer /system_stats on this computer (in parallel: a refused localhost port costs ~2 s)."""
    if not ports:
        return []
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=min(8, len(ports))) as ex:
        res = list(ex.map(lambda p: comfy_alive({**cfg, "comfy_port": p}, timeout=1.5), ports))
    return [p for p, ok in zip(ports, res) if ok]


def find_running(cfg: Dict[str, Any], procs: Optional[List[Dict[str, Any]]] = None,
                 alive: Optional[Callable[[List[int]], List[int]]] = None) -> Optional[Dict[str, Any]]:
    """A local ComfyUI other than on the configured port: {port, pid, comfy_dir, same} (same = this install: True /
    other install: False / unknown: None), or {starting: True, pid, comfy_dir} for a process of this install that does
    not answer yet; None = none. Only for a local comfy_host (a remote ComfyUI is never started by MatteDesk anyway)."""
    if str(cfg.get("comfy_host") or "127.0.0.1").lower() not in _LOCAL_HOSTS:
        return None
    from engine.comfy_portable import PROBE_PORTS
    procs = _comfy_processes() if procs is None else procs
    alive = alive or (lambda ports: _alive_ports(cfg, ports))
    own = int(cfg.get("comfy_port") or 8188)
    want = _norm(cfg["comfy_dir"]) if cfg.get("comfy_dir") else ""
    cands: List[int] = []
    for p in [*(pt for pr in procs for pt in pr.get("ports", [])), *PROBE_PORTS]:
        if p != own and p not in cands:
            cands.append(p)
    hits = []
    for port in alive(cands):
        pr = next((x for x in procs if port in x.get("ports", [])), None)
        d = (pr or {}).get("comfy_dir") or ""
        same = (_norm(d) == want) if (d and want) else None
        hits.append({"port": port, "pid": (pr or {}).get("pid"), "comfy_dir": d, "same": same})
    if hits:
        return sorted(hits, key=lambda h: {True: 0, None: 1, False: 2}[h["same"]])[0]
    mine = [x for x in procs if want and _norm(x.get("comfy_dir") or "") == want]
    if mine:
        return {"starting": True, "pid": mine[0]["pid"], "comfy_dir": mine[0]["comfy_dir"]}
    return None


def _finder_on() -> bool:
    return os.environ.get("MD_COMFY_SCAN", "1") != "0"   # tests: off unless a test passes its own finder


def start_comfy(cfg: Dict[str, Any], wait_s: float = 240.0, popen=subprocess.Popen,
                finder: Optional[Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]] = None,
                blockers: Optional[Callable[[Dict[str, Any]], Optional[str]]] = None) -> Dict[str, Any]:
    """Start ComfyUI (if not running) and wait in a background thread until it answers. Returns the state at once.
    A ComfyUI already running / starting on this computer is used instead (its port adopted), never a second one."""
    if finder is None and _finder_on():
        finder = find_running
    if blockers is None and _finder_on():
        blockers = start_blockers
    with _LOCK:
        if STATE.get("state") == "starting":
            return dict(STATE)
        if comfy_alive(cfg):
            STATE.clear()
            STATE.update(state="running", how="już działał", since=time.time())
            return dict(STATE)
        found = finder(cfg) if finder else None
        if found and found.get("port") and found.get("same") is not False:
            adopt_port(cfg, found["port"])
            STATE.clear()
            STATE.update(state="running", how=f"już działał na porcie {found['port']}", since=time.time(),
                         adopted_port=found["port"], pid=found.get("pid"))
            return dict(STATE)
        if found and found.get("port"):
            STATE.clear()
            STATE.update(state="failed", since=time.time(), other=found,
                         error=f"Na porcie {found['port']} działa inny ComfyUI ({found['comfy_dir']}) – MatteDesk nie "
                               f"uruchamia drugiego obok. Wybierz go w Doktorze („Używany ComfyUI”) albo go zamknij.")
            return dict(STATE)
        if found and found.get("starting"):
            STATE.clear()
            STATE.update(state="starting", how=f"ComfyUI już się uruchamia (PID {found['pid']})", since=time.time(),
                         pid=found["pid"])
            result = dict(STATE)

            def _wait_other():   # the ComfyUI being started by someone else: wait for its port, then use it
                t0 = time.time()
                while time.time() - t0 < wait_s:
                    time.sleep(2.0)
                    if comfy_alive(cfg):
                        STATE.update(state="running", took_s=round(time.time() - t0))
                        return
                    f = finder(cfg)
                    if f and f.get("port") and f.get("same") is not False:
                        adopt_port(cfg, f["port"])
                        STATE.update(state="running", how=f"już działał na porcie {f['port']}", adopted_port=f["port"],
                                     took_s=round(time.time() - t0))
                        return
                    if not f:   # the other start died: nothing of this install left – the user starts it again
                        break
                STATE.update(state="failed", error=f"ComfyUI (PID {found['pid']}) nie odpowiada po "
                                                   f"{time.time() - t0:.0f} s – sprawdź jego okno.")
            threading.Thread(target=_wait_other, daemon=True).start()
            return result
        why = None
        if str(cfg.get("comfy_host") or "127.0.0.1").lower() not in _LOCAL_HOSTS:
            why = f"ComfyUI działa na innym komputerze ({cfg.get('comfy_host')}) – uruchom go tam."
        elif blockers:
            why = blockers(cfg)
        if why:   # not a failure of ours: someone else owns ComfyUI / it is busy – never a second server
            STATE.clear()
            STATE.update(state="blocked", error=why, since=time.time())
            return dict(STATE)
        try:
            argv, cwd, how = _launch_cmd(cfg)
            port = _arg_port(argv)
            if port:   # Desktop 2: the install's own port wins – it becomes ours, so we wait on the right one
                cfg = adopt_port(cfg, port)
            console = how != HOW_DESKTOP   # our own `python main.py`: a console window with its log
            flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0) if console else \
                getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            proc = popen(argv, cwd=cwd, creationflags=flags, stdout=None if console else subprocess.DEVNULL,
                         stderr=None if console else subprocess.DEVNULL)
            if console:   # our own server process (the Desktop app runs its own: not ours)
                _record_owned(proc, port or int(cfg.get("comfy_port") or 8188), str(cwd), how)
            mask = _affinity_mask(cfg) if console else 0
            pinned = bool(mask) and _set_affinity(proc, mask)
        except Exception as e:
            STATE.clear()
            STATE.update(state="failed", error=str(e), since=time.time())
            return dict(STATE)
        STATE.clear()
        STATE.update(state="starting", how=how, since=time.time())
        if mask:
            STATE["affinity"] = f"{mask:X}" if pinned else f"{mask:X} – nie ustawiono"

    def _wait():
        t0 = time.time()
        while time.time() - t0 < wait_s:
            time.sleep(2.0)
            if comfy_alive(cfg):
                STATE.update(state="running", took_s=round(time.time() - t0))
                return
        STATE.update(state="failed", error=f"{STATE.get('how', 'ComfyUI')} nie odpowiada po {wait_s:.0f} s "
                                           f"(sprawdź jego okno; port w config = {cfg.get('comfy_port')}).")
    result = dict(STATE)   # "starting" – taken before the waiting thread can change it
    threading.Thread(target=_wait, daemon=True).start()
    return result


def autostart(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """At MatteDesk start: launch ComfyUI unless switched off or already running."""
    if not cfg.get("comfy_autostart", True):
        return {"state": "idle", "autostart": False}
    return start_comfy(cfg)


# ---------------------------------------------------------------------------- lost connection: probe + "Reload ComfyUI"
# The UI keeps a banner up while ComfyUI is gone (user request 2026-10-23); its button kills a hung ComfyUI listening on
# our port and starts the chosen one again. Only a local ComfyUI – a remote one (second PC) is restarted over there.

_LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1", "0.0.0.0", "")
_COMFY_EXES = ("python", "comfy")   # process names we may close (python*.exe, ComfyUI*.exe, Comfy Desktop*.exe)


def comfy_probe(cfg: Dict[str, Any], timeout: float = 2.0) -> str:
    """'up' (answers), 'down' (connection refused: closed / crashed) or 'busy' (accepts, no answer in time: busy or hung).
    A bare TCP connect first: Windows refuses a closed localhost port only after ~2 s of SYN retries, so an HTTP timeout
    alone cannot tell "down" from "busy"; a listening socket is accepted by the kernel even when ComfyUI hangs."""
    import socket
    host = str(cfg.get("comfy_host") or "127.0.0.1")
    try:
        socket.create_connection((host, int(cfg.get("comfy_port") or 8188)), timeout=max(timeout, 4.0)).close()
    except OSError:
        return "down"
    try:
        with urllib.request.urlopen(urllib.request.Request(comfy_url(cfg) + "/system_stats",
                                                           headers={"User-Agent": "MatteDesk"}), timeout=timeout) as r:
            return "up" if r.status == 200 else "busy"
    except Exception:
        return "busy"


def _refuse_not_comfy(name: str, pid: int) -> None:
    if not any(t in name.lower() for t in _COMFY_EXES):
        raise RuntimeError(f"Port ComfyUI zajmuje proces „{name}” (PID {pid}) – to nie ComfyUI, nie zamykam go.")


def _kill_tree_taskkill(pid: int, run: Optional[Callable[..., Any]] = None) -> str:
    """Windows without psutil (a .venv made before psutil was required – start_v*.bat installs requirements only on the
    first start): the name from `tasklist`, then `taskkill /T /F` (the process and its children)."""
    run = run or subprocess.run
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    out = run(["tasklist", "/FI", f"PID eq {int(pid)}", "/FO", "CSV", "/NH"], capture_output=True, text=True,
              timeout=20, creationflags=flags)
    line = (out.stdout or "").strip().splitlines()
    name = line[0].split('","')[0].strip('"') if line and line[0].startswith('"') else ""
    if not name:
        raise RuntimeError(f"Nie znaleziono procesu PID {pid} zajmującego port ComfyUI.")
    _refuse_not_comfy(name, pid)
    r = run(["taskkill", "/PID", str(int(pid)), "/T", "/F"], capture_output=True, text=True, timeout=30, creationflags=flags)
    if r.returncode:
        raise RuntimeError(f"Nie udało się zamknąć {name} (PID {pid}): {(r.stderr or r.stdout or '').strip()[-200:]}")
    return name


def _kill_tree(pid: int, wait_s: float = 10.0) -> str:
    """Close process `pid` and its children (psutil; taskkill on Windows without it). Returns its name; RuntimeError
    when it is not a ComfyUI process."""
    try:
        import psutil
    except ImportError:
        if os.name == "nt":
            return _kill_tree_taskkill(pid)
        raise RuntimeError("Brak modułu psutil – nie mogę zamknąć zawieszonego ComfyUI (pip install psutil).")
    p = psutil.Process(pid)
    name = p.name()
    _refuse_not_comfy(name, pid)
    procs = p.children(recursive=True) + [p]
    for c in procs:
        try:
            c.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(procs, timeout=wait_s)
    return name


def reload_comfy(cfg: Dict[str, Any], force: bool = False, probe=None, pid_finder=None, killer=None, starter=None,
                 owner=None) -> Dict[str, Any]:
    """'Przeładuj ComfyUI' (user decision 2026-12-03: busy is not dead, someone else's process is untouchable):
    - answers -> left alone;
    - closed (port refused) -> started again (start_comfy: never next to a running / Desktop-owned ComfyUI);
    - accepts but silent (busy computing or hung) -> closed ONLY when MatteDesk started it and the user confirmed
      (`force`); without `force` the state `busy` + PID asks for that confirmation; a process MatteDesk did not start
      (Comfy Desktop's, started by hand) is never closed – RuntimeError tells where to restart it.
    Returns the launch state (the UI polls GET /api/comfy/launch)."""
    from engine.sysinfo import pid_on_port
    probe, pid_finder = probe or comfy_probe, pid_finder or pid_on_port
    killer, starter, owner = killer or _kill_tree, starter or start_comfy, owner or is_owned_pid
    if STATE.get("state") == "starting":
        return dict(STATE)
    host = str(cfg.get("comfy_host") or "127.0.0.1").lower()
    if host not in _LOCAL_HOSTS:
        raise RuntimeError(f"ComfyUI działa na innym komputerze ({host}) – zrestartuj go tam.")
    st = probe(cfg)
    if st == "up":
        STATE.clear()
        STATE.update(state="running", how="już działał", since=time.time())
        return dict(STATE)
    if st == "down":
        return starter(cfg)
    port = int(cfg.get("comfy_port") or 8188)
    pid = pid_finder(port)
    if not pid or not owner(pid):
        who = f" (PID {pid})" if pid else ""
        raise RuntimeError(f"ComfyUI na porcie {port}{who} przyjmuje połączenia, ale nie odpowiada – może liczy. MatteDesk "
                           "go nie uruchamiał, więc go nie zamyka: poczekaj albo zrestartuj go tam, gdzie działa "
                           "(Comfy Desktop / jego okno).")
    if not force:
        return {"state": "busy", "pid": pid, "owned": True}
    killed = killer(pid)
    clear_owned()
    res = starter(cfg)
    res["killed"] = f"{killed} (PID {pid})"
    return res


# ---------------------------------------------------------------------------- Comfy Desktop opened later: give way
# MatteDesk started the Desktop install's server (Desktop was closed); the user then opens Comfy Desktop, which needs
# the same port and database (MatteDesk-dev issue 18 follow-up). Our server is closed as soon as nothing computes on it,
# and the Desktop's own server (same install, same port) is used from then on. While something computes: wait.

def handover_tick(cfg: Dict[str, Any], idle: Callable[[], bool], app_running=None, killer=None) -> Optional[str]:
    """One check (app.py runs it every few seconds): None (nothing to do) | 'waiting' (Desktop open, ours computes) |
    'handed' (our server closed for Comfy Desktop)."""
    app_running, killer = app_running or desktop_app_running, killer or _kill_tree
    o = owned()
    if not o or o.get("how") != HOW_DESKTOP2 or not app_running():
        if STATE.get("handover") == "waiting":
            STATE.pop("handover", None)
        return None
    if not idle():
        STATE["handover"] = "waiting"
        return "waiting"
    try:
        killer(int(o["pid"]))
    except Exception:  # noqa: BLE001 – already gone
        pass
    clear_owned()
    STATE.clear()
    STATE.update(state="idle", handover="handed", since=time.time())
    return "handed"
