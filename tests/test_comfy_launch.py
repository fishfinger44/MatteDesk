# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""ComfyUI autostart with MatteDesk: the ComfyUI chosen in the Doctor (Comfy Desktop 2 headless / Desktop app / git).
Synthetic only: fake install folders, popen mocked – ComfyUI is never launched."""

import json
import time

import pytest

from engine import comfy_launch as cl


def _reset():
    cl.STATE.clear()
    cl.STATE["state"] = "idle"


@pytest.fixture
def no_desktop2(tmp_path, monkeypatch):
    """No Comfy Desktop 2 on this 'machine' (the real %APPDATA% / %LOCALAPPDATA% must not leak into the tests)."""
    monkeypatch.setenv("APPDATA", str(tmp_path / "empty_roaming"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "empty_local"))


def _fake_desktop2(tmp_path, launch_args="--enable-manager", inst_id="inst-1", name="ComfyUI", last=1000):
    """Desktop 2 layout: Roaming/Comfy Desktop/{settings,installations}.json + instance-model-paths/<id>.yaml,
    Local/Comfy-Desktop/ComfyUI-Installs/<name>/ComfyUI/{main.py,.venv/Scripts/python.exe}, ComfyUI-Shared/{input,output}."""
    ad, la = tmp_path / "Roaming", tmp_path / "Local"
    root, shared = ad / "Comfy Desktop", la / "Comfy-Desktop" / "ComfyUI-Shared"
    inst_path = la / "Comfy-Desktop" / "ComfyUI-Installs" / name
    comfy = inst_path / "ComfyUI"
    (comfy / ".venv" / "Scripts").mkdir(parents=True)
    (comfy / ".venv" / "Scripts" / "python.exe").write_bytes(b"")
    (comfy / "main.py").write_text("")
    (root / "instance-model-paths").mkdir(parents=True, exist_ok=True)
    (root / "instance-model-paths" / f"{inst_id}.yaml").write_text("comfy.desktop_0:\n  base_path: 'x'\n")
    for d in ("input", "output", "models"):
        (shared / d).mkdir(parents=True, exist_ok=True)
    (root / "settings.json").write_text(json.dumps({
        "modelsDirs": [str(shared / "models")], "inputDir": str(shared / "input"), "outputDir": str(shared / "output"),
        "installDir": str(la / "Comfy-Desktop" / "ComfyUI-Installs")}))
    insts = json.loads((root / "installations.json").read_text()) if (root / "installations.json").exists() else []
    insts += [{"id": inst_id, "name": name, "installPath": str(inst_path), "sourceId": "standalone",
               "status": "installed", "launchArgs": launch_args, "lastLaunchedAt": last},
              {"id": "inst-cloud", "name": "Comfy Cloud", "sourceId": "cloud", "status": "installed"}]
    (root / "installations.json").write_text(json.dumps(insts))
    return ad, la, comfy, shared


def test_desktop_app_is_started_when_comfy_is_down(tmp_path, monkeypatch, no_desktop2):
    """Older ComfyUI Desktop (no Desktop 2 install): the app is started, it runs its own server."""
    _reset()
    exe = tmp_path / "Comfy Desktop.exe"
    exe.write_bytes(b"")
    started = []
    alive = iter([False] + [True] * 50)
    monkeypatch.setattr(cl, "comfy_alive", lambda cfg, timeout=1.5: next(alive))
    monkeypatch.setattr(cl.time, "sleep", lambda s: None)
    st = cl.start_comfy({"comfy_flavor": "desktop", "comfy_desktop_exe": str(exe)},
                        popen=lambda argv, **k: started.append(argv))
    assert st["state"] == "starting" and started == [[str(exe)]] and st["how"] == "ComfyUI Desktop"
    for _ in range(100):
        if cl.STATE["state"] != "starting":
            break
        time.sleep(0.01)
    assert cl.STATE["state"] == "running"


def test_desktop2_install_found_like_desktop_runs_it(tmp_path):
    ad, la, comfy, shared = _fake_desktop2(tmp_path)
    inst = cl.desktop2_install({}, appdata=str(ad), localappdata=str(la))
    assert inst["comfy_dir"] == comfy and inst["python"] == comfy / ".venv" / "Scripts" / "python.exe"
    assert inst["yaml"].name == "inst-1.yaml" and inst["id"] == "inst-1"
    assert inst["input_dir"] == str(shared / "input") and inst["output_dir"] == str(shared / "output")
    assert inst["launch_args"] == ["--enable-manager"]


def test_desktop2_started_headless_with_port_yaml_and_shared_dirs(tmp_path, monkeypatch):
    """Desktop 2 waits for a click in its launcher -> MatteDesk starts the install's own python main.py (no app)."""
    _reset()
    ad, la, comfy, shared = _fake_desktop2(tmp_path)
    monkeypatch.setenv("APPDATA", str(ad))
    monkeypatch.setenv("LOCALAPPDATA", str(la))
    monkeypatch.setattr(cl, "desktop_exe", lambda cfg: pytest.fail("the Desktop 2 app must not be launched"))
    started = []
    alive = iter([False] + [True] * 50)
    monkeypatch.setattr(cl, "comfy_alive", lambda cfg, timeout=1.5: next(alive))
    monkeypatch.setattr(cl.time, "sleep", lambda s: None)
    st = cl.start_comfy({"comfy_flavor": "desktop", "comfy_port": 8188, "comfy_host": "127.0.0.1"},
                        popen=lambda argv, cwd=None, creationflags=0, **k: started.append((argv, cwd, creationflags)))
    assert st["state"] == "starting" and st["how"] == cl.HOW_DESKTOP2
    argv, cwd, flags = started[0]
    assert cwd == str(comfy)
    assert argv[:4] == [str(comfy / ".venv" / "Scripts" / "python.exe"), "-s", "main.py", "--enable-manager"]
    assert argv[argv.index("--extra-model-paths-config") + 1].endswith("inst-1.yaml")
    assert argv[argv.index("--input-directory") + 1] == str(shared / "input")
    assert argv[argv.index("--output-directory") + 1] == str(shared / "output")
    assert argv[-4:] == ["--listen", "127.0.0.1", "--port", "8188"]   # last: wins over the install's launchArgs
    assert flags == getattr(cl.subprocess, "CREATE_NEW_CONSOLE", 0)    # own console window with the log
    for _ in range(100):
        if cl.STATE["state"] != "starting":
            break
        time.sleep(0.01)
    assert cl.STATE["state"] == "running"


def test_desktop2_picks_comfy_dir_from_config_else_last_launched(tmp_path):
    ad, la, old, _ = _fake_desktop2(tmp_path, inst_id="inst-old", name="Old", last=100)
    _, _, new, _ = _fake_desktop2(tmp_path, inst_id="inst-new", name="New", last=900)
    assert cl.desktop2_install({}, str(ad), str(la))["comfy_dir"] == new
    chosen = cl.desktop2_install({"comfy_dir": str(old)}, str(ad), str(la))
    assert chosen["comfy_dir"] == old and chosen["yaml"].name == "inst-old.yaml"


def test_desktop2_install_without_venv_or_json(tmp_path):
    """No .venv -> not startable headless (falls back to the app); an install missing from installations.json
    is still found in installDir."""
    ad, la, comfy, _ = _fake_desktop2(tmp_path)
    (comfy / ".venv" / "Scripts" / "python.exe").unlink()
    assert cl.desktop2_install({}, str(ad), str(la)) is None
    (comfy / ".venv" / "Scripts" / "python.exe").write_bytes(b"")
    (ad / "Comfy Desktop" / "installations.json").unlink()
    inst = cl.desktop2_install({}, str(ad), str(la))
    assert inst["comfy_dir"] == comfy and inst["launch_args"] == [] and inst["yaml"].name == "inst-1.yaml"
    assert cl.desktop2_install({}, "", "") is None


def test_cpu_affinity_applied_to_own_console_launch(tmp_path, monkeypatch):
    _reset()
    ad, la, _, _ = _fake_desktop2(tmp_path)
    monkeypatch.setenv("APPDATA", str(ad))
    monkeypatch.setenv("LOCALAPPDATA", str(la))
    monkeypatch.setattr(cl, "comfy_alive", lambda cfg, timeout=1.5: False)
    monkeypatch.setattr(cl.threading, "Thread", lambda **k: type("T", (), {"start": lambda self: None})())
    pinned = []
    monkeypatch.setattr(cl, "_set_affinity", lambda proc, mask: pinned.append((proc, mask)) or True)
    st = cl.start_comfy({"comfy_flavor": "desktop", "comfy_cpu_affinity": "FFFFF0FF"}, popen=lambda argv, **k: "proc")
    assert pinned == [("proc", 0xFFFFF0FF)] and st["affinity"] == "FFFFF0FF"
    assert cl._affinity_mask({}) == 0 and cl._affinity_mask({"comfy_cpu_affinity": "zzz"}) == 0


def test_git_comfy_started_with_main_py_and_port(tmp_path, monkeypatch):
    _reset()
    (tmp_path / "main.py").write_text("")
    started = []
    monkeypatch.setattr(cl, "comfy_alive", lambda cfg, timeout=1.5: False)
    monkeypatch.setattr(cl.threading, "Thread", lambda **k: type("T", (), {"start": lambda self: None})())
    st = cl.start_comfy({"comfy_flavor": "git", "comfy_dir": str(tmp_path), "comfy_port": 8190},
                        popen=lambda argv, cwd=None, **k: started.append((argv, cwd)))
    assert st["how"] == "ComfyUI z gita"
    argv, cwd = started[0]
    assert argv[1:] == ["main.py", "--port", "8190"] and cwd == str(tmp_path)


def test_no_launch_when_running_or_switched_off(monkeypatch):
    _reset()
    monkeypatch.setattr(cl, "comfy_alive", lambda cfg, timeout=1.5: True)
    assert cl.start_comfy({"comfy_flavor": "desktop"}, popen=lambda *a, **k: 1 / 0)["state"] == "running"
    _reset()
    assert cl.autostart({"comfy_autostart": False})["autostart"] is False


def test_missing_desktop_app_is_a_readable_failure(monkeypatch, no_desktop2):
    _reset()
    monkeypatch.setattr(cl, "comfy_alive", lambda cfg, timeout=1.5: False)
    monkeypatch.setattr(cl, "desktop_exe", lambda cfg: None)
    st = cl.start_comfy({"comfy_flavor": "desktop"}, popen=lambda *a, **k: 1 / 0)
    assert st["state"] == "failed" and "Comfy Desktop" in st["error"]


# ---------------------------------------------------------------------------- "Przeładuj ComfyUI" (banner, 2026-10-23)

def test_reload_kills_our_hung_comfy_only_after_confirmation(monkeypatch):
    """Busy is not dead (2026-12-03): our silent server first answers `busy` (the UI asks), closed only with force."""
    _reset()
    monkeypatch.setattr(cl, "clear_owned", lambda: None)
    killed, started = [], []
    kw = dict(probe=lambda cfg: "busy", pid_finder=lambda port: 4242, owner=lambda pid: True,
              killer=lambda pid: killed.append(pid) or "python.exe",
              starter=lambda cfg: started.append(cfg) or {"state": "starting"})
    res = cl.reload_comfy({"comfy_port": 8001}, **kw)
    assert res == {"state": "busy", "pid": 4242, "owned": True} and killed == [] and started == []
    res = cl.reload_comfy({"comfy_port": 8001}, force=True, **kw)
    assert killed == [4242] and len(started) == 1
    assert res["state"] == "starting" and res["killed"] == "python.exe (PID 4242)"


def test_reload_never_closes_a_process_matte_desk_did_not_start():
    _reset()
    with pytest.raises(RuntimeError, match="nie uruchamiał"):
        cl.reload_comfy({"comfy_port": 8000}, force=True, probe=lambda cfg: "busy", pid_finder=lambda port: 999,
                        owner=lambda pid: False, killer=lambda pid: pytest.fail("someone else's process"),
                        starter=lambda cfg: pytest.fail("no start"))


def test_reload_crashed_comfy_just_starts():
    _reset()
    res = cl.reload_comfy({}, probe=lambda cfg: "down", pid_finder=lambda port: None,
                          killer=lambda pid: pytest.fail("nothing to kill"), starter=lambda cfg: {"state": "starting"})
    assert res == {"state": "starting"}


def test_reload_leaves_answering_or_remote_comfy_alone():
    _reset()
    res = cl.reload_comfy({}, probe=lambda cfg: "up", pid_finder=lambda port: pytest.fail("no kill"),
                          starter=lambda cfg: pytest.fail("no start"))
    assert res["state"] == "running"
    with pytest.raises(RuntimeError, match="innym komputerze"):
        cl.reload_comfy({"comfy_host": "192.168.1.20"}, probe=lambda cfg: "down")


def test_kill_tree_refuses_a_process_that_is_not_comfy(monkeypatch):
    psutil = pytest.importorskip("psutil")

    class P:
        def name(self):
            return "nginx.exe"
    monkeypatch.setattr(psutil, "Process", lambda pid: P())
    with pytest.raises(RuntimeError, match="nie ComfyUI"):
        cl._kill_tree(123)


def test_kill_tree_without_psutil_uses_taskkill():
    """A .venv made before psutil was required: tasklist gives the name, taskkill /T /F closes the tree; not-ComfyUI is
    refused before anything is killed."""
    from types import SimpleNamespace as NS
    calls = []

    def run(name):
        def r(cmd, **kw):
            calls.append(cmd[0])
            return NS(stdout=f'"{name}","4242","Console","1","1 000 K"' + chr(10), stderr="", returncode=0)
        return r
    assert cl._kill_tree_taskkill(4242, run=run("python.exe")) == "python.exe"
    assert calls == ["tasklist", "taskkill"]
    calls.clear()
    with pytest.raises(RuntimeError, match="nie ComfyUI"):
        cl._kill_tree_taskkill(4242, run=run("nginx.exe"))
    assert calls == ["tasklist"]


def test_probe_tells_refused_from_silent():
    import socket
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(1)   # accepts, never answers -> busy
    try:
        assert cl.comfy_probe({"comfy_port": port}, timeout=0.5) == "busy"
    finally:
        srv.close()
    assert cl.comfy_probe({"comfy_port": port}, timeout=0.5) == "down"


# ---------------------------------------------------------------------------- one local ComfyUI (issue 18, 2026-12-03)

def _adopt_spy(monkeypatch):
    saved = []
    monkeypatch.setattr(cl, "_save_port", lambda port: saved.append(port))
    return saved


def test_running_comfy_on_other_port_is_used_not_a_second_started(monkeypatch):
    """Comfy Desktop serves on 8000, config says 8189: no new server – the running one's port is adopted."""
    _reset()
    saved = _adopt_spy(monkeypatch)
    heard = []
    monkeypatch.setattr(cl, "PORT_LISTENERS", [heard.append])
    monkeypatch.setattr(cl, "comfy_alive", lambda cfg, timeout=1.5: False)
    found = {"port": 8000, "pid": 77, "comfy_dir": "D:/C/ComfyUI", "same": True}
    st = cl.start_comfy({"comfy_flavor": "desktop", "comfy_port": 8189}, popen=lambda *a, **k: pytest.fail("no start"),
                        finder=lambda cfg: found)
    assert st["state"] == "running" and st["adopted_port"] == 8000 and "8000" in st["how"]
    assert saved == [8000] and heard == [8000]


def test_other_install_running_is_not_joined_by_a_second(monkeypatch):
    _reset()
    saved = _adopt_spy(monkeypatch)
    monkeypatch.setattr(cl, "comfy_alive", lambda cfg, timeout=1.5: False)
    st = cl.start_comfy({"comfy_port": 8189}, popen=lambda *a, **k: pytest.fail("no start"),
                        finder=lambda cfg: {"port": 8188, "pid": 5, "comfy_dir": "E:/other", "same": False})
    assert st["state"] == "failed" and "8188" in st["error"] and "E:/other" in st["error"] and saved == []


def test_comfy_of_this_install_still_starting_is_waited_for(monkeypatch):
    """Desktop started its server a moment before MatteDesk: no second one, its port is taken once it answers."""
    _reset()
    saved = _adopt_spy(monkeypatch)
    real_sleep, clock = time.sleep, time.monotonic   # cl.time IS time: patching it would make the wait below spin
    monkeypatch.setattr(cl, "comfy_alive", lambda cfg, timeout=1.5: False)
    monkeypatch.setattr(cl.time, "sleep", lambda s: None)
    answers = iter([{"starting": True, "pid": 9, "comfy_dir": "D:/C"},          # at start
                    {"starting": True, "pid": 9, "comfy_dir": "D:/C"},          # still loading nodes
                    {"port": 8000, "pid": 9, "comfy_dir": "D:/C", "same": True}])
    st = cl.start_comfy({"comfy_port": 8189}, popen=lambda *a, **k: pytest.fail("no start"),
                        finder=lambda cfg: next(answers))
    assert st["state"] == "starting" and "PID 9" in st["how"]
    end = clock() + 5.0   # the full suite loads the machine: a real deadline, not 200 spins
    while cl.STATE["state"] == "starting" and clock() < end:
        real_sleep(0.01)
    assert cl.STATE["state"] == "running" and cl.STATE["adopted_port"] == 8000 and saved == [8000]


def test_nothing_running_still_starts(tmp_path, monkeypatch):
    _reset()
    (tmp_path / "main.py").write_text("")
    monkeypatch.setattr(cl, "_save_port", lambda port: pytest.fail("same port: nothing to save"))
    monkeypatch.setattr(cl, "comfy_alive", lambda cfg, timeout=1.5: False)
    monkeypatch.setattr(cl.threading, "Thread", lambda **k: type("T", (), {"start": lambda self: None})())
    started = []
    st = cl.start_comfy({"comfy_flavor": "git", "comfy_dir": str(tmp_path), "comfy_port": 8190},
                        popen=lambda argv, **k: started.append(argv), finder=lambda cfg: None)
    assert st["state"] == "starting" and started[0][-2:] == ["--port", "8190"]


def test_desktop2_started_on_its_own_launch_args_port(tmp_path, monkeypatch):
    """The install's launchArgs say --port 8000: the headless server listens there (one --port) and it becomes ours."""
    _reset()
    saved = _adopt_spy(monkeypatch)
    ad, la, comfy, _ = _fake_desktop2(tmp_path, launch_args="--enable-manager --listen 0.0.0.0 --port 8000")
    monkeypatch.setenv("APPDATA", str(ad))
    monkeypatch.setenv("LOCALAPPDATA", str(la))
    monkeypatch.setattr(cl, "comfy_alive", lambda cfg, timeout=1.5: False)
    monkeypatch.setattr(cl.threading, "Thread", lambda **k: type("T", (), {"start": lambda self: None})())
    started = []
    cl.start_comfy({"comfy_flavor": "desktop", "comfy_port": 8189}, popen=lambda argv, **k: started.append(argv),
                   finder=lambda cfg: None)
    argv = started[0]
    assert argv[-2:] == ["--port", "8000"] and cl._arg_port(argv) == 8000 and saved == [8000]


def test_arg_port_reads_last_port():
    assert cl._arg_port(["main.py", "--port", "8000", "--listen", "x", "--port", "8189"]) == 8189
    assert cl._arg_port(["--port=8001"]) == 8001 and cl._arg_port(["--enable-manager"]) is None


def test_find_running_prefers_this_install_and_skips_own_port():
    procs = [{"pid": 1, "comfy_dir": "E:/other", "ports": [8188]},
             {"pid": 2, "comfy_dir": "D:/Comfy/ComfyUI", "ports": [8000]}]
    asked = []
    f = cl.find_running({"comfy_port": 8189, "comfy_dir": r"d:\Comfy\ComfyUI"}, procs=procs,
                        alive=lambda ports: asked.extend(ports) or [p for p in ports if p in (8000, 8188)])
    assert f == {"port": 8000, "pid": 2, "comfy_dir": "D:/Comfy/ComfyUI", "same": True}
    assert 8189 not in asked and asked[:2] == [8188, 8000]


def test_find_running_unknown_owner_is_used_and_starting_process_reported():
    f = cl.find_running({"comfy_port": 8189, "comfy_dir": "D:/C"}, procs=[], alive=lambda ports: [8000])
    assert f["port"] == 8000 and f["same"] is None
    f = cl.find_running({"comfy_port": 8189, "comfy_dir": "D:/C"}, procs=[{"pid": 3, "comfy_dir": "D:/C", "ports": []}],
                        alive=lambda ports: [])
    assert f == {"starting": True, "pid": 3, "comfy_dir": "D:/C"}
    assert cl.find_running({"comfy_port": 8189}, procs=[], alive=lambda ports: []) is None
    assert cl.find_running({"comfy_host": "192.168.1.5"}, procs=[], alive=lambda p: pytest.fail("remote")) is None


def test_reload_uses_comfy_running_on_another_port(monkeypatch):
    """'Przeładuj' with our port down but the install up elsewhere: nothing killed or started, the port adopted."""
    _reset()
    saved = _adopt_spy(monkeypatch)
    monkeypatch.setattr(cl, "comfy_alive", lambda cfg, timeout=1.5: False)
    res = cl.reload_comfy({"comfy_port": 8189}, probe=lambda cfg: "down", pid_finder=lambda port: None,
                          killer=lambda pid: pytest.fail("no kill"),
                          starter=lambda cfg: cl.start_comfy(cfg, popen=lambda *a, **k: pytest.fail("no start"),
                                                             finder=lambda c: {"port": 8000, "pid": 4, "comfy_dir": "",
                                                                               "same": None}))
    assert res["state"] == "running" and saved == [8000]


# ---------------------------------------------------------------------------- process owner (2026-12-03)

class _Proc:
    def __init__(self, pid, ct=100.0, parents=()):
        self.pid, self._ct, self._parents = pid, ct, parents

    def create_time(self):
        return self._ct

    def parents(self):
        return [_Proc(p) for p in self._parents]


class _FakePs:
    def __init__(self, procs, names=()):
        self.procs, self.names = procs, names

    def Process(self, pid):
        if pid not in self.procs:
            raise LookupError(pid)
        return self.procs[pid]

    def process_iter(self, attrs):
        return [type("P", (), {"info": {"name": n}})() for n in self.names]


def test_owned_record_survives_only_with_the_same_process(tmp_path, monkeypatch):
    monkeypatch.setattr(cl, "OWNED_FILE", tmp_path / "owned.json")
    ps = _FakePs({10: _Proc(10, ct=100.0), 11: _Proc(11, parents=(10,)), 12: _Proc(12)})
    monkeypatch.setattr(cl, "_psutil", lambda: ps)
    cl._record_owned(type("Popen", (), {"pid": 10})(), 8000, "D:/C", cl.HOW_DESKTOP2)
    assert cl.owned()["port"] == 8000
    assert cl.is_owned_pid(10) and cl.is_owned_pid(11) and not cl.is_owned_pid(12)   # the .venv launcher's child too
    ps.procs[10] = _Proc(10, ct=555.0)   # PID reused by another process
    assert cl.owned() is None and not (tmp_path / "owned.json").exists()


def test_started_server_is_recorded_as_ours(tmp_path, monkeypatch):
    _reset()
    monkeypatch.setattr(cl, "OWNED_FILE", tmp_path / "owned.json")
    monkeypatch.setattr(cl, "_psutil", lambda: _FakePs({77: _Proc(77)}))
    (tmp_path / "main.py").write_text("")
    monkeypatch.setattr(cl, "comfy_alive", lambda cfg, timeout=1.5: False)
    monkeypatch.setattr(cl.threading, "Thread", lambda **k: type("T", (), {"start": lambda self: None})())
    cl.start_comfy({"comfy_flavor": "git", "comfy_dir": str(tmp_path), "comfy_port": 8190},
                   popen=lambda argv, **k: type("Popen", (), {"pid": 77})(), finder=lambda c: None,
                   blockers=lambda c: None)
    assert cl.owned()["pid"] == 77 and cl.owned()["port"] == 8190


def test_desktop_app_open_blocks_a_start(monkeypatch):
    _reset()
    monkeypatch.setattr(cl, "_psutil", lambda: _FakePs({}, names=["explorer.exe", "Comfy Desktop.exe"]))
    assert cl.desktop_app_running()
    monkeypatch.setattr(cl, "comfy_probe", lambda cfg: "down")
    assert cl.start_blockers({"comfy_flavor": "desktop"}) == cl.DESKTOP_OWNS
    assert cl.start_blockers({"comfy_flavor": "git"}) is None   # another install: Desktop does not own it
    monkeypatch.setattr(cl, "comfy_alive", lambda cfg, timeout=1.5: False)
    st = cl.start_comfy({"comfy_flavor": "desktop"}, popen=lambda *a, **k: pytest.fail("no start"),
                        finder=lambda c: None, blockers=cl.start_blockers)
    assert st["state"] == "blocked" and "Comfy Desktop" in st["error"]


def test_busy_port_blocks_a_start(monkeypatch):
    _reset()
    monkeypatch.setattr(cl, "_psutil", lambda: _FakePs({}, names=[]))
    monkeypatch.setattr(cl, "comfy_probe", lambda cfg: "busy")
    assert "nie odpowiada" in cl.start_blockers({"comfy_flavor": "desktop", "comfy_port": 8000})
    monkeypatch.setattr(cl, "comfy_alive", lambda cfg, timeout=1.5: False)
    st = cl.start_comfy({"comfy_port": 8000}, popen=lambda *a, **k: pytest.fail("no start"), finder=lambda c: None,
                        blockers=cl.start_blockers)
    assert st["state"] == "blocked" and "8000" in st["error"]


def test_remote_comfy_is_never_started_here(monkeypatch):
    _reset()
    monkeypatch.setattr(cl, "comfy_alive", lambda cfg, timeout=1.5: False)
    st = cl.start_comfy({"comfy_host": "192.168.1.20"}, popen=lambda *a, **k: pytest.fail("no start"),
                        finder=lambda c: None, blockers=lambda c: None)
    assert st["state"] == "blocked" and "192.168.1.20" in st["error"]


def test_handover_to_comfy_desktop_waits_for_idle(monkeypatch):
    _reset()
    rec = {"pid": 50, "how": cl.HOW_DESKTOP2, "port": 8000}
    monkeypatch.setattr(cl, "owned", lambda: rec)
    cleared, killed = [], []
    monkeypatch.setattr(cl, "clear_owned", lambda: cleared.append(1))
    kw = dict(killer=lambda pid: killed.append(pid) or "python.exe")
    assert cl.handover_tick({}, idle=lambda: True, app_running=lambda: False, **kw) is None   # Desktop closed
    assert cl.handover_tick({}, idle=lambda: False, app_running=lambda: True, **kw) == "waiting"
    assert killed == [] and cl.STATE["handover"] == "waiting"
    assert cl.handover_tick({}, idle=lambda: True, app_running=lambda: True, **kw) == "handed"
    assert killed == [50] and cleared and cl.STATE["handover"] == "handed"


def test_handover_ignores_servers_that_are_not_the_desktop_install(monkeypatch):
    _reset()
    monkeypatch.setattr(cl, "owned", lambda: {"pid": 5, "how": cl.HOW_GIT})
    assert cl.handover_tick({}, idle=lambda: True, app_running=lambda: True,
                            killer=lambda pid: pytest.fail("git ComfyUI is not Desktop's")) is None
