# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""MatteDesk-dev issue 18 (2026-12-03): the port was changed in the Doctor (8189 -> 8000) while a project was open;
its cached ComfyClient kept asking 8189, /object_info gave nothing and VideoMaMa said every node (even ImageToMask)
was missing. The client follows the config, and "ComfyUI not answering" is not "nodes missing"."""

import app as app_module
from comfy_client import ComfyClient


def test_client_rebuilt_when_config_port_changes(monkeypatch):
    cfg = {"comfy_host": "127.0.0.1", "comfy_port": 8189, "comfy_flavor": "desktop"}
    monkeypatch.setattr(app_module, "load_config", lambda *a, **k: dict(cfg))
    monkeypatch.setattr("engine.config.load_config", lambda *a, **k: dict(cfg))
    monkeypatch.setitem(app_module.STATE, "comfy_client", ComfyClient(host="127.0.0.1", port=8189))
    first = app_module._comfy_client()
    assert first is app_module.STATE["comfy_client"] and first.port == 8189
    cfg["comfy_port"] = 8000   # Doctor / adopted port
    c = app_module._comfy_client()
    assert c.port == 8000 and app_module.STATE["comfy_client"] is c and c is not first
    assert app_module._comfy_client() is c   # unchanged config: the same client


def test_vmm_status_unanswering_comfy_is_unknown_not_all_missing(monkeypatch):
    class Dead(ComfyClient):
        def get_object_info(self, node_class=None):
            return None
    monkeypatch.setattr(app_module, "_comfy_client", lambda: Dead(port=8189))
    st = app_module._vmm_status()
    assert st["missing_nodes"] is None and st["ready"] is False


def test_vmm_compute_says_comfy_not_answering(monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setattr(app_module, "_vmm_status", lambda: {"missing_models": [], "missing_gb": 0, "missing_nodes": None,
                                                            "models": [], "ready": False})
    monkeypatch.setattr(app_module, "_comfy_client", lambda: ComfyClient(port=8189))
    r = TestClient(app_module.app).post("/api/object/obj/videomama")
    assert r.status_code == 503 and "8189" in r.json()["detail"] and "węzłów" not in r.json()["detail"]


def test_health_says_who_owns_comfy(monkeypatch):
    """The banner decides its button from these (2026-12-03): ours -> may be closed after a confirmation, Desktop open
    -> start it there, anything else -> no button for a silent ComfyUI."""
    from fastapi.testclient import TestClient
    from engine import comfy_launch as cl
    monkeypatch.setattr(app_module, "load_config", lambda *a, **k: {"comfy_host": "127.0.0.1", "comfy_port": 8000})
    monkeypatch.setattr(cl, "comfy_probe", lambda cfg: "busy")
    monkeypatch.setattr(cl, "owned", lambda: {"pid": 1, "port": 8000})
    monkeypatch.setattr(cl, "desktop_app_running", lambda: False)
    h = TestClient(app_module.app).get("/api/comfy/health").json()
    assert h["comfy"] == "busy" and h["owned"] is True and h["desktop_app"] is False and h["port"] == 8000
    monkeypatch.setattr(cl, "owned", lambda: {"pid": 1, "port": 8189})   # ours, but not the server on our port
    monkeypatch.setattr(cl, "desktop_app_running", lambda: True)
    h = TestClient(app_module.app).get("/api/comfy/health").json()
    assert h["owned"] is False and h["desktop_app"] is True
