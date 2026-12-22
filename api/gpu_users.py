# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""Other programs on the GPU (user request 2026-12-14; engine/gpu_users.py)

    GET /api/gpu/users[?fresh=1]
        {available, foreign: [{pid, name, gb, compute}], text, t} – the progress window („Sprawdź ponownie”) and
        the Doctor row „Co teraz używa GPU”. available False = no per-process counters (not Windows): nothing to say.

Built by `make(*)` like the other api/ routers (nothing imported from app.py).
"""
from __future__ import annotations

from fastapi import APIRouter


def make(*, users=None):
    """Build the router; `users` = the engine/gpu_users module (tests pass a stand-in). Returns (router, exports)."""
    router = APIRouter()

    @router.get("/api/gpu/users")
    def gpu_users(fresh: bool = False):
        gu = users
        if gu is None:
            from engine import gpu_users as gu
        r = gu.current(fresh=fresh)
        if fresh:   # „Sprawdź ponownie” in the progress window: the running GPU job shows the new list at once
            gu.watch_tick(check=lambda: r)
        return r

    return router, {}
