# MatteDesk – Copyright (C) 2026 Lech Gruszewski
# SPDX-License-Identifier: GPL-3.0-or-later
"""Writing frames in the background while the next ones are computed – one class for every stage (Cleanup, plate denoise)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, List


class FrameWriter:
    """The frames' composite + PNG / EXR writing in background threads (`workers`), overlapped with the next
    frames' fill (cv2.imwrite releases the GIL). At most `depth` frames wait (memory: a 4K frame's arrays ~250 MB); the
    arrays handed over are not touched by the caller afterwards, so the files are bit-identical to writing in line.
    An error of the writer is raised on the next `put` / on `close`."""

    def __init__(self, fn: Callable[..., None], depth: int = 4, workers: int = 2):
        self.fn, self.depth, self.empty = fn, max(1, int(depth)), 0
        self._ex = ThreadPoolExecutor(max_workers=max(1, int(workers)), thread_name_prefix="frame_write")
        self._pending: List[Any] = []

    def put(self, *args: Any) -> None:
        while len(self._pending) >= self.depth:
            self._pending.pop(0).result()
        self._pending.append(self._ex.submit(self.fn, *args))

    def close(self) -> None:
        try:
            while self._pending:
                self._pending.pop(0).result()
        finally:
            self.abort()

    def abort(self) -> None:
        """Drop what has not started (an error / „Przerwij” of the fill), wait for the running write."""
        for p in self._pending:
            p.cancel()
        self._pending = []
        self._ex.shutdown(wait=True)
