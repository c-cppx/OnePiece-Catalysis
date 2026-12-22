"""Cancelable asynchronous UI queries over frame-access contracts."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from threading import Lock
from uuid import uuid4

from .access import FrameAccess, FrameSlice


class FrameQueryService:
    """Run slice I/O away from UI threads and supersede stale consumers."""

    def __init__(self, access: FrameAccess, *, workers: int = 2) -> None:
        self.access = access
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, int(workers)), thread_name_prefix="onepiece-frame-query"
        )
        self._active: dict[str, tuple[str, Future[FrameSlice]]] = {}
        self._lock = Lock()

    def submit_slice(self, consumer_id: str, **parameters: object) -> tuple[str, Future[FrameSlice]]:
        request_id = uuid4().hex
        with self._lock:
            previous = self._active.get(consumer_id)
            if previous is not None:
                previous[1].cancel()
            future = self._executor.submit(self.access.slice, **parameters)
            self._active[consumer_id] = (request_id, future)
        return request_id, future

    def is_current(self, consumer_id: str, request_id: str) -> bool:
        with self._lock:
            active = self._active.get(consumer_id)
            return active is not None and active[0] == request_id

    def cancel(self, consumer_id: str) -> None:
        with self._lock:
            active = self._active.pop(consumer_id, None)
            if active is not None:
                active[1].cancel()

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
