"""One background lane for Inspect. All methods except plant_details run on the UI thread."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import count
from threading import Event
from time import perf_counter

import fabclash as fc


@dataclass(eq=False)
class ScanJob:
    """Only the UI thread writes to this record. The worker returns plain report data."""
    serial: int
    scope: str
    started: float
    context: dict
    _key: tuple = field(repr=False)
    report: dict | None = None
    error: str | None = None
    _retired: Event = field(default_factory=Event, init=False, repr=False)

    def current(self, inspector):
        if self._retired.is_set() or inspector is None:
            return False
        try:
            return self._key == inspector.scan_key and self.context == inspector.snapshot.context()
        except RuntimeError:
            # The editor may have advanced before a replacement Inspector was captured.
            return False


class ScanJobs:
    """Deduplicate pending clicks by scope. Only poll() or run() publishes results."""

    def __init__(self):
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fab-inspect")
        self._serial = count(1)
        self._pending = {}
        self._closed = False

    def submit(self, inspector, scope="all"):
        """Capture on the caller thread. Neither the editor nor Kit is sent to the worker."""
        if self._closed:
            raise RuntimeError("inspection queue is closed")
        if scope not in ("all", "equipment_structure"):
            raise ValueError("unknown scan scope")
        started = perf_counter()
        for name, (job, _) in tuple(self._pending.items()):
            if not job.current(inspector):
                self._discard(name)
        if scope in self._pending:
            return self._pending[scope][0]

        job = ScanJob(next(self._serial), scope, started, inspector.snapshot.context(), inspector.scan_key)
        try:
            snapshot = inspector.detached_snapshot()
            future = self._pool.submit(fc.plant_details, snapshot, scope=scope, timing=True,
                                       cancelled=job._retired.is_set)
        except Exception as exc:
            # Publish capture or executor failures through the same UI retry path.
            future = Future()
            future.set_exception(exc)
        self._pending[scope] = job, future
        return job

    def _finish(self, scope):
        job, future = self._pending.pop(scope)
        try:
            report = future.result()
            if report["scope"] != scope or any(report[k] != v for k, v in job.context.items()):
                raise RuntimeError("inspection result does not match its request")
            job.report = report
        except Exception as exc:
            job.error = f"{type(exc).__name__}: {exc}"
        return job

    def run(self, inspector, scope="all"):
        """Wait for this query in scripted flows. Do not publish the same job again in poll()."""
        self.submit(inspector, scope)
        return self._finish(scope)

    def poll(self):
        """Collect completed work without waiting. Check job.current(inspector) before display."""
        return [self._finish(name) for name, (_, f) in tuple(self._pending.items()) if f.done()]

    def _discard(self, scope):
        job, future = self._pending.pop(scope)
        job._retired.set()
        future.cancel()  # A running native scan may finish on its private copy. Ignore it.

    def invalidate(self):
        for scope in tuple(self._pending):
            self._discard(scope)

    def close(self):
        self._closed = True
        self.invalidate()
        self._pool.shutdown(wait=False, cancel_futures=True)
