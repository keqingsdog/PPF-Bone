"""Thread-scoped download progress for the fetch liveness watchdog."""
from contextlib import contextmanager
import math
import threading
import time


class FetchPulse:
    def __init__(self, current, clock=time.monotonic):
        self._current = current
        self._clock = clock
        self._local = threading.local()
        self._lock = threading.Lock()
        self._serial = 0
        self._last = None

    @contextmanager
    def bind(self, request_id, ticket, generation):
        previous = getattr(self._local, 'context', None)
        self._local.context = (request_id, ticket, generation)
        try:
            yield
        finally:
            self._local.context = previous

    def wrap_receive(self, fn, kwargs):
        context = getattr(self._local, 'context', None)
        if (context is None or getattr(fn, '__name__', '') != 'receive_data'
                or getattr(fn, '__self__', None) is not context[1][1]):
            return kwargs
        original = kwargs.get('progress_cb')
        request_id, ticket, generation = context
        previous = -1.0
        last_sent = -float('inf')

        def progress(value, traffic):
            nonlocal previous, last_sent
            if original is not None:
                original(value, traffic)
            try:
                amount = float(value)
            except (TypeError, ValueError):
                return
            if not math.isfinite(amount) or amount <= previous or amount <= 0:
                return
            previous = amount
            now = self._clock()
            if now - last_sent < 0.25 or not self._current(request_id, ticket, generation):
                return
            last_sent = now
            with self._lock:
                self._serial += 1
                self._last = (request_id, generation, self._serial)

        return dict(kwargs, progress_cb=progress)

    def snapshot(self, request_id):
        with self._lock:
            row = self._last
        return (row[1], row[2]) if row is not None and row[0] == request_id else None
