"""
rate_limiter.py
-----------------
A small sliding-window rate limiter shared by embedder.py and
slide_export.py.

The previous approach was a flat "always sleep N seconds before every
call" gap, sized for the WORST case (a full 20-chunk embedding batch, or
a chat model right at its per-minute cap). That's safe, but it wastes
time on the common case -- a modest PDF that never gets close to the
actual limit still pays the full delay on every single call.

This tracks real usage (tokens, or just request count) over a rolling
60-second window and only sleeps the exact amount still needed to stay
under budget -- often zero, for small-to-medium PDFs, since there's
nothing to wait for.
"""

import threading
import time
from collections import deque


class SlidingWindowLimiter:
    def __init__(self, max_per_window, window_seconds=60):
        self.max_per_window = max_per_window
        self.window_seconds = window_seconds
        self._events = deque()  # (timestamp, weight)
        self._lock = threading.Lock()

    def wait_if_needed(self, weight=1):
        """Blocks only long enough to keep the sum of weights in the
        trailing `window_seconds` under `max_per_window`. Zero wait if
        there's headroom -- this is the whole point versus a flat delay."""
        with self._lock:
            now = time.time()
            self._trim(now)
            current_total = sum(w for _, w in self._events)

            if current_total + weight > self.max_per_window and self._events:
                oldest_time = self._events[0][0]
                sleep_for = self.window_seconds - (now - oldest_time)
                if sleep_for > 0:
                    time.sleep(sleep_for)
                now = time.time()
                self._trim(now)

            self._events.append((now, weight))

    def _trim(self, now):
        cutoff = now - self.window_seconds
        while self._events and self._events[0][0] < cutoff:
            self._events.popleft()
