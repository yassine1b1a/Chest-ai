"""Access control for a private deployment: shared API key + per-client rate limit. Both apply to /v1/* only (/health stays open for the host's probe)."""
from __future__ import annotations

import hmac
import threading
import time
from collections import defaultdict, deque
from typing import Callable


def key_matches(supplied: str | None, expected: str) -> bool:
    """Constant-time comparison (no early exit on the first differing byte)."""
    return supplied is not None and hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8"))


class RateLimiter:
    """Sliding window: at most `limit` requests per `window` seconds per key. limit <= 0 disables it. Thread-safe, in-memory (per process)."""

    def __init__(self, limit: int, window: float = 60.0, clock: Callable[[], float] = time.monotonic, max_keys: int = 10_000):
        self.limit, self.window, self.clock, self.max_keys = limit, window, clock, max_keys
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        if self.limit <= 0:
            return True
        now = self.clock()
        with self._lock:
            if len(self._hits) > self.max_keys:  # bound memory under a flood of distinct clients
                self._hits = defaultdict(deque, {k: v for k, v in self._hits.items() if v and now - v[-1] < self.window})
            q = self._hits[key]
            while q and now - q[0] >= self.window:
                q.popleft()
            if len(q) >= self.limit:
                return False
            q.append(now)
            return True
