"""A small bounded TTL cache.

Two modules each had a plain dict keyed by a string that came off the wire —
the options chain cache keyed by symbol, the 1-min bars cache keyed by
(symbol, kind). Neither evicted anything: expired entries stayed forever, and
because the key was attacker-controlled (a URL query parameter) the dict grew
without limit for the life of the process. In a container that runs for weeks
that is a slow leak with a stranger choosing the keys.

Deliberately not functools.lru_cache: these are keyed on arguments that
include a datetime and a float, and lru_cache would hold the payload forever
regardless of TTL, which is the opposite of what a quote cache wants.

Not thread-safe beyond the GIL, and does not need to be: the worst case is two
threads fetching the same key and one payload winning. What it does guarantee
is that the dict stays small.
"""
from __future__ import annotations

import threading
import time
from typing import Any, Callable, Hashable

_MAX_ENTRIES = 64

# A cached miss must be distinguishable from no entry at all. minute_bars()
# caches None for "the feed returned nothing", and re-fetching that every 15s
# from a 2-minute board poll is exactly the hammering the cache exists to stop.
MISSING = object()


class TTLCache:
    """key -> value, valid for `ttl_s`, at most `max_entries` keys.

    `ttl_s` may be a number or a zero-argument callable. The callable form
    matters when the TTL is a module-level constant that tests (and tuning)
    change at runtime: a cache that captured the number at construction would
    keep serving for the old window after the constant was set to 0."""

    def __init__(self, ttl_s: float | Callable[[], float],
                 max_entries: int = _MAX_ENTRIES,
                 clock: Callable[[], float] = time.monotonic):
        self.ttl_s = ttl_s if callable(ttl_s) else (lambda: ttl_s)
        self.max_entries = max_entries
        self._clock = clock
        self._d: dict[Hashable, tuple[float, Any]] = {}
        self._lock = threading.Lock()

    def get(self, key: Hashable) -> Any:
        """The cached value, or MISSING when there is no live entry.

        Returns MISSING rather than None so a caller can cache a None value —
        a feed that came back empty is a fact worth remembering."""
        ttl = self.ttl_s()
        with self._lock:
            hit = self._d.get(key)
            if hit is None:
                return MISSING
            ts, val = hit
            if self._clock() - ts >= ttl:
                del self._d[key]
                return MISSING
            return val

    def set(self, key: Hashable, value: Any) -> None:
        now = self._clock()
        with self._lock:
            self._d[key] = (now, value)
            self._evict(now)

    def _evict(self, now: float) -> None:
        """Expired first, then oldest — so a burst of live keys never pushes
        out a still-valid one in favour of a dead one."""
        ttl = self.ttl_s()
        if len(self._d) <= self.max_entries:
            return
        for k, (ts, _v) in sorted(self._d.items(), key=lambda kv: kv[1][0]):
            if len(self._d) <= self.max_entries:
                break
            if now - ts >= ttl:
                del self._d[k]
        while len(self._d) > self.max_entries:
            oldest = min(self._d.items(), key=lambda kv: kv[1][0])[0]
            del self._d[oldest]

    def clear(self) -> None:
        with self._lock:
            self._d.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._d)