"""Abuse protection for a public demo: per-IP sliding-window rate limit + a global daily cap.

In-memory by design (single process, no extra service). The daily cap exists to protect a
free-tier LLM quota; the per-IP limit stops one visitor from burning it.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable

DAY = 86_400


class RateLimited(Exception):
    def __init__(self, message: str, retry_after: int):
        super().__init__(message)
        self.retry_after = max(1, int(retry_after))


class RateLimiter:
    def __init__(
        self,
        per_minute: int,
        daily_cap: int = 0,
        clock: Callable[[], float] = time.time,
        max_ips: int = 10_000,
    ):
        self.per_minute, self.daily_cap, self.clock, self.max_ips = per_minute, daily_cap, clock, max_ips
        self._hits: dict[str, deque[float]] = {}
        self._day, self._day_count = self._today(), 0
        self._lock = threading.Lock()

    def _today(self) -> int:
        return int(self.clock() // DAY)

    def check(self, ip: str) -> None:
        """Record one request or raise RateLimited. Rejected requests never consume the daily cap."""
        now = self.clock()
        with self._lock:
            window = self._hits.setdefault(ip, deque())
            while window and window[0] <= now - 60:
                window.popleft()
            if self.per_minute and len(window) >= self.per_minute:
                raise RateLimited("Too many requests. Please slow down.", window[0] + 60 - now)

            if self._today() != self._day:
                self._day, self._day_count = self._today(), 0
            if self.daily_cap and self._day_count >= self.daily_cap:
                raise RateLimited(
                    "The daily request limit for this demo has been reached. Try again tomorrow (UTC).",
                    (self._day + 1) * DAY - now,
                )

            window.append(now)
            self._day_count += 1
            if len(self._hits) > self.max_ips:  # bound memory under an IP-spraying attack
                self._evict(now)

    def _evict(self, now: float) -> None:
        for ip in [k for k, w in self._hits.items() if not w or w[-1] <= now - 60]:
            del self._hits[ip]


def client_ip(headers, peer: str | None, trust_proxy: bool) -> str:
    """Caller address. Behind one trusted proxy the rightmost X-Forwarded-For entry is the one
    the proxy added; anything to its left is client-supplied and spoofable."""
    if trust_proxy:
        forwarded = headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[-1].strip()
    return peer or "unknown"
