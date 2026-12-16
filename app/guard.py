"""Abuse protection for a public deployment: per-IP rate limits, a daily LLM budget,
and an optional shared access code. All in-memory (single process)."""
from __future__ import annotations

import hmac
import os
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone

from fastapi import HTTPException, Request


def client_ip(request: Request) -> str:
    # HF Spaces / most PaaS sit behind a proxy; the first X-Forwarded-For hop is the visitor.
    fwd = request.headers.get("x-forwarded-for")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


class RateLimiter:
    """Sliding-window limit: at most `limit` hits per `window` seconds per key."""

    def __init__(self, limit: int, window: float = 3600.0):
        self.limit, self.window = limit, window
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, what: str) -> None:
        if self.limit <= 0:
            return
        now = time.time()
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] > self.window:
                q.popleft()
            if len(q) >= self.limit:
                retry = int(self.window - (now - q[0])) + 1
                raise HTTPException(
                    429,
                    f"Rate limit: max {self.limit} {what} per {int(self.window // 60)} min. Try again in {retry // 60 + 1} min.",
                    headers={"Retry-After": str(retry)},
                )
            q.append(now)
            if len(self._hits) > 10_000:  # bound memory: drop idle keys
                for k in [k for k, v in self._hits.items() if not v or now - v[-1] > self.window]:
                    del self._hits[k]


class DailyBudget:
    """Counts LLM calls per UTC day; once exhausted the app answers extractively."""

    def __init__(self, limit: int):
        self.limit = limit
        self._day = ""
        self._count = 0
        self._lock = threading.Lock()

    def take(self) -> bool:
        if self.limit <= 0:
            return True
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._lock:
            if today != self._day:
                self._day, self._count = today, 0
            if self._count >= self.limit:
                return False
            self._count += 1
            return True


def check_access_code(provided: str | None) -> None:
    expected = os.getenv("APP_ACCESS_CODE", "")
    if not expected:
        return  # open access (default)
    if not provided or not hmac.compare_digest(provided.encode(), expected.encode()):
        raise HTTPException(401, "Access code required")
