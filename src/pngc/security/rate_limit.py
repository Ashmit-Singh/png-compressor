"""Per-key token-bucket rate limiting (Redis or in-memory) and monthly quota checks."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from pngc.storage.models import UsageRecord


@dataclass(frozen=True, slots=True)
class RateLimitDecision:
    """Result of checking a token bucket."""

    allowed: bool
    remaining_tokens: float
    retry_after_seconds: int


class RateLimiter(Protocol):
    """Token-bucket rate limiter protocol."""

    def consume(self, key_id: str, rpm: int, burst: int, cost: int = 1) -> RateLimitDecision: ...


class InMemoryRateLimiter:
    """Thread-safe in-memory token bucket rate limiter (used when Redis is unconfigured)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[str, tuple[float, float]] = {}  # key_id -> (tokens, last_ts)

    def consume(self, key_id: str, rpm: int, burst: int, cost: int = 1) -> RateLimitDecision:
        now = time.monotonic()
        rate_per_sec = max(rpm, 1) / 60.0
        capacity = float(max(burst, 1))
        with self._lock:
            tokens, last_ts = self._buckets.get(key_id, (capacity, now))
            elapsed = max(0.0, now - last_ts)
            tokens = min(capacity, tokens + elapsed * rate_per_sec)
            if tokens >= cost:
                tokens -= cost
                self._buckets[key_id] = (tokens, now)
                return RateLimitDecision(allowed=True, remaining_tokens=tokens, retry_after_seconds=0)
            deficit = cost - tokens
            retry_after = max(1, math.ceil(deficit / rate_per_sec))
            self._buckets[key_id] = (tokens, now)
            return RateLimitDecision(
                allowed=False,
                remaining_tokens=tokens,
                retry_after_seconds=retry_after,
            )


_REDIS_LUA_TOKEN_BUCKET = """
local key = KEYS[1]
local rate = tonumber(ARGV[1])
local capacity = tonumber(ARGV[2])
local now = tonumber(ARGV[3])
local cost = tonumber(ARGV[4])
local ttl = tonumber(ARGV[5])

local data = redis.call("HMGET", key, "tokens", "ts")
local tokens = tonumber(data[1])
local last_ts = tonumber(data[2])
if tokens == nil then
  tokens = capacity
  last_ts = now
else
  local elapsed = math.max(0, now - last_ts)
  tokens = math.min(capacity, tokens + elapsed * rate)
end

local allowed = 0
local retry = 0
if tokens >= cost then
  tokens = tokens - cost
  allowed = 1
else
  retry = math.ceil((cost - tokens) / rate)
end

redis.call("HMSET", key, "tokens", tokens, "ts", now)
redis.call("EXPIRE", key, ttl)
return {allowed, tostring(tokens), retry}
"""


class RedisRateLimiter:
    """Atomic Redis-backed token-bucket rate limiter."""

    def __init__(self, redis_client) -> None:
        self._redis = redis_client
        self._script = self._redis.register_script(_REDIS_LUA_TOKEN_BUCKET)

    def consume(self, key_id: str, rpm: int, burst: int, cost: int = 1) -> RateLimitDecision:
        rate_per_sec = max(rpm, 1) / 60.0
        capacity = float(max(burst, 1))
        now = time.time()
        ttl = max(120, int(capacity / rate_per_sec * 2) + 60)
        res = self._script(
            keys=[f"pngc:rl:{key_id}"],
            args=[rate_per_sec, capacity, now, cost, ttl],
        )
        allowed = bool(int(res[0]))
        remaining = float(res[1])
        retry_after = int(res[2])
        return RateLimitDecision(
            allowed=allowed,
            remaining_tokens=remaining,
            retry_after_seconds=max(1, retry_after) if not allowed else 0,
        )


def current_month_bucket() -> str:
    """Return YYYY-MM UTC month bucket."""
    return datetime.now(timezone.utc).strftime("%Y-%m")


def seconds_until_next_month() -> int:
    """Compute Retry-After seconds until the start of next UTC month."""
    now = datetime.now(timezone.utc)
    if now.month == 12:
        nxt = datetime(now.year + 1, 1, 1, tzinfo=timezone.utc)
    else:
        nxt = datetime(now.year, now.month + 1, 1, tzinfo=timezone.utc)
    return max(60, int((nxt - now).total_seconds()))


@dataclass(frozen=True, slots=True)
class QuotaStatus:
    """Monthly quota consumption snapshot with soft-limit warning level."""

    requests_used: int
    bytes_used: int
    quota_requests: int
    quota_bytes: int
    remaining_requests: int
    remaining_bytes: int
    used_percent: float
    warning: str  # "none" | "approaching" (>=80%) | "critical" (>=95%)


def quota_warning_level(used_percent: float) -> str:
    """Classify monthly quota usage into a soft-limit warning tier."""
    if used_percent >= 95.0:
        return "critical"
    if used_percent >= 80.0:
        return "approaching"
    return "none"


def get_monthly_quota_status(
    db: Session,
    *,
    key_id: str,
    quota_bytes: int,
    quota_requests: int,
) -> QuotaStatus:
    """Return current UTC-month usage, remaining quota, and soft-limit warning."""
    month = current_month_bucket()
    stmt = select(
        func.count(UsageRecord.id),
        func.coalesce(func.sum(UsageRecord.bytes_in), 0),
    ).where(UsageRecord.key_id == key_id, UsageRecord.month_bucket == month)
    req_raw, bytes_raw = db.execute(stmt).one()
    req_count = int(req_raw)
    total_bytes = int(bytes_raw)
    req_pct = (req_count / quota_requests * 100.0) if quota_requests > 0 else 100.0
    byte_pct = (total_bytes / quota_bytes * 100.0) if quota_bytes > 0 else 100.0
    used_pct = round(max(req_pct, byte_pct), 2)
    return QuotaStatus(
        requests_used=req_count,
        bytes_used=total_bytes,
        quota_requests=quota_requests,
        quota_bytes=quota_bytes,
        remaining_requests=max(0, quota_requests - req_count),
        remaining_bytes=max(0, quota_bytes - total_bytes),
        used_percent=used_pct,
        warning=quota_warning_level(used_pct),
    )


def check_monthly_quota(
    db: Session,
    *,
    key_id: str,
    quota_bytes: int,
    quota_requests: int,
    incoming_bytes: int = 0,
) -> tuple[bool, str | None]:
    """Check whether key is within monthly request and byte quotas."""
    status = get_monthly_quota_status(
        db,
        key_id=key_id,
        quota_bytes=quota_bytes,
        quota_requests=quota_requests,
    )
    if status.requests_used >= quota_requests:
        return False, f"Monthly request quota exceeded ({quota_requests} requests)"
    if status.bytes_used + incoming_bytes > quota_bytes:
        return False, f"Monthly byte quota exceeded ({quota_bytes} bytes)"
    return True, None
