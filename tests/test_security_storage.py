"""Unit tests for API keys, TTL blob store, rate limiting, quotas, and SSRF protection."""

from __future__ import annotations

import time

import httpx
import pytest

from pngc.security.api_keys import (
    authenticate_api_key,
    check_ip_allowlist,
    create_api_key_record,
    hash_api_key,
    revoke_api_key,
    rotate_api_key,
    verify_admin_secret,
)
from pngc.security.rate_limit import InMemoryRateLimiter, check_monthly_quota, current_month_bucket
from pngc.security.ssrf import SSRFBlockedError, fetch_url_safely, validate_safe_url
from pngc.storage.blob_store import LocalDiskBlobStore
from pngc.storage.db import Database
from pngc.storage.models import UsageRecord, utcnow


def test_api_key_lifecycle_and_hashing() -> None:
    db = Database("sqlite:///:memory:")
    db.init_schema()

    with db.session() as s:
        rec, plaintext = create_api_key_record(
            s,
            name="test-client",
            plan="pro",
            scopes=["compress", "read-usage"],
            ip_allowlist=["10.20.0.0/16", "198.51.100.7"],
        )
        assert plaintext.startswith("pngc_live_")
        assert len(plaintext) >= 52
        assert rec.key_hash == hash_api_key(plaintext)
        assert rec.key_hash != plaintext
        key_id = rec.id

    with db.session() as s:
        principal = authenticate_api_key(s, plaintext)
        assert principal is not None
        assert principal.id == key_id
        assert principal.plan == "pro"
        assert "compress" in principal.scopes
        assert authenticate_api_key(s, plaintext + "tamper") is None

        assert check_ip_allowlist("10.20.5.9", principal.ip_allowlist) is True
        assert check_ip_allowlist("198.51.100.7", principal.ip_allowlist) is True
        assert check_ip_allowlist("203.0.113.9", principal.ip_allowlist) is False

    # Rotate key -> old stops working, new works
    with db.session() as s:
        rotated = rotate_api_key(s, key_id)
        assert rotated is not None
        new_rec, new_plain = rotated
        assert new_plain != plaintext
        new_id = new_rec.id

    with db.session() as s:
        assert authenticate_api_key(s, plaintext) is None
        assert authenticate_api_key(s, new_plain) is not None
        assert revoke_api_key(s, new_id) is True

    with db.session() as s:
        assert authenticate_api_key(s, new_plain) is None

    assert verify_admin_secret("secret123", "secret123") is True
    assert verify_admin_secret("secret124", "secret123") is False
    assert verify_admin_secret(None, "secret123") is False


def test_blob_store_ttl_and_safety(tmp_path) -> None:
    store = LocalDiskBlobStore(tmp_path)
    store.put("item_1", b"hello-png", ttl_seconds=1)
    assert store.get("item_1") == b"hello-png"
    time.sleep(1.15)
    assert store.get("item_1") is None

    with pytest.raises(ValueError):
        store.put("../escape", b"bad", ttl_seconds=10)


def test_rate_limiter_and_monthly_quota() -> None:
    rl = InMemoryRateLimiter()
    # Burst 3 -> first 3 allowed, 4th blocked with Retry-After >= 1
    assert rl.consume("k1", rpm=60, burst=3).allowed is True
    assert rl.consume("k1", rpm=60, burst=3).allowed is True
    assert rl.consume("k1", rpm=60, burst=3).allowed is True
    d4 = rl.consume("k1", rpm=60, burst=3)
    assert d4.allowed is False
    assert d4.retry_after_seconds >= 1

    db = Database("sqlite:///:memory:")
    db.init_schema()
    with db.session() as s:
        rec, _ = create_api_key_record(s, name="q", monthly_quota_bytes=1000, monthly_quota_requests=2)
        s.add(
            UsageRecord(
                key_id=rec.id,
                month_bucket=current_month_bucket(),
                endpoint="/v1/compress",
                mode="lossless",
                preset="fast",
                bytes_in=600,
                bytes_out=400,
                savings_bytes=200,
                processing_ms=5.0,
                created_at=utcnow(),
            )
        )
        s.flush()
        ok, _ = check_monthly_quota(s, key_id=rec.id, quota_bytes=1000, quota_requests=2, incoming_bytes=300)
        assert ok is True
        ok2, msg2 = check_monthly_quota(s, key_id=rec.id, quota_bytes=1000, quota_requests=2, incoming_bytes=500)
        assert ok2 is False and "byte quota" in (msg2 or "")


def test_ssrf_blocks_private_and_unsafe_redirects() -> None:
    for bad in (
        "http://127.0.0.1/a.png",
        "http://10.0.0.5/a.png",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/a.png",
        "http://[::ffff:127.0.0.1]/a.png",
        "file:///etc/passwd",
        "https://user:pass@93.184.216.34/a.png",
    ):
        with pytest.raises(SSRFBlockedError):
            validate_safe_url(bad)

    # Public literal IP passes validation
    assert validate_safe_url("https://93.184.216.34/test.png") == ["93.184.216.34"]

    # Mock redirect from public IP -> 127.0.0.1 must be blocked!
    def _handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://93.184.216.34/start.png":
            return httpx.Response(302, headers={"Location": "http://127.0.0.1/secret"})
        return httpx.Response(200, content=b"should-not-reach")

    with pytest.raises(SSRFBlockedError):
        fetch_url_safely(
            "https://93.184.216.34/start.png",
            max_bytes=1024 * 1024,
            transport=httpx.MockTransport(_handler),
        )

    # Mock oversized payload aborted mid-stream
    def _big_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"A" * 5000)

    with pytest.raises(SSRFBlockedError):
        fetch_url_safely(
            "https://93.184.216.34/big.png",
            max_bytes=1024,
            transport=httpx.MockTransport(_big_handler),
        )
