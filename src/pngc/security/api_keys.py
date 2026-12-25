"""API key generation (CSPRNG), SHA-256 hashing, constant-time auth, scopes, and IP allowlists."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from pngc.storage.models import ApiKeyRecord, utcnow

VALID_SCOPES = frozenset({"compress", "batch", "read-usage"})


@dataclass(frozen=True, slots=True)
class AuthenticatedKey:
    """Verified API key principal attached to a request."""

    id: str
    key_prefix: str
    name: str
    plan: str
    scopes: tuple[str, ...]
    ip_allowlist: tuple[str, ...]
    rate_limit_rpm: int
    rate_burst: int
    monthly_quota_bytes: int
    monthly_quota_requests: int


def hash_api_key(plaintext_key: str) -> str:
    """Compute SHA-256 hex digest of an API key (plaintext is never stored)."""
    return hashlib.sha256(plaintext_key.encode("utf-8")).hexdigest()


def generate_api_key(prefix: str = "pngc_live_") -> tuple[str, str, str]:
    """Generate a CSPRNG API key with >=32 random bytes.

    Returns (plaintext_key, display_prefix, sha256_hash).
    """
    token = secrets.token_urlsafe(32)
    plaintext = f"{prefix}{token}"
    display_prefix = plaintext[:18]
    return plaintext, display_prefix, hash_api_key(plaintext)


def constant_time_equals(a: str, b: str) -> bool:
    """Constant-time string comparison resistant to timing side channels."""
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def verify_admin_secret(provided: str | None, expected: str) -> bool:
    """Verify the admin secret using constant-time comparison."""
    if not provided or not expected:
        hmac.compare_digest(b"0" * 32, b"1" * 32)
        return False
    return constant_time_equals(provided, expected)


def check_ip_allowlist(client_ip: str | None, allowlist: tuple[str, ...] | list[str]) -> bool:
    """Return True if allowlist is empty or client_ip falls within any CIDR/IP entry."""
    if not allowlist:
        return True
    if not client_ip:
        return False
    try:
        addr = ipaddress.ip_address(client_ip)
    except ValueError:
        return False
    for entry in allowlist:
        try:
            net = ipaddress.ip_network(entry, strict=False)
            if addr in net:
                return True
        except ValueError:
            continue
    return False


def create_api_key_record(
    db: Session,
    *,
    name: str,
    plan: str = "free",
    scopes: list[str] | None = None,
    ip_allowlist: list[str] | None = None,
    rate_limit_rpm: int = 60,
    rate_burst: int = 15,
    monthly_quota_bytes: int = 1_073_741_824,
    monthly_quota_requests: int = 10_000,
    prefix: str = "pngc_live_",
) -> tuple[ApiKeyRecord, str]:
    """Create and persist a new hashed API key; return (record, plaintext_once)."""
    chosen_scopes = scopes if scopes is not None else ["compress", "batch", "read-usage"]
    invalid = set(chosen_scopes) - VALID_SCOPES
    if invalid:
        raise ValueError(f"Invalid scopes: {sorted(invalid)}")

    plaintext, display_prefix, key_hash = generate_api_key(prefix=prefix)
    rec = ApiKeyRecord(
        id=str(uuid.uuid4()),
        key_prefix=display_prefix,
        key_hash=key_hash,
        name=name,
        plan=plan,
        scopes=json.dumps(chosen_scopes),
        ip_allowlist=json.dumps(ip_allowlist or []),
        rate_limit_rpm=rate_limit_rpm,
        rate_burst=rate_burst,
        monthly_quota_bytes=monthly_quota_bytes,
        monthly_quota_requests=monthly_quota_requests,
        is_revoked=False,
        created_at=utcnow(),
    )
    db.add(rec)
    db.flush()
    return rec, plaintext


def authenticate_api_key(db: Session, plaintext_key: str) -> AuthenticatedKey | None:
    """Validate an API key in constant time against stored SHA-256 hashes."""
    if not plaintext_key or len(plaintext_key) < 20:
        hmac.compare_digest(b"0" * 64, b"1" * 64)
        return None

    candidate_hash = hash_api_key(plaintext_key)
    prefix = plaintext_key[:18]

    # Look up by prefix first (and fallback to exact hash) then constant-time compare
    stmt = select(ApiKeyRecord).where(ApiKeyRecord.key_prefix == prefix)
    candidates = list(db.scalars(stmt))
    if not candidates:
        stmt_hash = select(ApiKeyRecord).where(ApiKeyRecord.key_hash == candidate_hash)
        candidates = list(db.scalars(stmt_hash))

    matched: ApiKeyRecord | None = None
    for rec in candidates:
        if hmac.compare_digest(rec.key_hash.encode("ascii"), candidate_hash.encode("ascii")):
            matched = rec
    if matched is None:
        hmac.compare_digest(b"0" * 64, b"1" * 64)
        return None
    if matched.is_revoked:
        return None

    matched.last_used_at = datetime.now(timezone.utc).replace(tzinfo=None)
    db.flush()

    return AuthenticatedKey(
        id=matched.id,
        key_prefix=matched.key_prefix,
        name=matched.name,
        plan=matched.plan,
        scopes=tuple(json.loads(matched.scopes)),
        ip_allowlist=tuple(json.loads(matched.ip_allowlist)),
        rate_limit_rpm=matched.rate_limit_rpm,
        rate_burst=matched.rate_burst,
        monthly_quota_bytes=matched.monthly_quota_bytes,
        monthly_quota_requests=matched.monthly_quota_requests,
    )


def revoke_api_key(db: Session, key_id: str) -> bool:
    """Mark an API key as revoked."""
    rec = db.get(ApiKeyRecord, key_id)
    if rec is None:
        return False
    rec.is_revoked = True
    rec.revoked_at = utcnow()
    db.flush()
    return True


def rotate_api_key(db: Session, key_id: str) -> tuple[ApiKeyRecord, str] | None:
    """Revoke existing key secret and issue a new replacement key preserving plan/quotas."""
    old = db.get(ApiKeyRecord, key_id)
    if old is None:
        return None
    old.is_revoked = True
    old.revoked_at = utcnow()
    new_rec, plaintext = create_api_key_record(
        db,
        name=old.name,
        plan=old.plan,
        scopes=json.loads(old.scopes),
        ip_allowlist=json.loads(old.ip_allowlist),
        rate_limit_rpm=old.rate_limit_rpm,
        rate_burst=old.rate_burst,
        monthly_quota_bytes=old.monthly_quota_bytes,
        monthly_quota_requests=old.monthly_quota_requests,
    )
    return new_rec, plaintext
