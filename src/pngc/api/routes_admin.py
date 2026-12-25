"""Admin endpoints for API key lifecycle, quotas, rate limits, and IP allowlists."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import select

from pngc.api.deps import get_container, require_admin
from pngc.security.api_keys import (
    VALID_SCOPES,
    create_api_key_record,
    revoke_api_key,
    rotate_api_key,
)
from pngc.storage.models import ApiKeyRecord

router = APIRouter(prefix="/v1/admin", tags=["admin"], dependencies=[Depends(require_admin)])


class CreateKeyRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=128)
    plan: str = Field(default="free", max_length=32)
    scopes: list[str] = Field(default_factory=lambda: ["compress", "batch", "read-usage"])
    ip_allowlist: list[str] = Field(default_factory=list)
    rate_limit_rpm: int = Field(default=60, ge=1, le=100000)
    rate_burst: int = Field(default=15, ge=1, le=10000)
    monthly_quota_bytes: int = Field(default=1_073_741_824, ge=1)
    monthly_quota_requests: int = Field(default=10_000, ge=1)


class UpdateKeyRequest(BaseModel):
    plan: str | None = Field(default=None, max_length=32)
    scopes: list[str] | None = None
    ip_allowlist: list[str] | None = None
    rate_limit_rpm: int | None = Field(default=None, ge=1, le=100000)
    rate_burst: int | None = Field(default=None, ge=1, le=10000)
    monthly_quota_bytes: int | None = Field(default=None, ge=1)
    monthly_quota_requests: int | None = Field(default=None, ge=1)


def _serialize_key(rec: ApiKeyRecord) -> dict[str, Any]:
    return {
        "id": rec.id,
        "key_prefix": rec.key_prefix,
        "name": rec.name,
        "plan": rec.plan,
        "scopes": json.loads(rec.scopes),
        "ip_allowlist": json.loads(rec.ip_allowlist),
        "rate_limit_rpm": rec.rate_limit_rpm,
        "rate_burst": rec.rate_burst,
        "monthly_quota_bytes": rec.monthly_quota_bytes,
        "monthly_quota_requests": rec.monthly_quota_requests,
        "is_revoked": rec.is_revoked,
        "created_at": rec.created_at.isoformat(),
        "revoked_at": rec.revoked_at.isoformat() if rec.revoked_at else None,
        "last_used_at": rec.last_used_at.isoformat() if rec.last_used_at else None,
    }


@router.post("/keys", status_code=status.HTTP_201_CREATED, summary="Create a new API key")
def admin_create_key(body: CreateKeyRequest, request: Request) -> dict[str, Any]:
    container = get_container(request)
    try:
        with container.db.session() as db:
            rec, plaintext = create_api_key_record(
                db,
                name=body.name,
                plan=body.plan,
                scopes=body.scopes,
                ip_allowlist=body.ip_allowlist,
                rate_limit_rpm=body.rate_limit_rpm,
                rate_burst=body.rate_burst,
                monthly_quota_bytes=body.monthly_quota_bytes,
                monthly_quota_requests=body.monthly_quota_requests,
            )
            data = _serialize_key(rec)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    data["api_key"] = plaintext
    data["notice"] = "Store this API key securely now; it will never be shown again."
    return data


@router.get("/keys", summary="List API keys (metadata only, hashes never exposed)")
def admin_list_keys(request: Request) -> dict[str, Any]:
    container = get_container(request)
    with container.db.session() as db:
        rows = list(db.scalars(select(ApiKeyRecord).order_by(ApiKeyRecord.created_at.desc())))
        return {"keys": [_serialize_key(r) for r in rows]}


@router.patch("/keys/{key_id}", summary="Update per-key plan, quota, rate limit, scopes, or IP allowlist")
def admin_update_key(key_id: str, body: UpdateKeyRequest, request: Request) -> dict[str, Any]:
    container = get_container(request)
    with container.db.session() as db:
        rec = db.get(ApiKeyRecord, key_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="API key not found")
        if body.plan is not None:
            rec.plan = body.plan
        if body.scopes is not None:
            invalid = set(body.scopes) - VALID_SCOPES
            if invalid:
                raise HTTPException(status_code=422, detail=f"Invalid scopes: {sorted(invalid)}")
            rec.scopes = json.dumps(body.scopes)
        if body.ip_allowlist is not None:
            rec.ip_allowlist = json.dumps(body.ip_allowlist)
        if body.rate_limit_rpm is not None:
            rec.rate_limit_rpm = body.rate_limit_rpm
        if body.rate_burst is not None:
            rec.rate_burst = body.rate_burst
        if body.monthly_quota_bytes is not None:
            rec.monthly_quota_bytes = body.monthly_quota_bytes
        if body.monthly_quota_requests is not None:
            rec.monthly_quota_requests = body.monthly_quota_requests
        db.flush()
        return _serialize_key(rec)


@router.post("/keys/{key_id}/revoke", summary="Revoke an API key immediately")
def admin_revoke_key(key_id: str, request: Request) -> dict[str, Any]:
    container = get_container(request)
    with container.db.session() as db:
        ok = revoke_api_key(db, key_id)
    if not ok:
        raise HTTPException(status_code=404, detail="API key not found")
    return {"id": key_id, "revoked": True}


@router.post("/keys/{key_id}/rotate", summary="Revoke old key and issue replacement key")
def admin_rotate_key(key_id: str, request: Request) -> dict[str, Any]:
    container = get_container(request)
    with container.db.session() as db:
        res = rotate_api_key(db, key_id)
        if res is None:
            raise HTTPException(status_code=404, detail="API key not found")
        new_rec, plaintext = res
        data = _serialize_key(new_rec)
    data["rotated_from_id"] = key_id
    data["api_key"] = plaintext
    data["notice"] = "Store this replacement API key securely now; it will never be shown again."
    return data
