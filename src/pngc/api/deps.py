"""FastAPI dependencies for API key auth, scope/IP checks, rate limits, quotas, and admin auth."""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import Depends, Header, HTTPException, Request, status

from pngc.config import Settings
from pngc.logging_metrics import RATE_LIMIT_REJECTIONS_TOTAL
from pngc.queue.worker import JobDispatcher
from pngc.security.api_keys import (
    AuthenticatedKey,
    authenticate_api_key,
    check_ip_allowlist,
    verify_admin_secret,
)
from pngc.security.rate_limit import (
    RateLimiter,
    check_monthly_quota,
    seconds_until_next_month,
)
from pngc.storage.blob_store import BlobStore
from pngc.storage.db import Database


@dataclass(slots=True)
class AppStateContainer:
    """Runtime dependencies stored on FastAPI app.state."""

    settings: Settings
    db: Database
    blob_store: BlobStore
    rate_limiter: RateLimiter
    dispatcher: JobDispatcher
    redis_client: object | None = None


def get_container(request: Request) -> AppStateContainer:
    return request.app.state.container


def _extract_client_ip(request: Request, trust_proxy_headers: bool) -> str | None:
    if trust_proxy_headers:
        xff = request.headers.get("x-forwarded-for")
        if xff:
            return xff.split(",")[0].strip()
    return request.client.host if request.client else None


def _extract_api_key(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
) -> str | None:
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    if x_api_key:
        return x_api_key.strip()
    return None


def require_admin(
    request: Request,
    x_admin_secret: str | None = Header(default=None),
) -> None:
    container = get_container(request)
    if not verify_admin_secret(x_admin_secret, container.settings.admin_secret):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing admin secret",
        )


def require_api_key(required_scope: str, cost: int = 1):
    """Dependency factory enforcing API key auth, IP allowlist, scope, rate limit, and quota."""

    def _dependency(
        request: Request,
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None),
    ) -> AuthenticatedKey:
        container = get_container(request)
        raw_key = _extract_api_key(authorization, x_api_key)
        if not raw_key:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing API key (provide Authorization: Bearer <key> or X-API-Key)",
                headers={"WWW-Authenticate": "Bearer"},
            )

        with container.db.session() as db:
            principal = authenticate_api_key(db, raw_key)

        if principal is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or revoked API key",
                headers={"WWW-Authenticate": "Bearer"},
            )

        client_ip = _extract_client_ip(request, container.settings.trust_proxy_headers)
        if not check_ip_allowlist(client_ip, principal.ip_allowlist):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Client IP address is not in key allowlist",
            )

        if required_scope not in principal.scopes:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"API key lacks required scope: {required_scope}",
            )

        # Token-bucket rate limit
        rl_decision = container.rate_limiter.consume(
            principal.id,
            rpm=principal.rate_limit_rpm,
            burst=principal.rate_burst,
            cost=cost,
        )
        if not rl_decision.allowed:
            RATE_LIMIT_REJECTIONS_TOTAL.labels(reason="rate_limit").inc()
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded",
                headers={"Retry-After": str(rl_decision.retry_after_seconds)},
            )

        # Monthly quota check (skip for read-usage so users can always inspect their quota)
        if required_scope != "read-usage":
            with container.db.session() as db:
                ok, reason = check_monthly_quota(
                    db,
                    key_id=principal.id,
                    quota_bytes=principal.monthly_quota_bytes,
                    quota_requests=principal.monthly_quota_requests,
                )
            if not ok:
                RATE_LIMIT_REJECTIONS_TOTAL.labels(reason="monthly_quota").inc()
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=reason or "Monthly quota exceeded",
                    headers={"Retry-After": str(seconds_until_next_month())},
                )

        return principal

    return Depends(_dependency)
