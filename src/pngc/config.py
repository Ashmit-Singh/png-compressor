"""Application configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Service configuration with safe defaults for local development and production."""

    model_config = SettingsConfigDict(
        env_prefix="PNGC_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: Literal["dev", "prod", "test"] = "dev"

    # Security & API docs
    admin_secret: str = "dev-admin-secret-change-in-prod"
    require_https_docs: bool = False
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:8000", "http://127.0.0.1:8000"]
    )
    trust_proxy_headers: bool = True

    # Persistence & Queue
    database_url: str = "sqlite:///./data/pngc.db"
    redis_url: str | None = None

    # Blob Storage
    storage_backend: Literal["local", "s3"] = "local"
    local_storage_dir: str = "./data/blobs"
    blob_ttl_seconds: int = 3600
    s3_endpoint_url: str | None = None
    s3_bucket: str = "pngc-outputs"
    s3_access_key: str | None = None
    s3_secret_key: str | None = None
    s3_region: str = "us-east-1"

    # Resource / Bomb / Request Limits
    max_file_bytes: int = 20 * 1024 * 1024  # 20 MiB
    max_width: int = 16384
    max_height: int = 16384
    max_pixels: int = 64_000_000
    max_batch_files: int = 20
    job_timeout_seconds: float = 30.0
    worker_concurrency: int = 2

    # SSRF Protection
    ssrf_allow_private: bool = False
    ssrf_max_redirects: int = 3
    ssrf_timeout_seconds: float = 10.0

    # Rate Limit & Quota Defaults
    default_rate_limit_rpm: int = 60
    default_rate_burst: int = 15
    default_monthly_quota_bytes: int = 1_073_741_824  # 1 GiB
    default_monthly_quota_requests: int = 10_000


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
