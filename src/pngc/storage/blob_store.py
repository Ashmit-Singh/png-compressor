"""Temporary object storage (local disk TTL store + S3-compatible adapter)."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Protocol

_SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class BlobStore(Protocol):
    """Protocol for temporary compressed output storage with TTL expiry."""

    def put(self, key: str, data: bytes, ttl_seconds: int) -> str: ...
    def get(self, key: str) -> bytes | None: ...
    def delete(self, key: str) -> None: ...
    def cleanup_expired(self) -> int: ...
    def presigned_get_url(self, key: str, expires_in: int = 3600) -> str | None: ...


def _validate_blob_key(key: str) -> str:
    if not key or not _SAFE_KEY_RE.match(key) or ".." in key:
        raise ValueError(f"Unsafe blob key: {key!r}")
    return key


class LocalDiskBlobStore:
    """Stores temporary compressed artifacts on disk with sidecar TTL metadata."""

    def __init__(self, base_dir: str | Path) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _paths(self, key: str) -> tuple[Path, Path]:
        safe = _validate_blob_key(key)
        return self.base_dir / f"{safe}.bin", self.base_dir / f"{safe}.meta.json"

    def put(self, key: str, data: bytes, ttl_seconds: int) -> str:
        blob_path, meta_path = self._paths(key)
        expires_at = time.time() + max(1, ttl_seconds)
        blob_path.write_bytes(data)
        meta_path.write_text(json.dumps({"expires_at": expires_at}), encoding="utf-8")
        return key

    def get(self, key: str) -> bytes | None:
        blob_path, meta_path = self._paths(key)
        if not blob_path.exists():
            return None
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if time.time() > float(meta.get("expires_at", 0)):
                    self.delete(key)
                    return None
            except Exception:
                pass
        return blob_path.read_bytes()

    def delete(self, key: str) -> None:
        blob_path, meta_path = self._paths(key)
        blob_path.unlink(missing_ok=True)
        meta_path.unlink(missing_ok=True)

    def cleanup_expired(self) -> int:
        removed = 0
        now = time.time()
        for meta_path in self.base_dir.glob("*.meta.json"):
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if now > float(meta.get("expires_at", 0)):
                    key = meta_path.name[: -len(".meta.json")]
                    self.delete(key)
                    removed += 1
            except Exception:
                continue
        return removed

    def presigned_get_url(self, key: str, expires_in: int = 3600) -> str | None:
        return None


class S3BlobStore:
    """S3 / MinIO compatible temporary object store."""

    def __init__(
        self,
        *,
        bucket: str,
        endpoint_url: str | None = None,
        access_key: str | None = None,
        secret_key: str | None = None,
        region: str = "us-east-1",
    ) -> None:
        import boto3  # type: ignore[import-not-found]

        self.bucket = bucket
        self.client = boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name=region,
        )

    def put(self, key: str, data: bytes, ttl_seconds: int) -> str:
        safe = _validate_blob_key(key)
        expires_at = str(int(time.time() + max(1, ttl_seconds)))
        self.client.put_object(
            Bucket=self.bucket,
            Key=safe,
            Body=data,
            Metadata={"expires_at": expires_at},
        )
        return safe

    def get(self, key: str) -> bytes | None:
        safe = _validate_blob_key(key)
        try:
            resp = self.client.get_object(Bucket=self.bucket, Key=safe)
            meta = resp.get("Metadata", {})
            exp = float(meta.get("expires_at", 0))
            if exp and time.time() > exp:
                self.delete(safe)
                return None
            return resp["Body"].read()
        except Exception:
            return None

    def delete(self, key: str) -> None:
        safe = _validate_blob_key(key)
        self.client.delete_object(Bucket=self.bucket, Key=safe)

    def cleanup_expired(self) -> int:
        return 0  # Handled by S3 lifecycle rules or on-read expiry

    def presigned_get_url(self, key: str, expires_in: int = 3600) -> str | None:
        safe = _validate_blob_key(key)
        try:
            return self.client.generate_presigned_url(
                "get_object",
                Params={"Bucket": self.bucket, "Key": safe},
                ExpiresIn=max(1, expires_in),
            )
        except Exception:
            return None
