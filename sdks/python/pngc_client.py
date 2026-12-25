"""Minimal Python SDK client for the PNGC Compression API."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx


class PngcClient:
    """Synchronous Python SDK for PNGC."""

    def __init__(self, base_url: str, api_key: str, timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "PngcClient":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def compress_file(
        self,
        path: str | Path,
        *,
        preset: str = "balanced",
        mode: str | None = None,
        quality_target: float | None = None,
        keep_metadata: str = "none",
        max_colors: int = 256,
        dithering: float | None = None,
        output: str = "binary",
    ) -> tuple[bytes, dict[str, str]] | dict[str, Any]:
        """Compress a local PNG file and return bytes+headers or URL JSON metadata."""
        p = Path(path)
        data: dict[str, str] = {
            "preset": preset,
            "keep_metadata": keep_metadata,
            "max_colors": str(max_colors),
            "output": output,
        }
        if mode is not None:
            data["mode"] = mode
        if quality_target is not None:
            data["quality_target"] = str(quality_target)
        if dithering is not None:
            data["dithering"] = str(dithering)

        with p.open("rb") as fh:
            resp = self._client.post(
                "/v1/compress",
                files={"file": (p.name, fh, "image/png")},
                data=data,
            )
        resp.raise_for_status()
        if output == "url":
            return resp.json()
        return resp.content, dict(resp.headers)

    def compress_url(
        self,
        image_url: str,
        *,
        preset: str = "balanced",
        output: str = "url",
        **kwargs: Any,
    ) -> bytes | dict[str, Any]:
        payload = {"url": image_url, "preset": preset, "output": output, **kwargs}
        resp = self._client.post("/v1/compress", json=payload)
        resp.raise_for_status()
        return resp.json() if output == "url" else resp.content

    def compress_batch(self, paths: list[str | Path], *, preset: str = "balanced") -> dict[str, Any]:
        files = []
        opened = []
        try:
            for item in paths:
                p = Path(item)
                fh = p.open("rb")
                opened.append(fh)
                files.append(("files", (p.name, fh, "image/png")))
            resp = self._client.post("/v1/compress/batch", files=files, data={"preset": preset})
            resp.raise_for_status()
            return resp.json()
        finally:
            for fh in opened:
                fh.close()

    def get_job(self, job_id: str) -> dict[str, Any]:
        resp = self._client.get(f"/v1/jobs/{job_id}")
        resp.raise_for_status()
        return resp.json()

    def download_job_result(self, job_id: str) -> bytes:
        resp = self._client.get(f"/v1/jobs/{job_id}/result")
        resp.raise_for_status()
        return resp.content

    def get_usage(self) -> dict[str, Any]:
        resp = self._client.get("/v1/usage")
        resp.raise_for_status()
        return resp.json()
