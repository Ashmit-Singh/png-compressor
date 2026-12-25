"""SSRF-safe HTTP(S) image fetcher with DNS IP-range filtering and redirect/size caps."""

from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urljoin, urlparse

import httpx


class SSRFBlockedError(ValueError):
    """Raised when a URL fails SSRF validation or safety limits."""


def _is_forbidden_ip(ip_str: str) -> bool:
    """Return True if IP is private, loopback, link-local, multicast, reserved, or unspecified."""
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return True

    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        mapped = ip.ipv4_mapped
        if (
            mapped.is_private
            or mapped.is_loopback
            or mapped.is_link_local
            or mapped.is_multicast
            or mapped.is_reserved
            or mapped.is_unspecified
        ):
            return True

    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_safe_url(url: str, *, allow_private: bool = False) -> list[str]:
    """Validate URL scheme/host and ensure all resolved DNS IPs are public."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise SSRFBlockedError(f"Unsupported URL scheme: {parsed.scheme!r}")
    if parsed.username or parsed.password:
        raise SSRFBlockedError("URL credentials are not allowed")
    hostname = parsed.hostname
    if not hostname:
        raise SSRFBlockedError("URL missing hostname")

    port = parsed.port or (443 if parsed.scheme == "https" else 80)

    # Check literal IP directly if hostname is already an IP
    try:
        ipaddress.ip_address(hostname)
        ips = [hostname]
    except ValueError:
        try:
            infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise SSRFBlockedError(f"DNS resolution failed for {hostname!r}") from exc
        ips = sorted({info[4][0] for info in infos if info[4]})
        if not ips:
            raise SSRFBlockedError(f"No addresses resolved for {hostname!r}")

    if not allow_private:
        for ip_str in ips:
            if _is_forbidden_ip(ip_str):
                raise SSRFBlockedError(f"Blocked non-public target address {ip_str} for {hostname!r}")

    return ips


def fetch_url_safely(
    url: str,
    *,
    max_bytes: int,
    timeout_seconds: float = 10.0,
    max_redirects: int = 3,
    allow_private: bool = False,
    transport: httpx.BaseTransport | None = None,
) -> bytes:
    """Download remote image bytes safely with per-hop SSRF validation and streaming size cap."""
    current_url = url
    with httpx.Client(
        follow_redirects=False,
        timeout=timeout_seconds,
        transport=transport,
    ) as client:
        for hop in range(max_redirects + 1):
            validate_safe_url(current_url, allow_private=allow_private)
            with client.stream("GET", current_url) as resp:
                if resp.status_code in (301, 302, 303, 307, 308):
                    location = resp.headers.get("location")
                    if not location:
                        raise SSRFBlockedError("Redirect response missing Location header")
                    if hop >= max_redirects:
                        raise SSRFBlockedError(f"Exceeded max redirects ({max_redirects})")
                    current_url = urljoin(current_url, location)
                    continue

                if resp.status_code != 200:
                    raise SSRFBlockedError(f"Remote server returned HTTP {resp.status_code}")

                content_len = resp.headers.get("content-length")
                if content_len is not None:
                    try:
                        if int(content_len) > max_bytes:
                            raise SSRFBlockedError(
                                f"Remote Content-Length {content_len} exceeds max {max_bytes}"
                            )
                    except ValueError:
                        pass

                buf = bytearray()
                for chunk in resp.iter_bytes(chunk_size=65536):
                    buf.extend(chunk)
                    if len(buf) > max_bytes:
                        raise SSRFBlockedError(f"Remote payload exceeded max_bytes={max_bytes}")
                return bytes(buf)

    raise SSRFBlockedError(f"Exceeded max redirects ({max_redirects})")
