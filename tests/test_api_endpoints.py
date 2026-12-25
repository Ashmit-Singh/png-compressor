"""Integration tests for FastAPI endpoints, auth, admin, batch jobs, rate limits, and metrics."""

from __future__ import annotations

import io
import time
import zipfile

from fastapi.testclient import TestClient

from pngc.api.app import create_app
from pngc.config import Settings
from tests.corpus_gen import gen_corpus


def _make_client(tmp_path, **overrides) -> TestClient:
    cfg = Settings(
        environment="test",
        admin_secret="super-admin-secret",
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        local_storage_dir=str(tmp_path / "blobs"),
        **overrides,
    )
    return TestClient(create_app(cfg))


def test_admin_key_crud_and_auth(tmp_path) -> None:
    with _make_client(tmp_path) as client:
        # Bad admin secret -> 401
        r_unauth = client.post("/v1/admin/keys", json={"name": "k1"}, headers={"X-Admin-Secret": "wrong"})
        assert r_unauth.status_code == 401

        # Create key
        r_create = client.post(
            "/v1/admin/keys",
            json={"name": "svc-a", "plan": "pro", "rate_limit_rpm": 120, "rate_burst": 10},
            headers={"X-Admin-Secret": "super-admin-secret"},
        )
        assert r_create.status_code == 201
        created = r_create.json()
        key_id = created["id"]
        api_key = created["api_key"]
        assert api_key.startswith("pngc_live_")

        # List keys never exposes plaintext or hash
        r_list = client.get("/v1/admin/keys", headers={"X-Admin-Secret": "super-admin-secret"})
        assert r_list.status_code == 200
        item = r_list.json()["keys"][0]
        assert "api_key" not in item and "key_hash" not in item

        # Update key
        r_patch = client.patch(
            f"/v1/admin/keys/{key_id}",
            json={"plan": "enterprise", "scopes": ["compress", "read-usage"]},
            headers={"X-Admin-Secret": "super-admin-secret"},
        )
        assert r_patch.status_code == 200
        assert r_patch.json()["plan"] == "enterprise"

        # Rotate key
        r_rot = client.post(
            f"/v1/admin/keys/{key_id}/rotate",
            headers={"X-Admin-Secret": "super-admin-secret"},
        )
        assert r_rot.status_code == 200
        new_key = r_rot.json()["api_key"]
        assert new_key != api_key

        # Old key is revoked (401), new key works
        assert client.get("/v1/usage", headers={"Authorization": f"Bearer {api_key}"}).status_code == 401
        assert client.get("/v1/usage", headers={"X-API-Key": new_key}).status_code == 200

        # Batch scope was removed -> 403
        sample = gen_corpus()["icon"]
        r_forbidden = client.post(
            "/v1/compress/batch",
            files=[("files", ("icon.png", sample, "image/png"))],
            headers={"Authorization": f"Bearer {new_key}"},
        )
        assert r_forbidden.status_code == 403

        # Revoke new key
        new_id = r_rot.json()["id"]
        assert (
            client.post(
                f"/v1/admin/keys/{new_id}/revoke",
                headers={"X-Admin-Secret": "super-admin-secret"},
            ).status_code
            == 200
        )
        assert client.get("/v1/usage", headers={"X-API-Key": new_key}).status_code == 401


def test_compress_binary_url_ssrf_and_usage(tmp_path) -> None:
    with _make_client(tmp_path) as client:
        key = client.post(
            "/v1/admin/keys",
            json={"name": "main"},
            headers={"X-Admin-Secret": "super-admin-secret"},
        ).json()["api_key"]

        sample = gen_corpus()["screenshot"]

        # 1. Binary output
        r_bin = client.post(
            "/v1/compress",
            files={"file": ("shot.png", sample, "image/png")},
            data={"preset": "balanced", "output": "binary"},
            headers={"Authorization": f"Bearer {key}"},
        )
        assert r_bin.status_code == 200
        assert r_bin.headers["content-type"] == "image/png"
        assert int(r_bin.headers["x-compressed-size"]) <= int(r_bin.headers["x-original-size"])
        assert r_bin.headers["x-bit-exact"] == "true"

        # 2. URL output -> fetch artifact
        r_url = client.post(
            "/v1/compress",
            files={"file": ("shot.png", sample, "image/png")},
            data={"preset": "lossy-balanced", "output": "url"},
            headers={"X-API-Key": key},
        )
        assert r_url.status_code == 200
        meta = r_url.json()
        assert meta["quality_score"] >= 0.95
        art = client.get(meta["download_url"], headers={"X-API-Key": key})
        assert art.status_code == 200
        assert art.content[:8] == b"\x89PNG\r\n\x1a\n"

        # 3. SSRF block
        r_ssrf = client.post(
            "/v1/compress",
            json={"url": "http://127.0.0.1:8080/internal.png"},
            headers={"Authorization": f"Bearer {key}"},
        )
        assert r_ssrf.status_code == 400

        # 4. Bad magic bytes rejected
        r_bad = client.post(
            "/v1/compress",
            files={"file": ("fake.png", b"not-a-png", "image/png")},
            headers={"Authorization": f"Bearer {key}"},
        )
        assert r_bad.status_code == 400

        # 5. Usage endpoint & health & metrics
        usage = client.get("/v1/usage", headers={"Authorization": f"Bearer {key}"}).json()
        assert usage["current_month"]["requests"] == 2
        assert usage["current_month"]["bytes_in"] == len(sample) * 2
        assert client.get("/v1/health").json()["status"] == "ok"
        assert b"pngc_http_requests_total" in client.get("/metrics").content


def test_batch_job_end_to_end(tmp_path) -> None:
    with _make_client(tmp_path) as client:
        key = client.post(
            "/v1/admin/keys",
            json={"name": "batch-user"},
            headers={"X-Admin-Secret": "super-admin-secret"},
        ).json()["api_key"]

        corpus = gen_corpus()
        r_batch = client.post(
            "/v1/compress/batch",
            files=[
                ("files", ("icon.png", corpus["icon"], "image/png")),
                ("files", ("pixel.png", corpus["pixel_art"], "image/png")),
            ],
            data={"preset": "fast"},
            headers={"Authorization": f"Bearer {key}"},
        )
        assert r_batch.status_code == 202
        job_id = r_batch.json()["job_id"]

        status_data = None
        for _ in range(40):
            status_data = client.get(f"/v1/jobs/{job_id}", headers={"Authorization": f"Bearer {key}"}).json()
            if status_data["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)
        assert status_data is not None
        assert status_data["status"] == "completed"
        assert status_data["summary"]["succeeded"] == 2

        res_zip = client.get(f"/v1/jobs/{job_id}/result", headers={"Authorization": f"Bearer {key}"})
        assert res_zip.status_code == 200
        with zipfile.ZipFile(io.BytesIO(res_zip.content)) as zf:
            names = zf.namelist()
            assert len(names) == 2
            for name in names:
                assert zf.read(name)[:8] == b"\x89PNG\r\n\x1a\n"


def test_rate_limit_ip_allowlist_and_https_docs(tmp_path) -> None:
    with _make_client(tmp_path, require_https_docs=True) as client:
        # Docs blocked over plain HTTP when require_https_docs=True
        assert client.get("/docs").status_code == 403
        # Allowed when X-Forwarded-Proto=https
        assert client.get("/docs", headers={"X-Forwarded-Proto": "https"}).status_code == 200

        # Burst=2 rate limit
        key = client.post(
            "/v1/admin/keys",
            json={"name": "rl", "rate_limit_rpm": 60, "rate_burst": 2},
            headers={"X-Admin-Secret": "super-admin-secret"},
        ).json()["api_key"]

        assert client.get("/v1/usage", headers={"X-API-Key": key}).status_code == 200
        assert client.get("/v1/usage", headers={"X-API-Key": key}).status_code == 200
        r3 = client.get("/v1/usage", headers={"X-API-Key": key})
        assert r3.status_code == 429
        assert int(r3.headers["retry-after"]) >= 1

        # IP allowlist mismatch -> 403
        key_ip = client.post(
            "/v1/admin/keys",
            json={"name": "ip-restricted", "ip_allowlist": ["203.0.113.0/24"]},
            headers={"X-Admin-Secret": "super-admin-secret"},
        ).json()["api_key"]
        r_ip = client.get(
            "/v1/usage",
            headers={"X-API-Key": key_ip, "X-Forwarded-For": "198.51.100.5"},
        )
        assert r_ip.status_code == 403


def test_audit_receipt_etag_forensic_quota_warnings_and_health(tmp_path) -> None:
    with _make_client(tmp_path) as client:
        # Enriched health endpoint
        health = client.get("/v1/health").json()
        assert health["status"] == "ok"
        assert "version" in health
        assert "imagequant" in health["native_accelerators"]
        assert health["delivery_codecs"]["png"] is True
        assert health["license_policy"]["bundled_ai_weights"] is False
        assert health["presets"]["forensic"]["preserves_all_metadata"] is True

        # Low request quota (5) so 4th request = 80% ("approaching"), 5th = 100% ("critical")
        key = client.post(
            "/v1/admin/keys",
            json={"name": "audit-key", "monthly_quota_requests": 5, "rate_limit_rpm": 120, "rate_burst": 20},
            headers={"X-Admin-Secret": "super-admin-secret"},
        ).json()["api_key"]
        sample = gen_corpus()["icon"]

        # 1. Binary compress with audit=true and forensic preset
        r1 = client.post(
            "/v1/compress",
            files={"file": ("icon.png", sample, "image/png")},
            data={"preset": "forensic", "audit": "true", "output": "binary"},
            headers={"Authorization": f"Bearer {key}"},
        )
        assert r1.status_code == 200
        assert r1.headers["x-bit-exact"] == "true"
        assert r1.headers["x-quota-warning"] == "none"
        assert len(r1.headers["x-input-sha256"]) == 64
        assert len(r1.headers["x-output-sha256"]) == 64
        audit_url = r1.headers["x-audit-receipt-url"]

        # Fetch audit receipt + ETag 304 conditional check
        ra = client.get(audit_url, headers={"Authorization": f"Bearer {key}"})
        assert ra.status_code == 200
        assert "immutable" in ra.headers["cache-control"]
        etag = ra.headers["etag"]
        receipt = ra.json()
        assert receipt["preset"] == "forensic"
        assert receipt["output_sha256"] == r1.headers["x-output-sha256"]
        ra_304 = client.get(audit_url, headers={"Authorization": f"Bearer {key}", "If-None-Match": etag})
        assert ra_304.status_code == 304

        # 2. URL output with embedded audit + artifact ETag 304
        r2 = client.post(
            "/v1/compress",
            files={"file": ("icon.png", sample, "image/png")},
            data={"preset": "fast", "audit": "true", "output": "url"},
            headers={"Authorization": f"Bearer {key}"},
        )
        assert r2.status_code == 200
        body2 = r2.json()
        assert body2["audit"]["pixels_bit_exact"] is True
        art = client.get(body2["download_url"], headers={"Authorization": f"Bearer {key}"})
        assert art.status_code == 200
        assert art.headers["vary"] == "Accept"
        assert art.headers["x-master-format"] == "png"
        assert art.headers["x-delivery-format"] == "png"
        art_304 = client.get(
            body2["download_url"],
            headers={"Authorization": f"Bearer {key}", "If-None-Match": art.headers["etag"]},
        )
        assert art_304.status_code == 304

        # Content negotiation on artifact route (WebP if smaller and supported, else PNG master)
        art_webp = client.get(
            body2["download_url"],
            headers={"Authorization": f"Bearer {key}", "Accept": "image/webp"},
        )
        assert art_webp.status_code == 200
        assert art_webp.headers["x-master-format"] == "png"
        assert art_webp.headers["x-delivery-format"] in ("webp", "png")
        if art_webp.headers["x-delivery-format"] == "webp":
            assert art_webp.headers["content-type"] == "image/webp"
            assert len(art_webp.content) < len(art.content)

        # 3. Third request (60%) -> none
        r3 = client.post(
            "/v1/compress",
            files={"file": ("icon.png", sample, "image/png")},
            data={"preset": "fast"},
            headers={"Authorization": f"Bearer {key}"},
        )
        assert r3.status_code == 200
        assert r3.headers["x-quota-warning"] == "none"

        # 4. Fourth request (80%) -> approaching
        r4 = client.post(
            "/v1/compress",
            files={"file": ("icon.png", sample, "image/png")},
            data={"preset": "fast"},
            headers={"Authorization": f"Bearer {key}"},
        )
        assert r4.status_code == 200
        assert r4.headers["x-quota-warning"] == "approaching"
        assert float(r4.headers["x-quota-used-percent"]) == 80.0

        # 5. Fifth request (100%) -> critical (and /v1/usage reflects it)
        r5 = client.post(
            "/v1/compress",
            files={"file": ("icon.png", sample, "image/png")},
            data={"preset": "fast"},
            headers={"Authorization": f"Bearer {key}"},
        )
        assert r5.status_code == 200
        assert r5.headers["x-quota-warning"] == "critical"
        usage = client.get("/v1/usage", headers={"Authorization": f"Bearer {key}"}).json()
        assert usage["current_month"]["quota_warning"] == "critical"
        assert usage["current_month"]["used_percent"] == 100.0
