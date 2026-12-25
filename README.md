# PNGC — Production PNG Compression Service & CLI

PNGC is a production-grade PNG compression engine, REST API, worker queue, and CLI supporting both **bit-exact lossless** compression and **SSIM-bounded perceptual lossy** palette quantization.

---

## Project Tree

```text
.
├── .env.example
├── .github/workflows/ci.yml
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── README.md
├── benchmarks/
│   └── benchmark.py
├── migrations/
│   └── 001_initial.sql
├── sdks/
│   ├── js/pngc-client.mjs
│   └── python/pngc_client.py
├── src/pngc/
│   ├── __init__.py
│   ├── config.py
│   ├── logging_metrics.py
│   ├── api/
│   │   ├── app.py
│   │   ├── deps.py
│   │   ├── routes_admin.py
│   │   ├── routes_compress.py
│   │   └── routes_usage.py
│   ├── cli/
│   │   └── main.py
│   ├── engine/
│   │   ├── color_reduce.py
│   │   ├── entropy.py
│   │   ├── filters.py
│   │   ├── interlacing.py
│   │   ├── metrics.py
│   │   ├── pipeline.py
│   │   ├── png_chunks.py
│   │   ├── quantizer.py
│   │   ├── validator.py
│   │   └── workflow.py
│   ├── mcp/
│   │   └── server.py
│   ├── queue/
│   │   └── worker.py
│   ├── security/
│   │   ├── api_keys.py
│   │   ├── rate_limit.py
│   │   └── ssrf.py
│   ├── storage/
│   │   ├── blob_store.py
│   │   ├── db.py
│   │   └── models.py
│   └── web/
│       └── index.html
└── tests/
    ├── __init__.py
    ├── corpus_gen.py
    ├── test_api_endpoints.py
    ├── test_cli.py
    ├── test_pipeline_properties.py
    ├── test_security_storage.py
    ├── test_stage_chunks_validator.py
    ├── test_stage_color_interlace.py
    ├── test_stage_filters_entropy.py
    └── test_stage_quantizer_metrics.py
```

---

## 9-Stage Compression Pipeline

1. **Decode & Validate (`validator.py`)**: Magic-byte signature check (`\x89PNG\r\n\x1a\n`), chunk CRC32 validation, pre-allocation `IHDR` dimension/pixel caps, and bounded `zlib` inflation checks to defeat decompression bombs.
2. **Metadata Filtering (`png_chunks.py`)**: Strips `tEXt`, `zTXt`, `iTXt`, `eXIf`, `tIME`, `pHYs`, etc., with `keep_metadata=none|color|all` (preserving `iCCP`, `gAMA`, `cHRM`, `sRGB`, `sBIT` under `color`).
3. **Color & Bit-Depth Reduction (`color_reduce.py`)**: Losslessly drops opaque alpha (`RGBA -> RGB`), collapses equal RGB (`RGB/A -> Gray/GrayA`), converts `<=256`-color images to indexed palettes (`PLTE` + compact `tRNS`), packs `1/2/4`-bit sub-byte scanlines, and losslessly reduces 16-bit images where `hi == lo`.
4. **Alpha Hygiene (`color_reduce.py`)**: Zeroes RGB channels under fully transparent pixels (`alpha == 0`) to maximize LZ77 compressibility.
5. **Lossy Perceptual Quantization (`quantizer.py`)**: Weighted median cut + perceptual K-means refinement (premultiplied-alpha-aware) + adjustable Floyd-Steinberg dithering, iterating palette size and dithering to minimize bytes while staying at or above the SSIM threshold (falling back to lossless if unattainable).
6. **Filter Optimization (`filters.py`)**: Vectorized evaluation of all 5 PNG filters (`None`, `Sub`, `Up`, `Average`, `Paeth`) plus per-scanline adaptive heuristics (`MinSum`, `Entropy`, `Bigrams`, `BigEnt`, and incremental `Brute` on small images).
7. **Entropy Coding & IDAT Merging (`entropy.py`)**: Evaluates multiple DEFLATE strategies (`Z_DEFAULT_STRATEGY`, `Z_FILTERED`, `Z_RLE`, `Z_HUFFMAN_ONLY`, `Z_FIXED`) plus optional Zopfli iterations (`zopfli` / `pyoxipng` when installed), merging all `IDAT` payloads into one canonical chunk.
8. **Interlacing (`interlacing.py`)**: De-interlaces Adam7 inputs to progressive scanlines by default unless `keep_interlaced=true`.
9. **Final Verification (`pipeline.py`)**: Re-decodes output bytes and asserts bit-exactness (lossless) or `SSIM >= quality_target` (lossy). Never returns an output larger than the input.

---

## Presets

| Preset | Mode | Effort / Target |
|---|---|---|
| `fast` | Lossless | Fast filters + zlib level 6 |
| `balanced` | Lossless | 5 uniform + 4 adaptive filters + multi-strategy zlib (or Zopfli 15 iters) |
| `max` | Lossless | Balanced + incremental Brute filter + full DEFLATE sweep (or Zopfli 100+ iters) |
| `forensic` | Lossless | Bit-exact RGBA (including RGB under `alpha=0`) + preserves all metadata chunks + skips `oxipng` chunk mutation |
| `lossy-high` | Lossy | Palette quantization bounded by `SSIM >= 0.98` |
| `lossy-balanced` | Lossy | Palette quantization bounded by `SSIM >= 0.95` |
| `lossy-aggressive` | Lossy | Palette quantization bounded by `SSIM >= 0.90` + `max` filter/entropy |

---

## Auditable Provenance, Multi-Metric Quality & Workflows

- **`AuditReceipt` v1.1**: Every compression run emits deterministic provenance (`input_sha256`, `output_sha256`, `input_pixel_sha256`, `output_pixel_sha256`, `pixels_bit_exact`, `chunks_preserved`, `chunks_stripped`, `deterministic: true`, `ssim`, `ms_ssim`, `dssim`, `psnr`, `delta_e_mean`, `delta_e_p95`).
  - API: pass `audit=true` to `POST /v1/compress` (embedded in JSON for `output=url`, or downloadable via `X-Audit-Receipt-Url` -> `GET /v1/audits/{token}`).
  - CLI: `pngc compress photo.png --preset forensic --audit photo.audit.json` (or `--print-audit`).
- **Declarative Multi-Step Workflows (`POST /v1/pipeline` & MCP `run_pipeline`)**: Chain `validate`, `compress`, `assert_quality` (`bit_exact`, `min_ssim`, `min_ms_ssim`, `max_delta_e_mean`, `max_delta_e_p95`), `emit_variant` (`png`/`webp`/`avif`/`jxl` when supported and smaller), and `audit` in one request.
- **CDN & Delivery Negotiation**: `/v1/artifacts/{token}`, `/v1/audits/{token}`, and `/v1/jobs/{job_id}/result` emit `ETag` (SHA-256), `Cache-Control: private, max-age=..., immutable`, and honor `If-None-Match` (`304 Not Modified`). Artifact downloads also support `Accept: image/webp` / `?format=webp` with `Vary: Accept`.
- **BYOS Presigned Downloads**: When `PNGC_STORAGE_BACKEND=s3`, `output=url` and `/v1/pipeline` responses include `direct_download_url` for direct S3/R2/MinIO downloads.
- **Soft-Limit Quota Warnings**: `/v1/compress` returns `X-Quota-Remaining-Requests`, `X-Quota-Remaining-Bytes`, `X-Quota-Used-Percent`, and `X-Quota-Warning` (`none` | `approaching` >=80% | `critical` >=95%).

---

## First-Party MCP Server (AI Agent Integration)

PNGC ships a zero-dependency JSON-RPC 2.0 stdio MCP server exposing:
- `compress_png`
- `compare_presets`
- `audit_png_quality`
- `list_presets_and_capabilities`
- `run_pipeline`

```bash
pngc mcp
```

Example MCP client config:

```json
{
  "mcpServers": {
    "pngc": {
      "command": "pngc",
      "args": ["mcp"]
    }
  }
}
```

---

## Quickstart

### Local Development

```bash
cp .env.example .env
pip install -e ".[dev]"
uvicorn pngc.api.app:app --reload --port 8000
```

Open `http://127.0.0.1:8000/` for the drag-and-drop comparison UI, or `http://127.0.0.1:8000/docs` for OpenAPI/Swagger.

### Docker Compose (API + Redis Worker + PostgreSQL)

```bash
PNGC_ADMIN_SECRET=$(python -c "import secrets; print(secrets.token_urlsafe(32))") docker compose up --build
```

### Running Tests & Benchmarks

```bash
pytest -v
PYTHONPATH=src:. python benchmarks/benchmark.py --json bench.json
```

---

## CLI Usage

```bash
# Lossless max compression
pngc compress photo.png --preset max -o photo.min.png

# Lossy compression bounded at SSIM >= 0.90
pngc compress photo.png --preset max --lossy 90 -o photo.q90.png
```

---

## API Examples

### 1. Create an API Key (Admin)

```bash
curl -s -X POST http://127.0.0.1:8000/v1/admin/keys \
  -H "X-Admin-Secret: dev-admin-secret-change-in-prod" \
  -H "Content-Type: application/json" \
  -d '{"name":"web-app","plan":"pro","rate_limit_rpm":120}'
```

### 2. Compress a PNG (`curl`)

```bash
# Binary output with metrics in X-* headers
curl -X POST http://127.0.0.1:8000/v1/compress \
  -H "Authorization: Bearer pngc_live_YOUR_KEY" \
  -F "file=@input.png" \
  -F "preset=lossy-balanced" \
  -D headers.txt \
  -o output.png

# URL output (JSON metadata + TTL download URL)
curl -X POST http://127.0.0.1:8000/v1/compress \
  -H "X-API-Key: pngc_live_YOUR_KEY" \
  -H "Content-Type: application/json" \
  -d '{"url":"https://example.com/image.png","preset":"max","output":"url"}'
```

### 3. Python SDK

```python
from sdks.python.pngc_client import PngcClient

with PngcClient("http://127.0.0.1:8000", "pngc_live_YOUR_KEY") as client:
    compressed, headers = client.compress_file("input.png", preset="lossy-high")
    open("output.png", "wb").write(compressed)
    print(headers["x-savings-percent"], headers["x-quality-score"])
```

### 4. JavaScript SDK (Node 22+ / Browser ESM)

```javascript
import fs from "node:fs";
import { PngcClient } from "./sdks/js/pngc-client.mjs";

const client = new PngcClient("http://127.0.0.1:8000", "pngc_live_YOUR_KEY");
const blob = new Blob([fs.readFileSync("input.png")], { type: "image/png" });
const res = await client.compressBlob(blob, "input.png", { preset: "balanced" });
fs.writeFileSync("output.png", res.bytes);
console.log(`Saved ${res.savingsPercent}% (SSIM=${res.qualityScore})`);
```

---

## Security & Robustness Notes

- **API Keys**: `pngc_live_` + 32 CSPRNG bytes (`secrets.token_urlsafe(32)`). Only the SHA-256 hash is persisted in SQL; authentication compares digests in constant time (`hmac.compare_digest`).
- **Rate Limiting & Quotas**: Atomic Redis Lua token-bucket limiter (with thread-safe in-memory fallback when `PNGC_REDIS_URL` is unset) plus monthly request and byte quotas returning `429` with `Retry-After`.
- **SSRF Defense**: Remote URLs are restricted to `http`/`https`, validated via DNS resolution before connecting, stripped of embedded credentials, capped at 3 redirects (each hop re-validated), and streamed up to `PNGC_MAX_FILE_BYTES`.
- **Privacy & Telemetry**: Structured JSON logs and `usage_records` store byte counts and timings only — never image payloads or user filenames.
- **HTTPS Docs**: Setting `PNGC_REQUIRE_HTTPS_DOCS=true` blocks `/docs`, `/redoc`, and `/openapi.json` over unencrypted HTTP.

---

## Honest Tradeoffs & Limitations

- **`max` preset latency**: Evaluating all 5 uniform filters, 4 adaptive heuristics, incremental `Brute` filter search, and multi-strategy DEFLATE (or 100+ Zopfli iterations when `zopfli` is installed) is CPU-intensive. Use `fast` or `balanced` for synchronous low-latency paths and `/v1/compress/batch` with Redis workers for `max`.
- **Pure-Python fallback vs native Rust/C**: When `pyoxipng`/`zopfli` wheels are not installed, the built-in Python/NumPy/zlib engine provides full pipeline coverage and deterministic correctness, but `zopfli` iterative bit-level Huffman optimization and multi-threaded Rust `oxipng` achieve a few percent extra savings at higher speeds when enabled via `pip install ".[native]"` / Docker.
- **Lossy mode is not bit-exact**: Perceptual palette quantization alters pixel values and applies dithering when needed. Smooth synthetic gradients with thousands of unique shades cannot always hit `SSIM >= 0.98` in an 8-bit 256-color palette; in those cases, PNGC automatically falls back to lossless encoding so the requested SSIM floor is never violated.
- **SSIM vs Butteraugli**: The built-in metric suite computes alpha-aware Rec.709 SSIM, DSSIM, Multi-Scale SSIM (`MS-SSIM`), PSNR, and CIEDE2000 (mean/p95 ΔE00) via NumPy/SciPy rather than Google's Butteraugli.
