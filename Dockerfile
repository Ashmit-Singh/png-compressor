FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install runtime libs (libjpeg/zlib/libgomp for Pillow/NumPy/SciPy)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    zlib1g \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
COPY migrations ./migrations

# Install package plus Redis, S3, Postgres, and optional native PNG accelerators
RUN pip install --upgrade pip && \
    pip install ".[redis,s3]" psycopg2-binary && \
    (pip install ".[native]" || echo "Optional native wheels unavailable for this arch; using built-in engine")

RUN useradd --create-home --shell /bin/bash pngc && \
    mkdir -p /app/data/blobs && \
    chown -R pngc:pngc /app

USER pngc

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/v1/health')" || exit 1

CMD ["uvicorn", "pngc.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
