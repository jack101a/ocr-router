# syntax=docker/dockerfile:1

FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/opt/hf-cache \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

WORKDIR /build

COPY requirements.txt pyproject.toml ./
COPY src ./src
COPY scripts/fetch_paddle_models.py ./scripts/fetch_paddle_models.py
RUN pip install --prefix=/install -r requirements.txt \
    && pip install --prefix=/install --no-deps .

# Pre-fetch Indra OCR (default) + PP-OCRv5 EN/Devanagari (lazy fallback) weights.
# Kept separate from /app/data so image updates refresh models cleanly.
ARG PREFETCH_INDRA=true
ARG INDRA_VARIANT=default
ARG PREFETCH_PADDLE=true
RUN mkdir -p /opt/hf-cache /opt/models && if [ "$PREFETCH_INDRA" = "true" ]; then \
      PYTHONPATH=/install/lib/python3.11/site-packages python -c \
      "import indra_ocr; indra_ocr.load(threads=1, variant='${INDRA_VARIANT}'); print('Indra weights cached')"; \
    fi && if [ "$PREFETCH_PADDLE" = "true" ]; then \
      python scripts/fetch_paddle_models.py /opt/models; \
    fi


FROM python:3.11-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/opt/hf-cache \
    OCR_HOST=0.0.0.0 \
    OCR_PORT=8787 \
    OCR_DB_PATH=/app/data/router.db \
    OCR_SPOOL_DIR=/app/.spool \
    OCR_MODELS_DIR=/app/models \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    ORT_INTRA_OP_NUM_THREADS=1 \
    ORT_INTER_OP_NUM_THREADS=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      libgomp1 \
      libglib2.0-0 \
      libgl1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -r -u 10001 -m appuser \
    && mkdir -p /app /app/data /app/.spool /app/models /opt/hf-cache

COPY --from=builder /install /usr/local
COPY --from=builder /opt/hf-cache /opt/hf-cache
COPY --from=builder /opt/models /app/models
COPY --chown=appuser:appuser pyproject.toml README.md ./
COPY --chown=appuser:appuser src ./src

RUN chown -R appuser:appuser /app /opt/hf-cache

USER appuser
WORKDIR /app

EXPOSE 8787

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8787/health', timeout=3)" || exit 1

CMD ["python", "-m", "ocr_router.server"]
