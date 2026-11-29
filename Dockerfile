FROM node:22-bookworm-slim AS frontend
WORKDIR /build
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim-bookworm AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
    VERITRACE_ENV=production VERITRACE_DATA_DIR=/data \
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-production.txt requirements-production-lock.txt ./
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-production.txt -c requirements-production-lock.txt \
    && pip check
COPY backend/ ./backend/
COPY docs/model-checksums.json ./docs/model-checksums.json
COPY --from=frontend /build/dist ./frontend/dist
RUN useradd --uid 10001 --create-home appuser \
    && mkdir -p /data /app/models/baseline-vit /app/models/general-siglip /app/models/face-features \
    && chown appuser:appuser /data
USER 10001:10001
EXPOSE 8000
# One worker and one replica: job queue and model instances are process-local.
CMD ["python", "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--limit-concurrency", "16", "--timeout-keep-alive", "5", "--timeout-graceful-shutdown", "120", "--no-proxy-headers"]
