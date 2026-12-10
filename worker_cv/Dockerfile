FROM python:3.12-slim

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    YOLO_CONFIG_DIR=/tmp/Ultralytics

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libglib2.0-0 \
    libgl1 \
    libpq5 \
    && rm -rf /var/lib/apt/lists/*

# Install lightweight CPU PyTorch first (or CUDA wheel when TORCH_INDEX_URL is overridden on GPU Spot workers)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url ${TORCH_INDEX_URL}

COPY worker_cv/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY shared /app/shared
COPY backend/app/models.py /app/orm_models.py
COPY worker_cv /app

# Normalize any CRLF line endings from Windows checkouts to LF inside Linux container
RUN python -c "import pathlib; [p.write_bytes(p.read_bytes().replace(b'\r\n', b'\n')) for p in pathlib.Path('/app').rglob('*.py')]"

CMD ["celery", "-A", "worker.celery_app", "worker", "--loglevel=info", "--concurrency=2"]
