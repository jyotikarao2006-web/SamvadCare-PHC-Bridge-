FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    USE_TF=0 \
    TRANSFORMERS_NO_TF=1

# System packages for WeasyPrint (PDF generation with Indic HarfBuzz shaping) & healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libffi8 \
    libgdk-pixbuf-2.0-0 \
    libpango-1.0-0 \
    libpangocairo-1.0-0 \
    libpangoft2-1.0-0 \
    shared-mime-info \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt gunicorn whitenoise

COPY phc_core ./phc_core
COPY tools ./tools
COPY web ./web
COPY docker/entrypoint.sh /app/docker/entrypoint.sh

RUN sed -i 's/\r$//' /app/docker/entrypoint.sh \
    && chmod +x /app/docker/entrypoint.sh \
    && mkdir -p /app/data/media /app/models \
    && cd /app/web \
    && DJANGO_SECRET_KEY=build-only-key python manage.py collectstatic --noinput

WORKDIR /app/web
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/login/ >/dev/null || exit 1

ENTRYPOINT ["/app/docker/entrypoint.sh"]
