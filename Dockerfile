FROM ubuntu:24.04

ENV PATH="/opt/venv/bin:${PATH}" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    NIRS_DIR=/opt/nirs NIRS_NGL=0 DJANGO_DB_PATH=/data/db.sqlite3

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ca-certificates curl libcurl4t64 libgomp1 python3-venv tesseract-ocr tesseract-ocr-rus \
    && rm -rf /var/lib/apt/lists/*

# Official precompiled Linux CPU release. No compiler or model weights needed.
RUN mkdir -p /opt/nirs/llama /opt/nirs/models \
    && curl --fail --location --retry 3 --connect-timeout 15 --max-time 120 \
       -o /tmp/llama.tar.gz https://github.com/ggml-org/llama.cpp/releases/download/b13132/llama-b13132-bin-ubuntu-x64.tar.gz \
    && echo '881768c96a88784bfd9e90e68855612ab3929a03c2e58c80b5492fa396588529  /tmp/llama.tar.gz' | sha256sum -c - \
    && tar -xzf /tmp/llama.tar.gz -C /opt/nirs/llama --strip-components=1 \
    && rm /tmp/llama.tar.gz \
    && /opt/nirs/llama/llama-server --version

WORKDIR /app
COPY requirements.txt ./
RUN python3 -m venv /opt/venv && pip install --no-cache-dir -r requirements.txt

COPY manage.py settings.py ./
COPY chat ./chat
RUN useradd --system --uid 10001 --create-home app \
    && mkdir -p /data \
    && touch /app/llama-preview.log \
    && chown app /data /app/llama-preview.log

USER app
EXPOSE 8000
CMD ["/bin/sh", "-ec", "python manage.py migrate --noinput && exec python manage.py runserver 0.0.0.0:8000 --noreload"]
