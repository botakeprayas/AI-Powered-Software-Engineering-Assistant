# syntax=docker/dockerfile:1
# The API image. No secret is ever written here: the key arrives at run time from a file.
ARG PYTHON_VERSION=3.13
FROM python:${PYTHON_VERSION}-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# git is needed for freshness checks and churn. The repositories are mounted read-only and are
# owned by another user, so git must be told it may read them.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && git config --system --add safe.directory '*'

WORKDIR /app

# CPU-only torch keeps the image small. Use another index for a GPU build of the API itself.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
COPY requirements.txt ./requirements.txt
RUN pip install torch --index-url ${TORCH_INDEX_URL} \
    && pip install -r requirements.txt

RUN useradd --uid 10001 --create-home --home-dir /home/app --shell /usr/sbin/nologin app \
    && mkdir -p /var/lib/assistant /var/lib/hf \
    && chown -R app:app /var/lib/assistant /var/lib/hf

COPY api ./api
COPY core ./core
COPY services ./services

USER app
ENV HOME=/home/app \
    HF_HOME=/var/lib/hf \
    XDG_CACHE_HOME=/var/lib/assistant/cache \
    INDEX_DIR=/var/lib/assistant/indexes

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD ["python", "-c", "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).status == 200 else 1)"]

# One process on purpose: the per-repository lock works only inside one process.
CMD ["uvicorn", "api.main:create", "--factory", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]