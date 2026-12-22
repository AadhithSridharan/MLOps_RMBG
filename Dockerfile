FROM python:3.11-slim

# cu128 supports Blackwell GPUs (RTX 50xx) as well as older ones (T4, A100, ...).
# Use --build-arg TORCH_INDEX=cpu for a smaller CPU-only image.
ARG TORCH_INDEX=cu128

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/tmp/hf \
    MODEL_DIR=/models/RMBG-2.0

WORKDIR /srv

# Versions are pinned in requirements-torch.txt (shared with CI).
COPY requirements-torch.txt .
RUN pip install -r requirements-torch.txt \
        --index-url https://download.pytorch.org/whl/${TORCH_INDEX}

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app

RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /models \
    && chown -R appuser /models /srv
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/ready', timeout=4).status==200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

# Build metadata LAST: the commit SHA changes every build, and Docker rebuilds every layer
# after the first one that changed, so putting this earlier would reinstall torch each time.
# CI passes --build-arg GIT_SHA=<commit>; /info reports it.
ARG GIT_SHA=unknown
ENV GIT_SHA=${GIT_SHA}
LABEL org.opencontainers.image.revision=${GIT_SHA} \
      org.opencontainers.image.source="https://github.com/AadhithSridharan/MLOps_RMBG"
