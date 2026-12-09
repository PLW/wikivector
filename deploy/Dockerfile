ARG PYTHON_BASE_IMAGE
FROM ${PYTHON_BASE_IMAGE}

ARG UV_VERSION
ARG SOURCE_REVISION=unversioned
ARG LOCK_SHA256=unknown
LABEL org.opencontainers.image.title="wikivector" \
      org.opencontainers.image.description="Shared A10/H100 dump ingestion, pinned E5 encoding and verified selection environment" \
      org.opencontainers.image.revision="${SOURCE_REVISION}" \
      io.wikivector.requirements.sha256="${LOCK_SHA256}"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HOME=/data/cache/huggingface \
    XDG_CACHE_HOME=/tmp/cache \
    TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor \
    RUFF_CACHE_DIR=/tmp/ruff \
    MYPY_CACHE_DIR=/tmp/mypy \
    HYPOTHESIS_STORAGE_DIRECTORY=/tmp/hypothesis \
    WV_CONFIG=/app/configs/a10.yaml \
    WV_ARTIFACT_ROOT=/data/artifacts \
    WV_CACHE_ROOT=/data/cache \
    WV_TOKENIZER_CACHE=/data/cache/huggingface/hub \
    WV_MODEL_CACHE=/data/cache/huggingface/hub \
    WV_REPORT_ROOT=/data/reports

WORKDIR /app
# The offline deployment tests execute the real Makefile and documented commands.
# Bookworm's slim Python base does not include GNU Make. Pin the small Debian
# package; its only required library dependency is provided by the base image.
RUN apt-get update \
    && apt-get install --no-install-recommends -y make=4.3-4.1 \
    && test "$(dpkg-query -W -f='${Version}' make)" = '4.3-4.1' \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.lock /app/requirements.lock
# Torch's locked cu128 wheels provide CUDA user-space libraries. The host supplies
# the NVIDIA driver through Container Toolkit; this image does not install drivers.
RUN python -m pip install --no-cache-dir --require-hashes -r requirements.lock \
    && python -c "import importlib.metadata; assert importlib.metadata.version('uv') == '${UV_VERSION}'"

COPY pyproject.toml README.md LICENSE /app/
COPY src /app/src
RUN python -m pip install --no-cache-dir --no-deps --no-build-isolation . \
    && python -m pip check
COPY configs /app/configs
# Packaged offline deployment tests inspect these reviewed static inputs. Never
# copy private target environment files into the image.
COPY Makefile /app/Makefile
COPY docs/PHASE7.md docs/PHASE8.md docs/phase5_cpu_workflow_manifest.json /app/docs/
COPY docs/MODERN_AI_QUERY_SPEC.md docs/MODERN_AI_RUNBOOK.md docs/modern-ai-query-bank-v1.csv /app/docs/
COPY docs/LECTURE_QA_RUNBOOK.md docs/QA_GENERATION_SMOKE.md docs/QA_DATASET_RUNBOOK.md docs/QA_REVIEW_UI.md /app/docs/
COPY deploy/Dockerfile deploy/compose.yaml deploy/images.lock.json deploy/a10.env.example deploy/h100.env.example /app/deploy/
COPY .github/workflows/ci.yml /app/.github/workflows/ci.yml
COPY tests /app/tests
COPY experiments /app/experiments
COPY scripts /app/scripts
COPY examples /app/examples
COPY schemas /app/schemas

# Compose supplies the calling user's numeric uid/gid for host bind mounts.
# A standalone invocation has a non-root default as well.
USER 10001:10001
CMD ["wikivector", "doctor", "--device", "cpu", "--json"]
