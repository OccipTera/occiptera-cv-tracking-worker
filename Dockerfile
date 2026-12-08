# syntax=docker/dockerfile:1.7

ARG PYTHON_IMAGE=python:3.12-slim-bookworm

# The shared core package (occiptera-cv-core), built into /core. With a build context named core-src (the monorepo and
# local builds: --build-context core-src=<core checkout>) it is installed from that folder; without one it is installed from
# the release tag pinned in requirements_core.txt, using a read token passed as the BuildKit secret "core_token".
FROM scratch AS core-src
FROM python:3.12-slim AS core
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates && rm -rf /var/lib/apt/lists/*
COPY requirements_core.txt /tmp/requirements_core.txt
RUN --mount=type=secret,id=core_token --mount=type=bind,from=core-src,target=/src/core,rw \
    set -eu; \
    if [ -f /src/core/pyproject.toml ]; then \
        pip install --no-cache-dir --no-deps --target /core /src/core; \
    else \
        git config --global url."https://x-access-token:$(cat /run/secrets/core_token)@github.com/".insteadOf "https://github.com/"; \
        pip install --no-cache-dir --no-deps --target /core -r /tmp/requirements_core.txt; \
    fi

# GPU tracking worker (SAM 2). Two stages:
#   build   - installs the Python packages and SAM 2 into a virtual environment
#   runtime - copies only that environment, with no compiler, git or pip cache
#
# The base is plain Debian + Python: the PyTorch wheels carry their own CUDA libraries, and the
# NVIDIA container runtime supplies the driver at start-up, so no CUDA base image is needed.
# Only the default checkpoint is baked in; the others are downloaded on first use onto the
# checkpoint volume (see tracking_worker/checkpoints.py and cvf_core/domain/catalog.yaml).

FROM ${PYTHON_IMAGE} AS build

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=0

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install torch==2.13.0 torchvision==0.28.0

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install \
    numpy==2.5.2 \
    pillow==13.0.0 \
    opencv-python-headless==5.0.0.93 \
    matplotlib==3.11.1 \
    hydra-core==1.3.8 \
    iopath==0.1.10 \
    tqdm==4.70.0 \
    decord==0.6.0 \
    azure-storage-blob==12.25.0 \
    azure-identity==1.25.1

# Packages the queue worker needs beyond the SAM 2 stack (its handlers import parts of the API package).
COPY requirements_worker.txt /tmp/requirements_worker.txt
RUN --mount=type=cache,target=/root/.cache/pip pip install -r /tmp/requirements_worker.txt

# SAM 2 at a pinned commit. Its optional CUDA post-processing extension is not built (it needs the
# CUDA compiler); SAM 2 runs without it, as the previous image did.
ARG SAM2_GIT_REF=2b90b9f5ceec907a1c18123530e92e794ad901a4
RUN git clone --depth 1 https://github.com/facebookresearch/sam2.git /opt/sam2 \
    && cd /opt/sam2 \
    && git fetch --depth 1 origin ${SAM2_GIT_REF} \
    && git checkout ${SAM2_GIT_REF} \
    && pip install --no-build-isolation --no-deps . \
    && rm -rf /opt/sam2/.git /opt/sam2/checkpoints /opt/sam2/notebooks /opt/sam2/demo /opt/sam2/assets

# The default checkpoint, verified. Keep these in step with the default model in cvf_core/domain/catalog.yaml
# (a test checks that they are).
ARG SAM2_CHECKPOINT_NAME=sam2.1_hiera_base_plus.pt
ARG SAM2_CHECKPOINT_URL=https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt
ARG SAM2_CHECKPOINT_SHA256=a2345aede8715ab1d5d31b4a509fb160c5a4af1970f199d9054ccfb746c004c5
ADD --checksum=sha256:${SAM2_CHECKPOINT_SHA256} ${SAM2_CHECKPOINT_URL} /opt/sam2/checkpoints/${SAM2_CHECKPOINT_NAME}


FROM ${PYTHON_IMAGE} AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH="/opt" \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

# The upgrade takes the Debian security fixes that the base image does not carry yet.
RUN apt-get update \
    && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Unprivileged runtime user. /scratch holds the video cache and temporary datasets (mount a volume
# there). The checkpoint folder belongs to that user so a volume mounted on it starts with the baked
# default checkpoint and can receive the others.
RUN useradd --uid 10001 --create-home app \
    && mkdir -p /scratch \
    && chown app /scratch

COPY --from=build /opt/venv /opt/venv
COPY --from=build /opt/sam2 /opt/sam2
RUN chown -R app /opt/sam2/checkpoints

# Worker code and the packages it imports. Tests are excluded by .dockerignore.
COPY tracking_worker/ /opt/tracking_worker/
# No local defaults in the image: the package's appsettings.json points at the emulators and is left out of the build. A
# container takes its settings from its environment and the settings store only.
COPY appsettings.image.json /opt/tracking_worker/appsettings.json
# The shared core package (queue, blob, settings, domain, auth, logging), built in the "core" stage above.
COPY --from=core /core/ /opt/

ENV UPLOAD_DIR=/scratch \
    SAM2_VIDEO_CACHE_DIR=/scratch/videos \
    SAM2_CHECKPOINT_DIR=/opt/sam2/checkpoints \
    WORKER_MODE=loop \
    WORKER_QUEUES=jobs-tracking,jobs-reanchor

LABEL org.opencontainers.image.title="cv-foundry-worker-tracking"

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3     CMD ["python", "-m", "cvf_core.worker.liveness", "--max-age", "180"]
USER app
WORKDIR /opt
CMD ["python", "-m", "tracking_worker.main"]
