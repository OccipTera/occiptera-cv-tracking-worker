# syntax=docker/dockerfile:1.7

ARG CUDA_IMAGE_TAG=13.0.0-devel-ubuntu24.04

FROM nvidia/cuda:${CUDA_IMAGE_TAG}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH="/opt"

ARG SAM2_GIT_REF=2b90b9f5ceec907a1c18123530e92e794ad901a4

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
    python3.12 \
    python3.12-venv \
    python3.12-dev \
    git \
    curl \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python3.12 -m venv /opt/venv \
    && python -m pip install --upgrade pip setuptools wheel

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install \
    torch==2.13.0 \
    torchvision==0.28.0

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install \
    numpy==2.5.2 \
    pillow==12.3.0 \
    opencv-python==5.0.0.93 \
    matplotlib==3.11.1 \
    hydra-core==1.3.5 \
    iopath==0.1.10 \
    tqdm==4.70.0 \
    decord==0.6.0 \
    azure-storage-blob==12.25.0 \
    azure-identity==1.25.1 \
    nats-py==2.9.0

WORKDIR /opt
RUN git clone --depth 1 https://github.com/facebookresearch/sam2.git /opt/sam2
WORKDIR /opt/sam2
RUN git fetch --depth 1 origin ${SAM2_GIT_REF} \
    && git checkout ${SAM2_GIT_REF} \
    && pip install --no-build-isolation --no-deps .

# Download all three SAM2 models
RUN mkdir -p /opt/sam2/checkpoints

# Base+ model (default)
ARG BASE_PLUS_URL=https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt
ARG BASE_PLUS_NAME=sam2.1_hiera_base_plus.pt
RUN curl -fL --retry 3 --retry-delay 5 \
    -o "/opt/sam2/checkpoints/${BASE_PLUS_NAME}" \
    "${BASE_PLUS_URL}"

# Large model 
ARG LARGE_URL=https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
ARG LARGE_NAME=sam2.1_hiera_large.pt
RUN curl -fL --retry 3 --retry-delay 5 \
    -o "/opt/sam2/checkpoints/${LARGE_NAME}" \
    "${LARGE_URL}"

# Tiny model
ARG TINY_URL=https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
ARG TINY_NAME=sam2.1_hiera_tiny.pt
RUN curl -fL --retry 3 --retry-delay 5 \
    -o "/opt/sam2/checkpoints/${TINY_NAME}" \
    "${TINY_URL}"

COPY workers/ /opt/workers/
# The worker poller imports the shared logging client (common_logging) to
# publish curated tracking.* events to NATS (plan CENTRALIZED-LOGGING-PLAN.md
# §3.6). It does NOT import the rest of the Tracking API.
COPY common_logging/ /opt/common_logging/
COPY tracking_api/blob/ /opt/tracking_api/blob/
COPY tracking_api/config/__init__.py /opt/tracking_api/config/__init__.py
COPY tracking_api/config/settings.json /opt/tracking_api/config/settings.json

RUN mkdir -p /opt/tracking_jobs

WORKDIR /opt
CMD ["python", "workers/services/tracking_service.py"]
