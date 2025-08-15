# syntax=docker/dockerfile:1

ARG BASE_IMAGE=pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf \
    TRANSFORMERS_CACHE=/opt/hf/transformers \
    HF_DATASETS_CACHE=/opt/hf/datasets \
    PYTHONPATH=/workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
        git git-lfs build-essential \
        ffmpeg \
        libgl1 libglib2.0-0 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && git lfs install

WORKDIR /workspace

# Copy requirement spec and install
COPY docker/requirements.txt /tmp/requirements.txt
RUN python -m pip install --upgrade pip \
    && python -m pip install --no-cache-dir -r /tmp/requirements.txt

# Copy project
COPY . /workspace

# Optional: create cache dirs with write perms
RUN mkdir -p ${HF_HOME} ${TRANSFORMERS_CACHE} ${HF_DATASETS_CACHE} \
    && chmod -R 777 ${HF_HOME}

# Default command opens a bash; use run script to launch training
CMD ["bash"]


