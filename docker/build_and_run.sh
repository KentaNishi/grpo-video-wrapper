#!/usr/bin/env bash
set -euo pipefail

IMAGE_NAME=${IMAGE_NAME:-grpo-video-h100:latest}
CONTAINER_NAME=${CONTAINER_NAME:-grpo-video-test}
GPU_IDS=${GPU_IDS:-all}
WORKDIR=${WORKDIR:-/workspace}

# Build using project root Dockerfile (uses pyproject.toml and local flash-attn wheel)
docker build -f Dockerfile -t ${IMAGE_NAME} .

# Run
docker run --rm -it \
  --gpus "device=${GPU_IDS}" \
  --name ${CONTAINER_NAME} \
  -e HF_HOME=/opt/hf \
  -e TRANSFORMERS_CACHE=/opt/hf/transformers \
  -e HF_DATASETS_CACHE=/opt/hf/datasets \
  -v $(pwd):${WORKDIR} \
  -w ${WORKDIR} \
  ${IMAGE_NAME} bash


