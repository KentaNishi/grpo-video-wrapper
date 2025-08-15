#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   HF_TOKEN=... bash docker/prepull_hf_assets.sh \
#     --models google/gemma-3-4b-it \
#     --datasets Video-R1 Video-R1-datad \
#     --cache /opt/hf

if ! command -v huggingface-cli >/dev/null 2>&1; then
  python -m pip install --no-cache-dir "huggingface_hub[cli]>=0.24.6"
fi

MODELS=()
DATASETS=()
CACHE_DIR=${HF_HOME:-/opt/hf}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --models)
      shift
      while [[ $# -gt 0 && $1 != --* ]]; do MODELS+=("$1"); shift; done ;;
    --datasets)
      shift
      while [[ $# -gt 0 && $1 != --* ]]; do DATASETS+=("$1"); shift; done ;;
    --cache)
      CACHE_DIR="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

mkdir -p "$CACHE_DIR"

if [[ -n "${HF_TOKEN:-}" ]]; then
  huggingface-cli login --token "$HF_TOKEN" --add-to-git-credential --non-interactive || true
fi

for m in "${MODELS[@]:-}"; do
  echo "[HF PREPULL] model: $m"
  huggingface-cli download "$m" --local-dir "$CACHE_DIR/models--${m//\//--}" --exclude "*.safetensors.index.json" || true
done

for d in "${DATASETS[@]:-}"; do
  echo "[HF PREPULL] dataset: $d"
  huggingface-cli download "$d" --repo-type dataset --local-dir "$CACHE_DIR/datasets--${d//\//--}" || true
done

echo "[HF PREPULL] done"


