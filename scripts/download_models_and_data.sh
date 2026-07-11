#!/usr/bin/env bash
# Download models and datasets for afflora_text_embedding.
# Usage: bash scripts/download_models_and_data.sh [0.6B|4B|8B|all]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODELS_DIR="${MODELS_DIR:-$ROOT/models}"
DATA_DIR="${DATA_DIR:-$ROOT/data}"
SIZE="${1:-all}"

declare -A MODEL_REPOS
MODEL_REPOS["0.6B"]="Qwen/Qwen3-Embedding-0.6B"
MODEL_REPOS["4B"]="Qwen/Qwen3-Embedding-4B"
MODEL_REPOS["8B"]="Qwen/Qwen3-Embedding-8B"

echo "============================================"
echo "  afflora_text_embedding — downloads"
echo "  Models → $MODELS_DIR"
echo "  Data   → $DATA_DIR"
echo "============================================"
echo ""

download_model() {
  local size="$1"
  local repo="${MODEL_REPOS[$size]}"
  local target="$MODELS_DIR/Qwen3-Embedding-$size"

  if [ -d "$target" ] && [ -f "$target/config.json" ]; then
    echo "[skip] Model $size already exists at $target"
    return 0
  fi

  echo "[download] Model $size: $repo → $target"
  mkdir -p "$MODELS_DIR"

  if command -v modelscope &>/dev/null; then
    modelscope download --model "$repo" --local_dir "$target"
  elif command -v huggingface-cli &>/dev/null; then
    huggingface-cli download "$repo" --local-dir "$target"
  else
    python -c "
from huggingface_hub import snapshot_download
snapshot_download('$repo', local_dir='$target', local_dir_use_symlinks=False)
print('Downloaded $repo')
"
  fi
  echo "[ok] Model $size downloaded"
}

download_dataset() {
  local dataset="$1"
  local config="${2:-}"
  echo "[download] Dataset: $dataset ${config:+($config)}"
  export HF_HOME="${HF_HOME:-$DATA_DIR/hf_home}"
  export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$DATA_DIR/hf_datasets_cache}"
  mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE"

  python -c "
from datasets import load_dataset
ds = load_dataset('$dataset', '$config' or None)
print(f'Downloaded $dataset: {list(ds.keys())}')
"
  echo "[ok] Dataset $dataset ready"
}

# Models
for sz in "0.6B" "4B" "8B"; do
  if [ "$SIZE" = "all" ] || [ "$SIZE" = "$sz" ]; then
    download_model "$sz"
  fi
done

echo ""

# Datasets
download_dataset "BeIR/scifact" "corpus"
download_dataset "BeIR/scifact" "queries"
download_dataset "BeIR/scifact-qrels"
download_dataset "mteb/stsbenchmark-sts"

echo ""
echo "============================================"
echo "  Done."
echo "============================================"
