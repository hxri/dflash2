#!/usr/bin/env bash
set -euo pipefail

if ! command -v uv >/dev/null 2>&1; then
  echo "Error: uv is not installed. Install it first: https://docs.astral.sh/uv/getting-started/installation/"
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

TARGET_MODEL="${TARGET_MODEL:-Qwen/Qwen3-4B}"
DRAFT_MODEL="${DRAFT_MODEL:-z-lab/Qwen3-4B-DFlash-b16}"
DATASET="${DATASET:-gsm8k}"
MAX_SAMPLES="${MAX_SAMPLES:-128}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
TEMPERATURE="${TEMPERATURE:-0.0}"
REFINE_PASSES="${REFINE_PASSES:-2}"
INSTALL_FLASH_ATTN="${INSTALL_FLASH_ATTN:-1}"
FLASH_ATTN_WHEEL_URL="${FLASH_ATTN_WHEEL_URL:-https://github.com/adithyaxx/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu13torch2.11cxx11abiTRUE-cp312-cp312-linux_x86_64.whl}"

echo "==> Ensuring Python 3.12 is available via uv"
uv python install 3.12

echo "==> Creating/updating virtual environment (.venv)"
if [[ ! -d .venv ]]; then
  uv venv --python 3.12 .venv
fi
source .venv/bin/activate

echo "==> Syncing DFlash + Transformers dependencies"
uv sync --extra transformers

if [[ "$INSTALL_FLASH_ATTN" == "1" ]]; then
  echo "==> Installing FlashAttention wheel"
  uv pip install --python .venv/bin/python "$FLASH_ATTN_WHEEL_URL"
fi

echo "==> Running DFlash refine benchmark"
echo "    target model : $TARGET_MODEL"
echo "    draft model  : $DRAFT_MODEL"
echo "    dataset      : $DATASET"
echo "    max samples  : $MAX_SAMPLES"
echo "    refine passes: $REFINE_PASSES"

python -m dflash.benchmark_refine \
  --model "$TARGET_MODEL" \
  --draft-model "$DRAFT_MODEL" \
  --dataset "$DATASET" \
  --max-samples "$MAX_SAMPLES" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --temperature "$TEMPERATURE" \
  --refine-passes "$REFINE_PASSES"
