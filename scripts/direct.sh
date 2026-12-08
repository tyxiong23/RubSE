#!/usr/bin/env bash
# Direct generation: the round-0 draft that both self-evolution methods start from.
# Usage: bash scripts/direct.sh MODEL DATASET
# MODEL is the model ID. Requests go to OPENAI_BASE_URL, or to BASE_URL when it is set
# (a local vLLM server). Outputs go to OUTPUT_ROOT/<last part of MODEL>/DATASET.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ $# -ne 2 ]]; then
    echo "Usage: $0 MODEL DATASET" >&2
    exit 2
fi
model=$1
dataset=$2
out=${OUTPUT_ROOT:-outputs}/$(basename "$model")/$dataset/direct/round_0

python -m rubse.inference --method direct --model "$model" ${BASE_URL:+--base-url "$BASE_URL"} \
    --data "${DATA_ROOT:-data}/$dataset" --output "$out" --workers "${WORKERS:-8}" ${LIMIT:+--limit "$LIMIT"} ${MAX_TOKENS:+--max-tokens "$MAX_TOKENS"}
bash scripts/eval.sh "$out" "$dataset"
