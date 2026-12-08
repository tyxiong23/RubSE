#!/usr/bin/env bash
# RubSE from the Direct draft. Each round runs EVOLVE, SELECT, and IMPROVE on the
# previous HTML and rendering, then adds the selected rubric to the history.
# Run scripts/direct.sh first.
# Usage: bash scripts/rubse.sh MODEL DATASET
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
run_dir=${OUTPUT_ROOT:-outputs}/$(basename "$model")/$dataset
prev=$run_dir/direct/round_0

for round in $(seq 1 "${ROUNDS:-10}"); do
    out=$run_dir/rubse/round_$round
    python -m rubse.inference --method rubse --model "$model" ${BASE_URL:+--base-url "$BASE_URL"} \
        --data "${DATA_ROOT:-data}/$dataset" --prev "$prev" --output "$out" \
        --workers "${WORKERS:-8}" ${LIMIT:+--limit "$LIMIT"} ${MAX_TOKENS:+--max-tokens "$MAX_TOKENS"}
    bash scripts/eval.sh "$out" "$dataset"
    prev=$out
done
