#!/usr/bin/env bash
# Qwen3-VL-32B-Instruct: Direct, then 10 rounds each of naïve self-evolution and RubSE,
# on UI2Code-Real, Design2Code, and Design2Code-HARD.
# Start the vLLM server in another terminal first: bash scripts/serve_qwen.sh qwen3-vl-32b
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

model=Qwen/Qwen3-VL-32B-Instruct
# The server started by scripts/serve_qwen.sh. Change it if the server runs elsewhere.
export BASE_URL=http://127.0.0.1:8001/v1
datasets=${DATASETS:-"UI2Code-Real Design2Code Design2Code-HARD"}

for dataset in $datasets; do
    bash scripts/direct.sh "$model" "$dataset"
    bash scripts/naive.sh "$model" "$dataset"
    bash scripts/rubse.sh "$model" "$dataset"
done
python -m rubse.summarize --output "${OUTPUT_ROOT:-outputs}"
