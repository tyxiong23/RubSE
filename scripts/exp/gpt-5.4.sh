#!/usr/bin/env bash
# GPT-5.4: Direct, then 10 rounds each of naïve self-evolution and RubSE,
# on UI2Code-Real, Design2Code, and Design2Code-HARD.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# Model ID sent to OPENAI_BASE_URL. Change it if your endpoint names the model differently.
model=gpt-5.4
datasets=${DATASETS:-"UI2Code-Real Design2Code Design2Code-HARD"}

for dataset in $datasets; do
    bash scripts/direct.sh "$model" "$dataset"
    bash scripts/naive.sh "$model" "$dataset"
    bash scripts/rubse.sh "$model" "$dataset"
done
python -m rubse.summarize --output "${OUTPUT_ROOT:-outputs}"
