#!/usr/bin/env bash
# Render one round's HTML and judge each rendering against its reference screenshot.
# The method scripts call this after every round. Rerun it to fill any gaps.
# Usage: bash scripts/eval.sh ROUND_DIR DATASET
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ $# -ne 2 ]]; then
    echo "Usage: $0 ROUND_DIR DATASET" >&2
    exit 2
fi
round_dir=$1
dataset=$2
judge_model=gpt-5.2  # Judge model ID, sent to OPENAI_BASE_URL.

python -m rubse.render --input "$round_dir/output.jsonl" --workers "${RENDER_WORKERS:-8}"

# RUN_JUDGE=0 renders only; the next round needs the renderings but not the scores.
if [[ "${RUN_JUDGE:-1}" == "1" ]]; then
    python -m rubse.judge --input "$round_dir/output.jsonl" --model "$judge_model" \
        --data "${DATA_ROOT:-data}/$dataset" --workers "${JUDGE_WORKERS:-16}"
fi
