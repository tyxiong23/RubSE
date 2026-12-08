#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then
    echo "Usage: $0 {qwen3-vl-32b|qwen3.5-9b|qwen3.6-35b-a3b} [vllm serve arguments]"
    exit $(( $# == 0 ))
fi

server_args=(--generation-config auto)
case "$1" in
    qwen3-vl-32b)
        checkpoint=Qwen/Qwen3-VL-32B-Instruct
        port=8001
        ;;
    qwen3.5-9b)
        checkpoint=Qwen/Qwen3.5-9B
        port=8002
        server_args+=(--reasoning-parser qwen3)
        ;;
    qwen3.6-35b-a3b)
        checkpoint=Qwen/Qwen3.6-35B-A3B
        port=8003
        server_args+=(--reasoning-parser qwen3)
        ;;
    *)
        echo "Unknown Qwen model: $1" >&2
        exit 2
        ;;
esac
shift

exec vllm serve "$checkpoint" --host 127.0.0.1 --port "$port" \
    --tensor-parallel-size "${QWEN_TP_SIZE:-4}" --max-model-len "${QWEN_MAX_MODEL_LEN:-131072}" \
    "${server_args[@]}" "$@"
