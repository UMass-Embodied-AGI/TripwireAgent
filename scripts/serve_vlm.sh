#!/usr/bin/env bash
# Serve the tripwires' VLM in the foreground (trip/vlm_serve.py, in vlm-venv).
#   bash scripts/serve_vlm.sh [port, default 21009]
# then, in the evaluation's shell:  export VLM_SERVER=http://127.0.0.1:21009
# VLM_MODEL replaces the default model (Qwen/Qwen3.5-9B).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$ROOT"
exec "$R/vlm-venv/bin/python" -m trip.vlm_serve --model "$VLM_MODEL" --port "${1:-21009}"
