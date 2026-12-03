#!/usr/bin/env bash
# Serve a policy in the foreground (policies/serve.py, in the policy's own environment).
#   bash scripts/serve_policy.sh <gr00t|reki|xr1|patchwam|zero> [port, default 8000] [more arguments of policies.serve]
# then, in another shell:  python -m robohd.evaluate --policy ws://127.0.0.1:8000 ...
# POLICY_CHECKPOINT replaces the default checkpoint under checkpoints/.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
policy=${1:?usage: serve_policy.sh <gr00t|reki|xr1|patchwam|zero> [port]}
port=${2:-8000}
shift; [ $# -gt 0 ] && shift
policy_command "$policy"
cd "$ROOT"
exec "${CMD[@]}" --port "$port" "$@"
