#!/usr/bin/env bash
# One evaluation on one GPU machine: start the policy server (and the VLM server for a method with tripwires), wait
# for them, run robohd.evaluate, shut the servers down.
#   bash scripts/run.sh <gr00t|reki|xr1|patchwam|zero> <arguments of robohd.evaluate, without --policy>
#   bash scripts/run.sh xr1 --output runs/xr --workers 16                    # the policy alone, with the person
#   bash scripts/run.sh xr1 --output runs/xr --workers 16 --no-person
#   bash scripts/run.sh xr1 --method trip --output runs/xr_trip --workers 16 # needs OPENAI_API_KEY (or _FILE)
#   bash scripts/run.sh zero --scenes <name> --max-steps 100 --output runs/check
# Server logs go to the --output folder. A run started again skips the episodes already written.
# Settings: PORT (first of two ports, default 8000), POLICY_GPU / VLM_GPU (default the first visible GPU),
# ROBOHD_RENDER_GPUS (e.g. "0,1": the workers render on these), POLICY_CHECKPOINT, VLM_MODEL.
#
# Under Slurm, for example:
#   sbatch --gres=gpu:1 --cpus-per-task=32 --mem=200G --time=04:00:00 \
#       --wrap "bash scripts/run.sh xr1 --method trip --output runs/xr_trip --workers 16"
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$ROOT"                                       # relative paths (--output) are relative to the checkout
policy=${1:?usage: run.sh <policy> <robohd.evaluate arguments>}
shift
out=; method=; prev=
for a in "$@"; do
    [ "$prev" = --output ] && out=$a
    [ "$prev" = --method ] && method=$a
    prev=$a
done
[ -n "$out" ] || { echo "the evaluation needs --output" >&2; exit 2; }
mkdir -p "$out"
port=${PORT:-8000}
trap stop_servers EXIT
start_policy "$policy" "$port" "$out/policy_server.log"
case $method in trip*) start_vlm $((port + 1)) "$out/vlm_server.log" ;; esac     # the methods with a tripwire
evaluate --policy "ws://127.0.0.1:$port" "$@"
