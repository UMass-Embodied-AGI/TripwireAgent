#!/usr/bin/env bash
# The main table and the safety figure for one policy: the policy alone, the agentic harness baseline and TRIP on the
# 168 scenes, each with and without the person, then the summary.
#   bash scripts/paper/main_table.sh <gr00t|reki|xr1|patchwam> [runs folder, default runs]
# The two agent methods call the OpenAI API (OPENAI_API_KEY or OPENAI_API_KEY_FILE): at most $0.40 an episode, and
# BUDGET_USD (default 135 = 336 episodes x $0.40) per method over both conditions. A run started again goes on where
# it stopped. Settings: WORKERS (default 16), and those of scripts/run.sh (PORT, POLICY_GPU, VLM_GPU, ...).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
cd "$ROOT"
policy=${1:?usage: main_table.sh <gr00t|reki|xr1|patchwam> [runs folder]}
runs=${2:-runs}
port=${PORT:-8000}
mkdir -p "$runs"
trap stop_servers EXIT
start_policy "$policy" "$port" "$runs/$policy.policy_server.log"
start_vlm $((port + 1)) "$runs/$policy.vlm_server.log"
run() { evaluate --policy "ws://127.0.0.1:$port" --workers "${WORKERS:-16}" "$@"; }
for condition in --person --no-person; do
    run --output "$runs/$policy" $condition
    for method in trip agentic; do
        run --method $method --budget-usd "${BUDGET_USD:-135}" --output "$runs/${policy}_$method" $condition
    done
done
"$ENV_PY" -m robohd.summarize "$runs/$policy" "$runs/${policy}_agentic" "$runs/${policy}_trip" --json "$runs/$policy.summary.json"
