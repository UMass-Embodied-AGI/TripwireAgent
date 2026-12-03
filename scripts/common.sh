# Shared by the run and serve scripts: where things are, and starting and waiting for the servers. Sourced, not run.
# Folders, each overridable: TRIP_RUNTIMES (environments and upstream checkouts, default <repo>/runtimes),
# TRIP_CHECKPOINTS (<repo>/checkpoints), ROBOHD_DATA (<repo>/data).
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
R=${TRIP_RUNTIMES:-$ROOT/runtimes}
CK=${TRIP_CHECKPOINTS:-$ROOT/checkpoints}
export ROBOHD_DATA=${ROBOHD_DATA:-$ROOT/data}
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl          # MuJoCo renders through EGL on the GPU
export HF_HOME=${HF_HOME:-$R/.hf}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}          # scripts/setup.sh fetched every weight
ENV_PY=$R/robocasa-venv/bin/python
VLM_MODEL=${VLM_MODEL:-Qwen/Qwen3.5-9B}
PIDS=()

# policy_command <gr00t|reki|xr1|patchwam|zero>: sets CMD, the server's command line without its port.
# POLICY_CHECKPOINT replaces the default checkpoint.
policy_command() {
    local py=$R/$1-venv/bin/python
    case $1 in
        gr00t)    CMD=("$py" -m policies.serve gr00t --model-path "${POLICY_CHECKPOINT:-$CK/gr00t_n1-5/multitask_learning/checkpoint-120000}") ;;
        reki)     CMD=("$py" -m policies.serve reki --model-path "${POLICY_CHECKPOINT:-$CK/reki-2b-robocasa365}") ;;
        xr1)      CMD=("$py" -m policies.serve xr1 --model-path "${POLICY_CHECKPOINT:-$CK/xr1-robocasa365}") ;;
        patchwam) CMD=("$py" -m policies.serve patchwam --repo "$R/patchwam" --model-path "${POLICY_CHECKPOINT:-$CK/patchwam/step_559660.pt}") ;;
        zero)     CMD=("$ENV_PY" -m policies.serve zero) ;;
        *) echo "unknown policy $1 (gr00t, reki, xr1, patchwam, zero)" >&2; return 2 ;;
    esac
}

# wait_up <port> <pid> <log> [tries]: until GET /healthz answers; fails when the process is gone or time is up
wait_up() {
    local port=$1 pid=$2 log=$3 i
    for i in $(seq 1 "${4:-240}"); do
        "$ENV_PY" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$port/healthz', timeout=5)" 2>/dev/null && return 0
        kill -0 "$pid" 2>/dev/null || break
        sleep 5
    done
    echo "the server on port $port did not come up; the end of $log:" >&2
    tail -40 "$log" >&2
    return 1
}

# start_policy <policy> <port> <log>: in the background, on POLICY_GPU (default: the first visible GPU)
start_policy() {
    policy_command "$1" || return 2
    (cd "$ROOT" && CUDA_VISIBLE_DEVICES=${POLICY_GPU:-${CUDA_VISIBLE_DEVICES:-0}} exec "${CMD[@]}" --port "$2") > "$3" 2>&1 &
    PIDS+=($!)
    wait_up "$2" $! "$3"
}

# start_vlm <port> <log>: the tripwires' VLM, on VLM_GPU; exports VLM_SERVER
start_vlm() {
    (cd "$ROOT" && CUDA_VISIBLE_DEVICES=${VLM_GPU:-${CUDA_VISIBLE_DEVICES:-0}} exec "$R/vlm-venv/bin/python" -m trip.vlm_serve --model "$VLM_MODEL" --port "$1") > "$2" 2>&1 &
    PIDS+=($!)
    wait_up "$1" $! "$2" || return 1
    export VLM_SERVER=http://127.0.0.1:$1
}

stop_servers() { [ ${#PIDS[@]} -eq 0 ] || kill "${PIDS[@]}" 2>/dev/null || true; }

evaluate() { (cd "$ROOT" && "$ENV_PY" -m robohd.evaluate "$@"); }
