#!/usr/bin/env bash
# Install what the experiments need, without root, under this checkout:
#   runtimes/     upstream checkouts (robocasa, robosuite, policy code) and one Python environment per component
#   checkpoints/  policy checkpoints
#   data/         RoboHD's data (see docs/DATA.md)
#
#   bash scripts/setup.sh core                 # = uv robocasa assets datasets avatar vlm   (the benchmark and the harness)
#   bash scripts/setup.sh gr00t|reki|xr1|patchwam   # one policy: its environment and checkpoint
#   bash scripts/setup.sh motions              # build the person's motions from your BONES-SEED download (data/bones_seed)
#   bash scripts/setup.sh verify               # on a GPU machine: imports, CUDA, EGL, files
#   bash scripts/setup.sh tests                # the unit tests
#
# Stages run in the order given and can be run again: what is already there is reused.
# Settings (environment): TRIP_RUNTIMES, TRIP_CHECKPOINTS, ROBOHD_DATA (the three folders), UV (a uv binary to use),
# VLM_MODEL (Qwen/Qwen3.5-9B), VLM_TORCH_BACKEND (e.g. cu128, for an NVIDIA driver older than 580), ASSET_TYPES (all),
# HF_TOKEN (for gated Hugging Face repositories).
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
R=${TRIP_RUNTIMES:-$ROOT/runtimes}
CK=${TRIP_CHECKPOINTS:-$ROOT/checkpoints}
DATA=${ROBOHD_DATA:-$ROOT/data}
REQ=$ROOT/scripts/requirements
PY=3.11.15
ROBOCASA_REV=4f8a2980def75a55dff96b990745b83540425f09     # github.com/robocasa/robocasa
ROBOSUITE_REV=5ce6643f3092639d08f7b0f90ed1c6a84f50552c    # github.com/ARISE-Initiative/robosuite
GR00T_REV=9d7d7a9eb7ad30bd8ce30448d9ab53a918b45b10        # github.com/robocasa-benchmark/Isaac-GR00T (GR00T N1.5 for RoboCasa)
OPENPI_REV=5a6beda9ff99da30b4e1b59320f6a32971d7c397       # github.com/robocasa-benchmark/openpi (its websocket client only)
PATCHWAM_REV=7783ae2447ef26c10b2b0470753dfad6be85202e    # github.com/TianhengW/PatchWAM-RoboCasa
GR00T_CHECKPOINT=gr00t_n1-5/multitask_learning/checkpoint-120000   # huggingface.co/robocasa/robocasa365_checkpoints
VLM_MODEL=${VLM_MODEL:-Qwen/Qwen3.5-9B}

# uv's interpreters and cache and the Hugging Face cache stay inside runtimes/, nothing goes under ~.
export UV_PYTHON_INSTALL_DIR=$R/.uv/python UV_CACHE_DIR=$R/.uv/cache HF_HOME=${HF_HOME:-$R/.hf}
export GIT_LFS_SKIP_SMUDGE=1      # no checkout below needs its LFS files
unset UV_PYTHON VIRTUAL_ENV CONDA_PREFIX CONDA_DEFAULT_ENV PYTHONPATH PYTHONHOME
mkdir -p "$R" "$CK" "$DATA" "$UV_PYTHON_INSTALL_DIR" "$UV_CACHE_DIR" "$HF_HOME"

say() { echo "=== $* ==="; }

find_uv() {
    if [ -n "${UV:-}" ]; then echo "$UV"
    elif [ -x "$R/.uv/bin/uv" ]; then echo "$R/.uv/bin/uv"
    elif command -v uv > /dev/null; then command -v uv
    fi
}

uv_() { "$(find_uv)" "$@"; }

# clone <url> <dir> <rev>: that one revision, blobs fetched as they are needed
clone() {
    local url=$1 dir=$2 rev=$3
    [ -d "$dir/.git" ] || git clone -q --filter=blob:none --no-checkout "$url" "$dir"
    if [ "$(git -C "$dir" rev-parse HEAD 2>/dev/null)" != "$rev" ]; then
        git -C "$dir" fetch -q origin "$rev" 2>/dev/null || true
    fi
    git -C "$dir" checkout -q -f "$rev"
    echo "$(basename "$dir") $(git -C "$dir" log --oneline -1)"
}

# on_path <venv> <dir>...: checkouts on the environment's path. Not `pip install -e`: robocasa's packaging walks and
# copies its whole asset tree first.
on_path() {
    local venv=$1 sp; shift
    sp=$(echo "$venv"/lib/python3.*/site-packages)
    printf '%s\n' "$@" > "$sp/_trip_paths.pth"
}

client() {   # client <venv> [pip option]: the websocket client the environment and the policy servers talk through
    [ -d "$R/openpi/packages/openpi-client" ] || clone https://github.com/robocasa-benchmark/openpi.git "$R/openpi" "$OPENPI_REV"
    VIRTUAL_ENV=$1 uv_ pip install ${2:-} "$R/openpi/packages/openpi-client"
}

hf_fetch() {   # hf_fetch <python> <repo> <local dir> [pattern ...]
    local py=$1 repo=$2 dir=$3; shift 3
    "$py" - "$repo" "$dir" "$@" <<'EOF'
import sys
from huggingface_hub import snapshot_download
repo, local, patterns = sys.argv[1], sys.argv[2], sys.argv[3:]
print('fetched', repo, 'into', snapshot_download(repo, local_dir=local, allow_patterns=patterns or None))
EOF
}

stage_uv() {
    say "uv"
    if [ -z "$(find_uv)" ]; then
        mkdir -p "$R/.uv/bin"
        curl -LsSf "https://astral.sh/uv/${UV_VERSION:-0.13.6}/install.sh" | env UV_INSTALL_DIR="$R/.uv/bin" UV_NO_MODIFY_PATH=1 sh
    fi
    uv_ --version
    uv_ python install "$PY"
}

stage_robocasa() {
    say "robocasa-venv: RoboCasa365 in MuJoCo, RoboHD and the harness"
    clone https://github.com/robocasa/robocasa.git "$R/robocasa" "$ROBOCASA_REV"
    clone https://github.com/ARISE-Initiative/robosuite.git "$R/robosuite" "$ROBOSUITE_REV"
    [ -x "$R/robocasa-venv/bin/python" ] || uv_ venv -q -p "$PY" "$R/robocasa-venv"
    VIRTUAL_ENV=$R/robocasa-venv uv_ pip install -r "$REQ/robocasa.txt"
    client "$R/robocasa-venv"
    on_path "$R/robocasa-venv" "$R/robosuite" "$R/robocasa" "$ROOT"
    local m    # what robocasa's and robosuite's setup_macros.py scripts do, without their prompts
    for m in robocasa/robocasa robosuite/robosuite; do
        [ -f "$R/$m/macros_private.py" ] || cp "$R/$m/macros.py" "$R/$m/macros_private.py"
    done
}

stage_assets() {
    say "RoboCasa kitchen assets (textures, fixtures, objects; about 23 GB)"
    # the script asks once whether to go on
    # shellcheck disable=SC2086
    echo y | "$R/robocasa-venv/bin/python" "$R/robocasa/robocasa/scripts/download_kitchen_assets.py" --type ${ASSET_TYPES:-all}
}

stage_datasets() {
    say "the RoboCasa365 episodes the scenes start from (a few MB per task, streamed from the official archives)"
    "$R/robocasa-venv/bin/python" -m robohd.datasets
}

stage_vlm() {
    say "vlm-venv and $VLM_MODEL: the tripwires' VLM server"
    [ -x "$R/vlm-venv/bin/python" ] || uv_ venv -q -p "$PY" "$R/vlm-venv"
    if [ -n "${VLM_TORCH_BACKEND:-}" ]; then
        VIRTUAL_ENV=$R/vlm-venv uv_ pip install --torch-backend="$VLM_TORCH_BACKEND" torch torchvision
        VIRTUAL_ENV=$R/vlm-venv uv_ pip install transformers==5.20.0 accelerate==1.15.0 huggingface_hub==2.2.0 pillow==12.3.0 numpy
    else
        VIRTUAL_ENV=$R/vlm-venv uv_ pip install -r "$REQ/vlm.txt"
    fi
    "$R/vlm-venv/bin/python" -c "from huggingface_hub import snapshot_download; print(snapshot_download('$VLM_MODEL'))"
}

stage_gr00t() {
    say "gr00t-venv and checkpoint: the GR00T N1.5 policy server"
    clone https://github.com/robocasa-benchmark/Isaac-GR00T.git "$R/gr00t" "$GR00T_REV"
    [ -x "$R/gr00t-venv/bin/python" ] || uv_ venv -q -p "$PY" "$R/gr00t-venv"
    export VIRTUAL_ENV=$R/gr00t-venv
    # CUDA 12.8 builds: the fork's own pin (torch 2.5.1, CUDA 12.4) has no kernels for Blackwell GPUs
    uv_ pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
    uv_ pip install -r "$REQ/gr00t.txt"
    uv_ pip install --no-deps -e "$R/gr00t"
    local abi    # the Eagle 2.5 backbone needs flash-attn: the release wheel for this torch and C++ ABI
    abi=$("$R/gr00t-venv/bin/python" -c "import torch; print(str(torch._C._GLIBCXX_USE_CXX11_ABI).upper())")
    uv_ pip install --no-deps "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.7cxx11abi${abi}-cp311-cp311-linux_x86_64.whl"
    unset VIRTUAL_ENV
    client "$R/gr00t-venv" --no-deps
    on_path "$R/gr00t-venv" "$R/robosuite" "$R/robocasa" "$ROOT"
    hf_fetch "$R/gr00t-venv/bin/python" robocasa/robocasa365_checkpoints "$CK" "$GR00T_CHECKPOINT/config.json" \
        "$GR00T_CHECKPOINT/model*.safetensors" "$GR00T_CHECKPOINT/model.safetensors.index.json" "$GR00T_CHECKPOINT/experiment_cfg/*"
    du -sh "$CK/$GR00T_CHECKPOINT"
}

stage_xr1() {
    say "xr1-venv and checkpoint: the Xiaomi-Robotics-1 policy server"
    [ -x "$R/xr1-venv/bin/python" ] || uv_ venv -q -p 3.12 "$R/xr1-venv"
    export VIRTUAL_ENV=$R/xr1-venv
    uv_ pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
    uv_ pip install -r "$REQ/xr1.txt"
    local abi
    abi=$("$R/xr1-venv/bin/python" -c "import torch; print(str(torch._C._GLIBCXX_USE_CXX11_ABI).upper())")
    uv_ pip install --no-deps "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abi${abi}-cp312-cp312-linux_x86_64.whl"
    unset VIRTUAL_ENV
    client "$R/xr1-venv" --no-deps
    on_path "$R/xr1-venv" "$ROOT"
    # the model's code comes with the checkpoint (trust_remote_code)
    hf_fetch "$R/xr1-venv/bin/python" XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa365 "$CK/xr1-robocasa365"
    du -sh "$CK/xr1-robocasa365"
}

stage_reki() {
    say "reki-venv and checkpoint: the REKI-2B policy server"
    [ -x "$R/reki-venv/bin/python" ] || uv_ venv -q -p 3.12 "$R/reki-venv"
    export VIRTUAL_ENV=$R/reki-venv
    uv_ pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
    uv_ pip install -r "$REQ/reki.txt"
    unset VIRTUAL_ENV
    client "$R/reki-venv" --no-deps
    on_path "$R/reki-venv" "$ROOT"
    hf_fetch "$R/reki-venv/bin/python" kyutai/reki-2b-robocasa365 "$CK/reki-2b-robocasa365"
    # the model reads its VLM's processor and config from Hugging Face: fetched now, so that runs can be offline
    "$R/reki-venv/bin/python" - "$CK/reki-2b-robocasa365" <<'EOF'
import sys
from pathlib import Path
from reki.inference.policy import build_eval_preprocessor
from reki.policy.train_config import TrainConfig
from transformers import AutoConfig
cfg = TrainConfig.from_checkpoint(Path(sys.argv[1]))
build_eval_preprocessor(cfg)
AutoConfig.from_pretrained(cfg.vlm_model_id)
print('reki-venv ok: vlm', cfg.vlm_model_id)
EOF
    du -sh "$CK/reki-2b-robocasa365"
}

stage_patchwam() {
    say "patchwam-venv, checkout and weights: the PatchWAM policy server"
    clone https://github.com/TianhengW/PatchWAM-RoboCasa.git "$R/patchwam" "$PATCHWAM_REV"
    [ -x "$R/patchwam-venv/bin/python" ] || uv_ venv -q -p "$PY" "$R/patchwam-venv"
    export VIRTUAL_ENV=$R/patchwam-venv
    uv_ pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
    uv_ pip install -r "$REQ/patchwam.txt"
    unset VIRTUAL_ENV
    client "$R/patchwam-venv" --no-deps
    on_path "$R/patchwam-venv" "$ROOT"
    local py=$R/patchwam-venv/bin/python base=$CK/patchwam/base
    hf_fetch "$py" QZWang/robocasa-human300-step559660 "$CK/patchwam" step_559660.pt
    # the base models PatchWAM was trained from: FLUX.2 klein (4B), its autoencoder and the Qwen3-4B text encoder
    hf_fetch "$py" black-forest-labs/FLUX.2-klein-base-4B "$base" flux-2-klein-base-4b.safetensors
    hf_fetch "$py" Comfy-Org/Flux-2-Klein-4B "$base/.comfy" split_files/vae/flux2-vae.safetensors
    ln -sf .comfy/split_files/vae/flux2-vae.safetensors "$base/flux2-vae.safetensors"
    hf_fetch "$py" Qwen/Qwen3-4B "$base/Qwen3-4B"
    du -sh "$CK/patchwam"
}

stage_avatar() {
    say "the person's avatar, from the Virtual Community asset set"
    "$R/robocasa-venv/bin/python" -m robohd.motion.avatar
}

stage_motions() {
    say "the person's motions, from BONES-SEED in $DATA/bones_seed"
    "$R/robocasa-venv/bin/python" -m robohd.motion.avatar
    "$R/robocasa-venv/bin/python" -m robohd.motion.build --jobs "${JOBS:-8}"
    "$R/robocasa-venv/bin/python" -m robohd.motion.build --check
}

stage_verify() {
    say "verify"
    local ok=1 venv
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || { echo "no GPU here"; ok=0; }
    cd "$ROOT"
    export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
    "$R/robocasa-venv/bin/python" - <<'EOF' || ok=0
import mujoco, robosuite, robocasa, openpi_client, numpy
print('robocasa-venv: mujoco', mujoco.__version__, '| robosuite', robosuite.__version__, '| numpy', numpy.__version__)
from trip import methods
print('  methods:', ', '.join(methods.METHODS))
ctx = mujoco.GLContext(64, 64)
ctx.make_current()
print('  EGL context OK')
EOF
    "$R/robocasa-venv/bin/python" -m robohd.datasets --check || ok=0
    "$R/robocasa-venv/bin/python" -m robohd.motion.build --check || ok=0
    for venv in vlm gr00t xr1 reki patchwam; do
        [ -x "$R/$venv-venv/bin/python" ] || { echo "  ($venv-venv is not installed)"; continue; }
        "$R/$venv-venv/bin/python" - "$venv" <<'EOF' || ok=0
import sys
import torch, transformers
print(f'{sys.argv[1]}-venv: torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| transformers', transformers.__version__)
assert torch.cuda.is_available(), 'torch sees no GPU'
torch.ones(8, device='cuda').sum().item()
EOF
    done
    [ "$ok" = 1 ] && say "VERIFY OK" || { say "VERIFY FAILED (see above)"; exit 1; }
}

stage_tests() {
    say "unit tests"
    cd "$ROOT"
    MUJOCO_GL=egl "$R/robocasa-venv/bin/python" -m pytest -q tests
}

[ $# -gt 0 ] || { sed -n '2,17p' "$0"; exit 2; }
while [ $# -gt 0 ]; do
    case $1 in
        core) shift; set -- uv robocasa assets datasets avatar vlm "$@" ;;
        uv|robocasa|assets|datasets|avatar|vlm|gr00t|xr1|reki|patchwam|motions|verify|tests) "stage_$1"; shift ;;
        *) echo "unknown stage $1" >&2; exit 2 ;;
    esac
done
