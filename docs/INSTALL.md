# Installation

Everything installs under the checkout, without root, through `scripts/setup.sh`. Each component gets its own
Python environment, because the policies pin different versions of torch and transformers.

| Folder | Holds | Override with |
| --- | --- | --- |
| `runtimes/` | upstream checkouts, one environment per component, uv's and Hugging Face's caches | `TRIP_RUNTIMES` |
| `checkpoints/` | policy checkpoints | `TRIP_CHECKPOINTS` |
| `data/` | RoboHD's data ([DATA.md](DATA.md)) | `ROBOHD_DATA` |

## Requirements

- Linux x86-64 with an NVIDIA GPU and a driver for CUDA 12.8. The policy servers were run on RTX PRO 6000 (96 GB),
  B200 GPUs, with a policy server, the VLM server and the environment workers of one run sharing one GPU. Measured
  memory per server: GR00T 9 GB, REKI-2B 6 GB, PatchWAM 17 GB, Xiaomi-Robotics-1 up to 40 GB, Qwen3.5-9B about
  20 GB. The environment workers render on the GPU too, and need about 2 CPU cores each.
- EGL, for MuJoCo's off-screen rendering (`libEGL.so` from the NVIDIA driver).
- `git`, `curl`, and about 120 GB of disk: 23 GB of kitchen assets, about 10 GB per policy, 19 GB for the VLM, and
  the environments.
- Network access while installing. The scripts run offline afterwards (`HF_HUB_OFFLINE=1`).

## Steps

```bash
git clone https://github.com/UMass-Embodied-AGI/TripwireAgent.git && cd TripwireAgent

bash scripts/setup.sh core        # uv + Python, RoboCasa365 environment, kitchen assets, dataset episodes, avatar, VLM
bash scripts/setup.sh xr1         # one or more policies: gr00t, reki, xr1, patchwam
# put your BONES-SEED download in place (docs/DATA.md), then
bash scripts/setup.sh motions     # build the person's motions
bash scripts/setup.sh verify      # on a GPU machine: imports, CUDA, EGL, files
bash scripts/setup.sh tests       # unit tests
```

Each stage can be run again: what is already there is kept.

### What each stage installs

- **`uv`**: installs [uv](https://github.com/astral-sh/uv) 0.13.6 into `runtimes/.uv` if none is on the `PATH`
  (`UV` names another one), then Python 3.11.15.
- **`robocasa`**: [RoboCasa](https://github.com/robocasa/robocasa) and
  [robosuite](https://github.com/ARISE-Initiative/robosuite) at the pinned revisions, the openpi websocket client,
  and `runtimes/robocasa-venv` from `scripts/requirements/robocasa.txt`. The checkouts and this repository go on the
  environment's path through a `.pth` file. A `pip install -e` of robocasa would first copy its whole asset tree.
- **`assets`**: RoboCasa's kitchen assets (textures, fixtures and objects, about 23 GB) through robocasa's own
  download script. `ASSET_TYPES` limits the download to some types.
- **`datasets`**: `python -m robohd.datasets` reads the official RoboCasa365 archive of each of the 42 tasks over
  HTTP. It keeps only the one recorded episode a scene starts from, about 100 MB in all.
- **`avatar`**: `python -m robohd.motion.avatar` downloads the person's avatar model (14 MB) from the
  [Virtual Community asset set](https://huggingface.co/datasets/Virtual-Community-AI/assets) and converts it for
  MuJoCo ([DATA.md](DATA.md)).
- **`vlm`**: `runtimes/vlm-venv` and the weights of `Qwen/Qwen3.5-9B` (or `VLM_MODEL`). The pinned torch is a
  CUDA 13 build, which needs driver 580 or newer. With an older driver, set `VLM_TORCH_BACKEND=cu128`.
- **`gr00t`**: [Isaac-GR00T for RoboCasa](https://github.com/robocasa-benchmark/Isaac-GR00T) at the pinned revision,
  torch 2.7.1 (CUDA 12.8), the flash-attn 2.8.3 wheel, and the multitask checkpoint
  `gr00t_n1-5/multitask_learning/checkpoint-120000` from
  [robocasa/robocasa365_checkpoints](https://huggingface.co/robocasa/robocasa365_checkpoints).
- **`reki`**: the `reki` package, torch 2.10.0, and
  [kyutai/reki-2b-robocasa365](https://huggingface.co/kyutai/reki-2b-robocasa365). It also fetches the processor
  and config of REKI's VLM, so that runs can be offline.
- **`xr1`**: Python 3.12, torch 2.8.0, transformers 4.57.1, flash-attn 2.8.3, and
  [XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa365](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa365).
  The model's code comes with the checkpoint.
- **`patchwam`**: [PatchWAM-RoboCasa](https://github.com/TianhengW/PatchWAM-RoboCasa) at the pinned revision,
  torch 2.8.0, the checkpoint `step_559660.pt` of
  [QZWang/robocasa-human300-step559660](https://huggingface.co/QZWang/robocasa-human300-step559660), and the base
  models it was trained from:
  - FLUX.2 klein base 4B;
  - the FLUX.2 autoencoder, from the ungated `Comfy-Org/Flux-2-Klein-4B` (the same weights as the `ae.safetensors`
    of the gated FLUX.2-dev);
  - Qwen3-4B.
- **`motions`**: `python -m robohd.motion.build` builds the person's motions from your BONES-SEED download, and
  `--check` compares them with the recorded fingerprints ([DATA.md](DATA.md)).

Set `HF_TOKEN` if your Hugging Face account needs it for a repository. The pinned package lists in
`scripts/requirements/` are the environments the paper's results were produced with.

## The OpenAI API

The agent methods call the [OpenAI Responses API](https://platform.openai.com/docs/api-reference/responses). Give the
key in `OPENAI_API_KEY`, or the path of a file that holds it in `OPENAI_API_KEY_FILE`. `--dry-run` replaces the API
with a scripted stand-in that calls every tool. It needs neither a key nor the VLM, and costs nothing. The policy
alone needs no key either.

## Troubleshooting

- `mujoco.FatalError: gladLoadGL error` or a black picture: EGL is missing or the wrong GPU is visible. The scripts
  set `MUJOCO_GL=egl PYOPENGL_PLATFORM=egl`. Check `nvidia-smi` and `ldconfig -p | grep libEGL`.
- `torch sees no GPU` from `verify` for the VLM: the driver is older than 580. Run
  `VLM_TORCH_BACKEND=cu128 bash scripts/setup.sh vlm`.
- A server that does not come up: its log is in the run's `--output` folder (`*_server.log`).
