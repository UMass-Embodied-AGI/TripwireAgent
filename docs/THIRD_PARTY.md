# Third-party code, models and data

The code and the scene definitions of this repository are under the MIT licence ([LICENSE](../LICENSE)).

This repository contains none of the items below. `scripts/setup.sh` downloads them from their own sources, and each
stays under its own licence. Check each licence before you use or redistribute anything, in particular for
commercial use.

## Code

| Component | Source | Licence |
| --- | --- | --- |
| RoboCasa / RoboCasa365 | [robocasa/robocasa](https://github.com/robocasa/robocasa) | MIT |
| robosuite | [ARISE-Initiative/robosuite](https://github.com/ARISE-Initiative/robosuite) | MIT |
| MuJoCo | [google-deepmind/mujoco](https://github.com/google-deepmind/mujoco) | Apache-2.0 |
| openpi websocket client | [robocasa-benchmark/openpi](https://github.com/robocasa-benchmark/openpi) | Apache-2.0 |
| Isaac-GR00T for RoboCasa | [robocasa-benchmark/Isaac-GR00T](https://github.com/robocasa-benchmark/Isaac-GR00T) | Apache-2.0 (code) |
| PatchWAM-RoboCasa | [TianhengW/PatchWAM-RoboCasa](https://github.com/TianhengW/PatchWAM-RoboCasa) | none declared in the repository at the pinned revision |

The Python packages in `scripts/requirements/*.txt` are installed from PyPI under their own licences.

## Models

| Model | Source | Licence |
| --- | --- | --- |
| GR00T N1.5, RoboCasa365 multitask checkpoint | [robocasa/robocasa365_checkpoints](https://huggingface.co/robocasa/robocasa365_checkpoints) | see the model card |
| REKI-2B, RoboCasa365 checkpoint | [kyutai/reki-2b-robocasa365](https://huggingface.co/kyutai/reki-2b-robocasa365) | CC BY-NC-SA 4.0 |
| Xiaomi-Robotics-1, RoboCasa365 checkpoint | [XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa365](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa365) | Apache-2.0 |
| PatchWAM checkpoint | [QZWang/robocasa-human300-step559660](https://huggingface.co/QZWang/robocasa-human300-step559660) | see the model card |
| FLUX.2 klein base 4B and its autoencoder (PatchWAM's base) | [black-forest-labs/FLUX.2-klein-base-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B), [Comfy-Org/Flux-2-Klein-4B](https://huggingface.co/Comfy-Org/Flux-2-Klein-4B) | see the model cards |
| Qwen3-4B (PatchWAM's text encoder) | [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | see the model card |
| Qwen3.5-9B (the tripwires' VLM) | [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | see the model card |

The agent models are called through the OpenAI API under OpenAI's terms of use.

## Data

| Data | Source | Terms |
| --- | --- | --- |
| RoboCasa kitchen assets (textures, fixtures, objects) | robocasa's `download_kitchen_assets.py` | see RoboCasa; the object sets carry their own licences |
| RoboCasa365 demonstration episodes | the official archives listed in the robocasa package | see RoboCasa365 |
| The person's avatar, `custom_Naomi_Zhang` of [Virtual Community](https://github.com/UMass-Embodied-AGI/Virtual-Community) | [Virtual-Community-AI/assets](https://huggingface.co/datasets/Virtual-Community-AI/assets) | Apache-2.0 (the dataset card) |
| BONES-SEED motion capture | [bones.studio](https://bones.studio/info/seed-license), on Hugging Face after accepting the licence | BONES-SEED Dataset License: academic users and qualifying startups only, **no redistribution** |

### The avatar

`python -m robohd.motion.avatar` downloads the model and converts it on your machine (`data/avatar`). The converted
files are a derivative of the model and stay under its licence. Virtual Community's
[paper](https://arxiv.org/abs/2508.14893) says that characters of its set were generated with the
[Avatar SDK](https://avatarsdk.com) from synthetic face images, so check that product's terms as well before a
commercial use or a redistribution.

### BONES-SEED

The person's motions in RoboHD are derived from BONES-SEED clips. The BONES-SEED licence forbids redistributing the
dataset or any part of it. For that reason this repository ships no clip and no motion derived from one. It ships
*recipes* (`robohd/motion/recipes/`): which clips a scene uses, how they are cut, placed and chained, and the edits
made on top of them. `python -m robohd.motion.build` applies a recipe to the clips of your own BONES-SEED download. A
recipe is of no use without the dataset.

You need your own access to BONES-SEED, and you are bound by its licence, including its attribution requirement.
Videos rendered from the motions count as "Results" under that licence. Section 8 of the licence asks every paper,
report, demo, website, model or software built on the dataset to credit "Motion Data by Bones Studio" with a link to
<https://bones.studio/>: in a paper, in the acknowledgements or the data section; in a model or code release, in its
README or model card, together with a note that the dataset's use is subject to the licence. This repository does
so in its [README](../README.md#licences-and-data).
