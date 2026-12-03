# Data

RoboHD reads everything from `data/` in the checkout (or the folder named by `ROBOHD_DATA`). None of it is in this
repository.

```
data/
  robocasa365/<Task>/lerobot/    one recorded episode per task        fetched by  scripts/setup.sh datasets
  bones_seed/                    your BONES-SEED download             you provide it (below)
  avatar/                        human.xml, albedo.png, rig.npz       built by    scripts/setup.sh avatar
  motions/<scene>.npz            the person of each scene             built by    scripts/setup.sh motions
  motion_library/                walking, turning and idle clips      built by    scripts/setup.sh motions
```

RoboCasa's kitchen assets (textures, fixtures, objects, about 23 GB) are not under `data/`. `scripts/setup.sh assets`
downloads them into the robocasa checkout in `runtimes/`.

## RoboCasa365 episodes

Each scene keeps the kitchen, the objects and the instruction of one recorded RoboCasa365 episode.
`python -m robohd.datasets` (the `datasets` stage) reads the official archive of each of the 42 tasks over HTTP and
keeps only that episode's files, about 100 MB in all. `python -m robohd.datasets --check` lists what is missing.

## BONES-SEED

The person's motions come from [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) motion capture.
Its licence does not allow redistribution, so this repository contains no clip and no motion. It contains *recipes*,
and you build the motions from your own copy of the dataset.

1. Request access to BONES-SEED on Hugging Face and accept its licence. The licence covers academic users and
   qualifying startups.
2. Download the dataset into `data/bones_seed` (or link your copy there). The build needs:

   ```
   data/bones_seed/
     soma_uniform.tar.gz                                    about 43 GB, or already extracted as
     soma_uniform/bvh/<date>/<clip>.bvh
     soma_shapes/soma_base_rig/soma_base_skel_minimal.bvh
     metadata/seed_metadata_v002_temporal_labels.jsonl      optional
   ```

   The clips cannot be downloaded one by one, so the whole archive is needed. The build uses 361 of its clips
   (748 MB). If `soma_uniform/` is not extracted, the build takes just those clips out of the archive in one pass.
3. Build:

   ```bash
   bash scripts/setup.sh motions
   # the same as
   runtimes/robocasa-venv/bin/python -m robohd.motion.build --jobs 8
   runtimes/robocasa-venv/bin/python -m robohd.motion.build --check
   ```

   Taking the clips out of the archive takes about 7 minutes, and the build itself 2 to 3 minutes with 8 jobs. It
   writes `data/motions` (1.1 GB) and `data/motion_library` (143 MB).

The build is exact. It checks the sha256 of every input clip against `robohd/motion/recipes/manifest.json` before it
starts, and `--check` compares a fingerprint of every built file with the manifest. A build that passes gives the
motions the paper's experiments used, to within 1e-6 m.

### What a recipe is

`robohd/motion/recipes/<scene>.npz` describes a scene's motion in terms of BONES-SEED clips:

- which clips are used, and for each output frame which clip and what time in it to sample;
- how the samples are blended, cross-faded and placed in the kitchen;
- our own edits on top, stored as differences from the sampled pose: the lean toward a counter, the arm inverse
  kinematics that puts a hand on a handle or an object, held arm poses and finger curls;
- the poses of hand-held props, relative to the joint they follow.

A recipe holds no clip data. Without BONES-SEED it cannot be turned into a motion.

`robohd/motion/build.py` reads the clips (`bvh.py`), retargets them onto the avatar's skeleton (`retarget.py`) and
applies the recipe (`recipe.py`). The motion library is built by `library.py` from 81 clips named in the manifest.

**Do not publish the built files.** `data/motions` and `data/motion_library` are derived from BONES-SEED and fall
under its licence. Rendered videos are allowed by the licence as results.

## The avatar

The person is drawn as a skinned avatar with a 55-joint skeleton. It is the character `custom_Naomi_Zhang` of
[Virtual Community](https://github.com/UMass-Embodied-AGI/Virtual-Community), from its asset set
[Virtual-Community-AI/assets](https://huggingface.co/datasets/Virtual-Community-AI/assets) (Apache-2.0). The model is
not in this repository. `python -m robohd.motion.avatar` (the `avatar` stage, part of `core`) downloads the one file
`avatars/models/custom_Naomi_Zhang.glb` (14 MB), checks its sha256 against the manifest and converts it for MuJoCo:

```
data/avatar/
  custom_Naomi_Zhang.glb   the downloaded model
  human.xml                the MuJoCo model: mocap bodies human_<joint> and the skin
  albedo.png               the base-colour textures, in one atlas
  rig.npz                  the skeleton's bind pose, the skin's vertices and their weights
```

`--glb FILE` takes a copy you already have. The conversion merges the model's 73 joints into the 55 controls of the
motions and keeps the base colour of each material. Normal maps and the other material properties are not carried
over. The skin is drawn only, it has no collision geometry.

The motions are retargeted to this skeleton, and the build checks `rig.npz` against the fingerprints in the manifest.
Another avatar would give different motions and different contact geometry.
