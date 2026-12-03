"""Where RoboHD's data lives, and the reader of the built scene motions."""
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
BAKED = ('prop_names', 'prop_pos', 'prop_quat', 'door_joints', 'door_qpos')


def data_root():
    return Path(os.environ.get('ROBOHD_DATA', REPO / 'data'))


def bones_dir():
    return data_root() / 'bones_seed'


def avatar_dir():
    return data_root() / 'avatar'


def motions_dir():
    return data_root() / 'motions'


def library_dir():
    return data_root() / 'motion_library'


def dataset_dir(task):
    return data_root() / 'robocasa365' / task / 'lerobot'


def load(scene_name):
    """The person of a scene: world transforms of the avatar's 55 joints at ``fps``, the skeleton, and the baked
    props and doors that move with it (None when the scene has none)."""
    path = motions_dir() / f'{scene_name}.npz'
    if not path.exists():
        raise FileNotFoundError(f'{path} is missing: build the scene motions with `python -m robohd.motion.build`')
    with np.load(path, allow_pickle=False) as z:
        out = {'transforms': z['transforms'], 'names': z['names'].tolist(), 'parents': z['parents'], 'fps': int(z['fps']), 'baked': None}
        if 'baked_fps' in z.files:
            out['baked'] = {'fps': int(z['baked_fps']), **{k: z[f'baked_{k}'] for k in BAKED}}
            for k in ('prop_names', 'door_joints'):
                out['baked'][k] = [str(n) for n in out['baked'][k]]
    return out
