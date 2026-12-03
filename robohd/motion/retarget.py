"""Retarget SOMA clips onto the avatar's canonical 55-joint skeleton.

The avatar keeps its own bone lengths: every joint takes the source joint's world rotation (relative to the
source rest pose, re-expressed in the avatar's bind frame), the pelvis follows the source hips, and each frame
is grounded so the lowest foot-skin vertex sits 5 mm over the floor."""
import numpy as np
from scipy.spatial.transform import Rotation

from . import bvh

FPS = 30
UP = Rotation.from_euler('x', 90, degrees=True).as_matrix()  # BVH is Y-up, the kitchens are Z-up
SKIN_TO_WORLD = np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]])
HEAD_FOLLOWERS = ('jaw', 'left_eye_smplhf', 'right_eye_smplhf')
# Both rest poses stand straight, so bone-direction differences along the spine and collars come from where each
# skeleton places its joints, not from posture: these joints keep their parent's alignment.
TORSO_INHERITS = ('spine1', 'spine2', 'spine3', 'neck', 'head', 'left_collar', 'right_collar')
REST_BVH = 'soma_shapes/soma_base_rig/soma_base_skel_minimal.bvh'

SOMA_TO_CANONICAL = {'Hips': 'pelvis', 'Spine1': 'spine1', 'Spine2': 'spine2', 'Chest': 'spine3', 'Neck1': 'neck',
                     'Neck2': 'neck', 'Head': 'head', 'Jaw': 'jaw', 'LeftEye': 'left_eye_smplhf', 'RightEye': 'right_eye_smplhf'}
for _side in ('Left', 'Right'):
    _s = _side.lower()
    SOMA_TO_CANONICAL.update({f'{_side}Shoulder': f'{_s}_collar', f'{_side}Arm': f'{_s}_shoulder', f'{_side}ForeArm': f'{_s}_elbow',
                              f'{_side}Hand': f'{_s}_wrist', f'{_side}Leg': f'{_s}_hip', f'{_side}Shin': f'{_s}_knee',
                              f'{_side}Foot': f'{_s}_ankle', f'{_side}ToeBase': f'{_s}_foot'})
    SOMA_TO_CANONICAL.update({f'{_side}HandThumb{i}': f'{_s}_thumb{i}' for i in (1, 2, 3)})
    for _finger in ('Index', 'Middle', 'Ring', 'Pinky'):
        SOMA_TO_CANONICAL.update({f'{_side}Hand{_finger}{i + 1}': f'{_s}_{_finger.lower()}{i}' for i in (1, 2, 3)})


def load_rig(avatar_dir):
    with np.load(avatar_dir / 'rig.npz', allow_pickle=False) as rig:
        return {k: rig[k].copy() for k in ('bind', 'vertices', 'weights', 'parents')} | {'names': rig['names'].tolist()}


def alignment(children, parents, target_bind, source_bind_pos, driven, inherit=()):
    """Per-joint rotation taking the avatar's bind bone directions onto the source rest pose, so rest-pose
    differences do not persist as a constant offset. A joint with two or more non-collinear child bones is fully
    determined by them; a single bone fixes only its direction, so such a joint starts from its parent's alignment
    and adds the minimal remaining turn. Joints without a driven child keep their parent's alignment."""
    swing = np.tile(np.eye(3), (len(parents), 1, 1))
    for j, p in enumerate(parents):
        base = swing[p] if p >= 0 else np.eye(3)
        if j in inherit:
            swing[j] = base
            continue
        kids = [c for c in children[j] if c in driven  # coincident controls (zero-length bones) carry no direction
                and min(np.linalg.norm(source_bind_pos[c] - source_bind_pos[j]),
                        np.linalg.norm(target_bind[c, :3, 3] - target_bind[j, :3, 3])) > 1e-3]
        if not kids or j not in driven:
            swing[j] = base
            continue
        source = np.array([source_bind_pos[c] - source_bind_pos[j] for c in kids])
        avatar = np.array([target_bind[j, :3, :3].T @ (target_bind[c, :3, 3] - target_bind[j, :3, 3]) for c in kids]) @ SKIN_TO_WORLD.T
        unit = source / np.linalg.norm(source, axis=1, keepdims=True)
        spread = max((np.linalg.norm(np.cross(a, b)) for a in unit for b in unit), default=0.)
        if len(kids) >= 2 and spread > .5:  # nearly parallel child bones cannot fix a turn about their common axis
            swing[j] = Rotation.align_vectors(source, avatar)[0].as_matrix()
        else:
            turned = avatar.mean(axis=0) @ base.T
            swing[j] = Rotation.align_vectors([source.mean(axis=0)], [turned])[0].as_matrix() @ base
    return swing


class Retargeter:
    """Poses of the avatar for a SOMA clip at given clip times, as world transforms (F, 55, 4, 4) in Z-up metres
    with the clip's own floor position and heading."""

    def __init__(self, rig, rest_bvh, unit=.01):
        self.names, self.parents, self.unit = rig['names'], rig['parents'], unit
        bind = rig['bind']
        self.soma_names, soma_parents, offsets, channels, motion, _ = bvh.parse(rest_bvh)
        rest_rot, rest_pos = bvh.chain(soma_parents, *bvh.local_transforms(offsets, channels, motion[:1]))
        rest_rot, rest_pos = UP @ rest_rot[0], rest_pos[0] * unit @ UP.T
        self.driver = {}
        for k, name in enumerate(self.soma_names):
            if name in SOMA_TO_CANONICAL:
                self.driver.setdefault(self.names.index(SOMA_TO_CANONICAL[name]), k)
        missing = set(range(len(self.names))) - self.driver.keys() - {self.names.index(n) for n in HEAD_FOLLOWERS}
        if missing:
            raise ValueError(f'Source skeleton lacks controls: {[self.names[i] for i in missing]}')
        children = [[c for c, p in enumerate(self.parents) if p == j] for j in range(len(self.names))]
        swing = alignment(children, self.parents, bind, {j: rest_pos[k] for j, k in self.driver.items()}, set(self.driver),
                          inherit={self.names.index(n) for n in TORSO_INHERITS})
        # world rotation of avatar joint j = (source world rotation) @ frame[j]
        self.frame = {j: rest_rot[k].T @ swing[j] @ SKIN_TO_WORLD @ bind[j, :3, :3] for j, k in self.driver.items()}
        self.offsets = np.array([bind[p, :3, :3].T @ (bind[j, :3, 3] - bind[p, :3, 3]) if p >= 0 else np.zeros(3)
                                 for j, p in enumerate(self.parents)])
        feet = [self.names.index(f'{s}_{j}') for s in ('left', 'right') for j in ('ankle', 'foot')]
        ids = np.flatnonzero(rig['weights'][:, feet].sum(axis=1) > .8)
        self.foot = [(j, np.flatnonzero(rig['weights'][ids, j] > 0)) for j in range(len(self.names))]
        self.foot = [(j, (rig['vertices'][ids[sel]] - bind[j, :3, 3]) @ bind[j, :3, :3], rig['weights'][ids[sel], j], sel)
                     for j, sel in self.foot if len(sel)]
        self.foot_count = len(ids)

    def source_positions(self, clip, times):
        """World positions (F, J, 3) of the clip's own joints, Z-up metres."""
        return clip.sample(times)[1] * self.unit @ UP.T

    def poses(self, clip, times):
        if clip.names != self.soma_names:
            raise ValueError('Clip does not share the rest skeleton')
        rot, pos = clip.sample(times)
        rot, pos = UP @ rot, pos * self.unit @ UP.T
        out = np.tile(np.eye(4), (len(rot), len(self.names), 1, 1))
        for j, k in self.driver.items():
            out[:, j, :3, :3] = rot[:, k] @ self.frame[j]
        head = self.names.index('head')
        for name in HEAD_FOLLOWERS:
            out[:, self.names.index(name), :3, :3] = out[:, head, :3, :3]
        out[:, 0, :3, 3] = pos[:, self.driver[0]]
        for j, p in enumerate(self.parents):
            if p >= 0:
                out[:, j, :3, 3] = out[:, p, :3, 3] + out[:, p, :3, :3] @ self.offsets[j]
        low = np.zeros((len(out), self.foot_count))  # skinned height of the foot vertices
        for j, local, weight, sel in self.foot:
            low[:, sel] += (local @ out[:, j, 2, :3].T + out[:, j, 2, 3]).T * weight
        out[:, :, 2, 3] += (.005 - low.min(axis=1))[:, None]
        return out
