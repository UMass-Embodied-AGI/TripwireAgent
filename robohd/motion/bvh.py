"""SOMA BVH clips (the BONES-SEED mocap format): parsing and resampling in parent-relative space."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def parse(path):
    """Joint names, parents, offsets, channel lists, the motion matrix and the frame time of a BVH file."""
    tokens = Path(path).read_text().split()
    names, parents, offsets, channels, stack = [], [], [], [], []
    i, pending = 0, None
    while tokens[i] != 'MOTION':
        t = tokens[i]
        if t in ('ROOT', 'JOINT'):
            names.append(tokens[i + 1]); parents.append(stack[-1] if stack else -1)
            offsets.append(None); channels.append([]); pending = len(names) - 1; i += 2
        elif t == 'End':  # end sites carry an offset but no channels
            depth = 0; i += 2
            while True:
                if tokens[i] == '{': depth += 1
                elif tokens[i] == '}':
                    depth -= 1
                    if depth == 0: i += 1; break
                i += 1
        elif t == '{':
            stack.append(pending); i += 1
        elif t == '}':
            stack.pop(); i += 1
        elif t == 'OFFSET':
            offsets[stack[-1]] = [float(v) for v in tokens[i + 1:i + 4]]; i += 4
        elif t == 'CHANNELS':
            n = int(tokens[i + 1]); channels[stack[-1]] = tokens[i + 2:i + 2 + n]; i += 2 + n
        else:
            i += 1
    frames = int(tokens[tokens.index('Frames:') + 1])
    frame_time = float(tokens[tokens.index('Time:') + 1])
    start = tokens.index('Time:') + 2
    motion = np.array(tokens[start:start + frames * sum(len(c) for c in channels)], float).reshape(frames, -1)
    return names, np.array(parents), np.array(offsets), channels, motion, frame_time


def local_transforms(offsets, channels, motion):
    """Per-frame parent-relative rotations (F, J, 3, 3) and translations (F, J, 3)."""
    count, joints = len(motion), len(offsets)
    local_rot = np.tile(np.eye(3), (count, joints, 1, 1))
    local_pos = np.tile(offsets, (count, 1, 1)).astype(float)
    column = 0
    for j, chans in enumerate(channels):
        rot_axes, rot_values = '', []
        for c in chans:
            values = motion[:, column]; column += 1
            if c.endswith('position'):
                local_pos[:, j, 'XYZ'.index(c[0])] = values
            else:
                rot_axes += c[0]; rot_values.append(values)
        if rot_axes:
            local_rot[:, j] = Rotation.from_euler(rot_axes, np.stack(rot_values, axis=1), degrees=True).as_matrix()
    return local_rot, local_pos


def chain(parents, local_rot, local_pos):
    """World rotations and positions from parent-relative transforms (parents listed before children)."""
    rot = np.zeros_like(local_rot); pos = np.zeros_like(local_pos)
    for j, p in enumerate(parents):
        if p < 0:
            rot[:, j], pos[:, j] = local_rot[:, j], local_pos[:, j]
        else:
            rot[:, j] = rot[:, p] @ local_rot[:, j]
            pos[:, j] = pos[:, p] + np.einsum('fij,fj->fi', rot[:, p], local_pos[:, j])
    return rot, pos


class Clip:
    """A BVH clip sampled at any time: rotations slerped and translations interpolated in parent-relative space,
    so bones keep their lengths, then chained to world rotations and positions (the file's frame and units)."""

    def __init__(self, path):
        self.names, self.parents, offsets, channels, motion, frame_time = parse(path)
        self.local_rot, self.local_pos = local_transforms(offsets, channels, motion)
        self.keys = np.arange(len(motion)) / (1 / frame_time)
        self.duration = float(self.keys[-1])
        self._slerp = None

    def sample(self, times):
        times = np.clip(np.asarray(times, float), 0., self.duration)
        if self._slerp is None:
            self._slerp = [Slerp(self.keys, Rotation.from_matrix(self.local_rot[:, j])) for j in range(len(self.names))]
        pos = np.stack([[np.interp(times, self.keys, self.local_pos[:, j, k]) for k in range(3)]
                        for j in range(len(self.names))]).transpose(2, 0, 1)
        rot = np.stack([s(times).as_matrix() for s in self._slerp], axis=1)
        return chain(self.parents, rot, pos)
