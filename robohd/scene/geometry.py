"""MuJoCo state and box helpers: recorded states and cameras, world AABBs of geoms, capsule-versus-box screening."""
import xml.etree.ElementTree as ET

import numpy as np


def restore(model, data, state):
    """Set a flattened recorded state (time, qpos, qvel) and recompute the kinematics."""
    import mujoco
    if len(state) != 1 + model.nq + model.nv: raise ValueError('Unsupported flattened state layout')
    data.time = state[0]; data.qpos[:] = state[1:1 + model.nq]; data.qvel[:] = state[1 + model.nq:]
    mujoco.mj_forward(model, data)


def restore_cameras(root, metadata):
    """Write an episode's recorded camera calibration (kept in ``ep_meta``, not in its model XML) into the model."""
    configs = metadata.get('cam_configs')
    if not configs: raise ValueError('Missing recorded camera calibration')
    for name, spec in configs.items():
        parent = root.find('worldbody')
        if spec.get('parent_body'):
            parent = next((b for b in root.iter('body') if b.get('name') == spec['parent_body']), None)
        if parent is None: raise ValueError(f'Missing camera parent: {name}')
        camera = next((c for c in parent.iter('camera') if c.get('name') == name), None)
        if camera is None: camera = ET.SubElement(parent, 'camera', name=name, mode='fixed')
        for key in ('pos', 'quat'):
            camera.set(key, ' '.join(map(str, spec[key])))
        attrs = spec.get('camera_attribs', {})
        if 'sensorsize' in attrs: camera.attrib.pop('fovy', None)
        for key, value in attrs.items(): camera.set(key, str(value))


def aabbs(model, data, indices):
    """World axis-aligned boxes (lows, highs) of the geoms ``indices`` in the current state."""
    rotations = data.geom_xmat[indices].reshape(-1, 3, 3)
    centers = data.geom_xpos[indices] + np.einsum('nij,nj->ni', rotations, model.geom_aabb[indices, :3])
    half = np.einsum('nij,nj->ni', np.abs(rotations), model.geom_aabb[indices, 3:])
    return centers - half, centers + half


def intersects(starts, ends, radii, low, high, margin=.025):
    """Conservative test of capsules (segments, radii) against boxes grown by each radius and ``margin``."""
    for a, b, r in zip(starts, ends, radii):
        lo = low - r - margin; hi = high + r + margin
        broad = np.all(np.maximum(a, b) >= lo, axis=1) & np.all(np.minimum(a, b) <= hi, axis=1)
        lo, hi = lo[broad], hi[broad]
        if not len(lo): continue
        d = b - a; parallel = np.abs(d) < 1e-12
        possible = np.all(~parallel | ((a >= lo) & (a <= hi)), axis=1)
        denominator = np.where(parallel, 1., d)
        t0 = (lo - a) / denominator; t1 = (hi - a) / denominator
        entry = np.max(np.where(parallel, -np.inf, np.minimum(t0, t1)), axis=1)
        leave = np.min(np.where(parallel, np.inf, np.maximum(t0, t1)), axis=1)
        if np.any(possible & (np.maximum(entry, 0) <= np.minimum(leave, 1))): return True
    return False


def motion_is_clear(starts, ends, radii, low, high, frames):
    """Whether the capsules (frames x capsules x 3) miss every box in all the given frames."""
    return not any(intersects(starts[i], ends[i], radii, low, high) for i in frames)
