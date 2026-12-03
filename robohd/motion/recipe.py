"""Scene motion recipes: a scene's person as an edit of BONES-SEED clips.

A recipe holds no motion of its own. It lists source clips and clip times (stage 0) and then, stage by stage, how
rows of the previous stage are combined into new poses:

- ``local`` stages cross-fade two poses on parent-relative transforms (rotations along the geodesic, offsets
  linearly), the way clips are chained;
- ``world`` stages interpolate two poses joint by joint in the world (positions linearly, rotations by
  normalised quaternion interpolation), the way a trajectory is resampled to another frame rate.

Each row may then be moved by a rigid placement and edited by a per-joint residual on its parent-relative transform
(rotation vector right-multiplied, offset added) for the rows and joints the stage lists; residuals are integers in
units of ``RES_UNIT`` (rad, m), differenced along the rows. The rows of the last stage are the output frames."""
import numpy as np
from scipy.spatial.transform import Rotation

RES_UNIT = 1e-7


def to_local(world, parents):
    out = world.copy()
    for j, p in enumerate(parents):
        if p >= 0:
            out[..., j, :, :] = np.linalg.inv(world[..., p, :, :]) @ world[..., j, :, :]
    return out


def to_world(local, parents):
    out = local.copy()
    for j, p in enumerate(parents):
        if p >= 0:
            out[..., j, :, :] = out[..., p, :, :] @ local[..., j, :, :]
    return out


def blend_local(a, b, weight, parents):
    """Poses (N, J, 4, 4) from ``a`` toward ``b`` by ``weight`` (N,) on parent-relative transforms."""
    la, lb = to_local(a, parents), to_local(b, parents)
    w = np.asarray(weight, float)[:, None, None]
    out = lb.copy()
    out[..., :3, 3] = (1 - w) * la[..., :3, 3] + w * lb[..., :3, 3]
    shape = la.shape[:-2]
    ra, rb = Rotation.from_matrix(la[..., :3, :3].reshape(-1, 3, 3)), Rotation.from_matrix(lb[..., :3, :3].reshape(-1, 3, 3))
    step = (ra.inv() * rb).as_rotvec() * np.broadcast_to(w, shape + (1,)).reshape(-1, 1)
    out[..., :3, :3] = (ra * Rotation.from_rotvec(step)).as_matrix().reshape(shape + (3, 3))
    return to_world(out, parents)


def interp_world(a, b, weight):
    """Poses (N, J, 4, 4) between ``a`` and ``b`` at ``weight`` (N,), every joint interpolated in the world."""
    w = np.asarray(weight, float)[:, None, None]
    out = a.copy()
    out[..., :3, 3] = (1 - w) * a[..., :3, 3] + w * b[..., :3, 3]
    shape = a.shape[:-2]
    qa = Rotation.from_matrix(a[..., :3, :3].reshape(-1, 3, 3)).as_quat().reshape(shape + (4,))
    qb = Rotation.from_matrix(b[..., :3, :3].reshape(-1, 3, 3)).as_quat().reshape(shape + (4,))
    qb = np.where(np.sum(qa * qb, axis=-1, keepdims=True) < 0, -qb, qb)
    q = (1 - w) * qa + w * qb
    out[..., :3, :3] = Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(shape + (3, 3))
    return out


def rigid(place):
    """(N, 6) rotation vector + translation -> (N, 4, 4)."""
    out = np.tile(np.eye(4), (len(place), 1, 1))
    out[:, :3, :3] = Rotation.from_rotvec(place[:, :3]).as_matrix()
    out[:, :3, 3] = place[:, 3:]
    return out


def edit(poses, rows, joints, residual, parents):
    """Apply residuals (rows, joints, 6: rotation vector and offset) to the parent-relative transforms of ``poses``."""
    if not len(rows) or not len(joints):
        return poses
    local = to_local(poses[rows], parents)
    sub = local[:, joints]
    sub[..., :3, :3] = sub[..., :3, :3] @ Rotation.from_rotvec(residual[..., :3].reshape(-1, 3)).as_matrix().reshape(sub.shape[:2] + (3, 3))
    sub[..., :3, 3] += residual[..., 3:]
    local[:, joints] = sub
    poses[rows] = to_world(local, parents)
    return poses


def decode(res):
    return np.cumsum(np.asarray(res, np.int64), axis=0) * RES_UNIT


def encode(values):
    q = np.round(np.asarray(values) / RES_UNIT).astype(np.int64)
    return np.diff(q, axis=0, prepend=np.zeros((1,) + q.shape[1:], np.int64)).astype(np.int32)


def stage(prev, s, parents):
    a, b, w = s['a'], s['b'], s['w']
    out = prev[a].copy()
    two = np.flatnonzero((b >= 0) & (w != 0))
    if len(two):
        mix = blend_local if str(s['mode']) == 'local' else interp_world
        args = (parents,) if str(s['mode']) == 'local' else ()
        out[two] = mix(prev[a[two]], prev[b[two]], w[two], *args)
    placed = np.flatnonzero(s['seg'] >= 0)
    if len(placed):
        out[placed] = rigid(s['place'])[s['seg'][placed]][:, None] @ out[placed]
    return edit(out, s['res_rows'], s['res_joints'], decode(s['res']), parents)


def stages(recipe):
    """The stage tables of a loaded recipe file, in order."""
    out, k = [], 1
    while f's{k}_a' in recipe:
        out.append({key[len(f's{k}_'):]: recipe[key] for key in recipe if key.startswith(f's{k}_')})
        k += 1
    return out


def evaluate(recipe, sample, parents, upto=None):
    """Output frames (F, J, 4, 4) of a recipe, or of its first ``upto`` stages; ``sample(clip_path, times)`` gives
    a source clip's poses."""
    clips, which, times = recipe['clips'].tolist(), recipe['sample_clip'], recipe['sample_time']
    poses = None
    for c in np.unique(which):
        rows = np.flatnonzero(which == c)
        part = sample(clips[c], times[rows])
        if poses is None:
            poses = np.zeros((len(which),) + part.shape[1:])
        poses[rows] = part
    for s in stages(recipe)[:upto]:
        poses = stage(poses, s, parents)
    return poses
