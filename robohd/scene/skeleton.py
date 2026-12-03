"""Skeleton maths on world transforms (frames x joints x 4 x 4, Z up, metres): blending, chaining clips, the
capsule model used for clearance and contact, palm frames and a two-bone arm correction."""
import numpy as np

POSE_JOINTS = ('left_foot', 'right_foot', 'left_wrist', 'right_wrist', 'head', 'left_knee', 'right_knee')
HAND_PARTS = ('wrist', 'index', 'middle', 'ring', 'pinky', 'thumb')


def matrix_quaternion(matrices):
    """Proper rotation matrices to WXYZ quaternions, half turns included."""
    result = []
    for r in np.asarray(matrices).reshape(-1, 3, 3):
        # Symmetric quaternion eigenproblem; eigenvector order is XYZW.
        k = np.array([
            [r[0,0]-r[1,1]-r[2,2], r[0,1]+r[1,0], r[0,2]+r[2,0], r[2,1]-r[1,2]],
            [r[0,1]+r[1,0], r[1,1]-r[0,0]-r[2,2], r[1,2]+r[2,1], r[0,2]-r[2,0]],
            [r[0,2]+r[2,0], r[1,2]+r[2,1], r[2,2]-r[0,0]-r[1,1], r[1,0]-r[0,1]],
            [r[2,1]-r[1,2], r[0,2]-r[2,0], r[1,0]-r[0,1], np.trace(r)]])
        q = np.linalg.eigh(k)[1][:, -1][[3,0,1,2]]
        result.append(q if q[0] >= 0 else -q)
    return np.asarray(result)


def capsule_model(names, parents, frame):
    """Capsules fitted to the skeleton in ``frame`` (joints x 4 x 4): one per bone from the parent joint to the child
    (``local_ends`` in the parent's frame), radii by body part, plus a head sphere. ``hand`` marks the capsules of
    the hands and fingers, which clearance checks of the body leave out."""
    edges, local_ends, radii, labels = [], [], [], []
    for i, parent in enumerate(parents):
        if parent < 0:
            continue
        local = np.linalg.solve(frame[parent], frame[i])[:3, 3]
        length = np.linalg.norm(local)
        if length < .005:
            continue
        label = names[i]
        radius = .012 if length < .09 else .035
        if any(s in label for s in ('index', 'middle', 'pinky', 'ring', 'thumb')): radius = .008
        elif 'knee' in label: radius = .055
        elif 'spine' in label: radius = .085
        elif 'ankle' in label: radius = .045
        edges.append(int(parent)); local_ends.append(local); radii.append(radius); labels.append(label)
    edges.append(names.index('head')); local_ends.append(np.array([0., .04, 0.])); radii.append(.09); labels.append('head')
    return {'edges': np.asarray(edges), 'local_ends': np.asarray(local_ends), 'radii': np.asarray(radii),
            'hand': np.array([any(p in label for p in HAND_PARTS) for label in labels])}


def heading(frame, names):
    across = frame[names.index('right_hip'), :2, 3] - frame[names.index('left_hip'), :2, 3]
    return float(np.arctan2(across[0], -across[1]))  # the hip axis turned +90 deg is forward


def local_frame(T, names, k):
    """Positions of POSE_JOINTS relative to the pelvis in the heading frame at frame k (a pose feature vector)."""
    yaw = heading(T[k], names); c, s = np.cos(-yaw), np.sin(-yaw)
    p = np.stack([T[k, names.index(j), :3, 3] - T[k, 0, :3, 3] for j in POSE_JOINTS])
    return np.c_[c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1], p[:, 2]]


def blend(a, b, weight, parents=None):
    """Link world transforms from ``a`` toward ``b``. With ``parents`` (each parent listed before its
    children) the blend is done on parent-relative transforms and the skeleton rebuilt from the root,
    so every bone keeps its length and stays attached; blending world transforms link by link would
    let hands drift off the arms halfway through. Rotations follow the geodesic, offsets linearly."""
    from scipy.spatial.transform import Rotation
    def mix(x, y):
        out = y.copy()
        out[:, :3, 3] = (1 - weight) * x[:, :3, 3] + weight * y[:, :3, 3]
        rx, ry = Rotation.from_matrix(x[:, :3, :3]), Rotation.from_matrix(y[:, :3, :3])
        out[:, :3, :3] = (rx * Rotation.from_rotvec(weight * (rx.inv() * ry).as_rotvec())).as_matrix()
        return out
    if parents is None:
        return mix(a, b)
    parents = np.asarray(parents)
    def local(world):
        out = world.copy()
        for i, p in enumerate(parents):
            if p >= 0:
                out[i] = np.linalg.inv(world[p]) @ world[i]
        return out
    blended = mix(local(a), local(b))
    for i, p in enumerate(parents):
        if p >= 0:
            blended[i] = blended[p] @ blended[i]
    return blended


def _move(frames, yaw, pivot, target):
    """Turn ``frames`` by ``yaw`` about the vertical through ``pivot`` and put ``pivot`` on ``target``."""
    c, s = np.cos(yaw), np.sin(yaw)
    m = np.eye(4)
    m[:2, :2] = [[c, -s], [s, c]]
    m[:2, 3] = target - m[:2, :2] @ pivot
    return np.einsum('ij,...jk->...ik', m, frames)


def _align(frames, hand, names, frame, onto):
    """Move a segment so its ``frame`` matches pose ``onto`` on the floor (position and heading)."""
    yaw = heading(onto, names) - heading(frames[frame], names)
    pivot, target = frames[frame, 0, :2, 3], onto[0, :2, 3]
    return _move(frames, yaw, pivot, target), _move(hand, yaw, pivot, target)


def chain(segments, anchor, blend_s, names, parents, fps):
    """Chain (frames, hand, phase) segments into one clip: each is moved on the floor to continue its neighbour
    (segment ``anchor`` stays where it is) and joined by a ``blend_s`` crossfade. Returns frames, hand, phase and
    each segment's start time."""
    n = max(1, int(round(blend_s * fps)))
    parts = [list(s) for s in segments]
    for k in range(anchor + 1, len(parts)):  # after the anchor: start where the previous one ends
        parts[k][0], parts[k][1] = _align(parts[k][0], parts[k][1], names, 0, parts[k - 1][0][-n])
    for k in range(anchor - 1, -1, -1):  # before it: end where the next one starts
        parts[k][0], parts[k][1] = _align(parts[k][0], parts[k][1], names, len(parts[k][0]) - n, parts[k + 1][0][0])
    frames, hand, phase = parts[0]
    starts = [0]
    for f, h, p in parts[1:]:
        if len(frames) <= n or len(f) <= n:
            raise ValueError('Segment shorter than the blend')
        w = (np.arange(1, n + 1) / (n + 1))
        w = w * w * (3 - 2 * w)
        mixed = np.stack([blend(frames[len(frames) - n + i], f[i], w[i], parents) for i in range(n)])
        mixed_hand = np.stack([blend(hand[len(hand) - n + i][None], h[i][None], w[i])[0] for i in range(n)])
        starts.append(len(frames) - n)
        frames = np.concatenate([frames[:-n], mixed, f[n:]])
        hand = np.concatenate([hand[:-n], mixed_hand, h[n:]])
        phase = np.concatenate([phase[:-n], p[:n], p[n:]])
    return frames, hand, phase, [s / fps for s in starts]


def palm_frame(pose, names, side='right'):
    """Rotation and origin of a grip frame: Y across the palm (pinky to index), X along the fingers,
    Z the palm normal; origin halfway from the wrist to the middle-finger base."""
    p = lambda j: pose[names.index(f'{side}_{j}'), :3, 3]
    fingers = p('middle1') - p('wrist')
    across = p('index1') - p('pinky1')
    across -= fingers * np.dot(across, fingers) / np.dot(fingers, fingers)
    x = fingers / np.linalg.norm(fingers); y = across / np.linalg.norm(across); z = np.cross(x, y)
    return np.column_stack([x, y, z]), (p('wrist') + p('middle1')) / 2


def smooth(u):
    u = np.clip(u, 0., 1.)
    return u * u * (3 - 2 * u)


def _rotation_between(a, b):
    a = np.asarray(a) / np.linalg.norm(a); b = np.asarray(b) / np.linalg.norm(b)
    cross = np.cross(a, b); cosine = float(np.clip(np.dot(a, b), -1, 1)); sine = np.linalg.norm(cross)
    if sine < 1e-8:
        if cosine > 0: return np.eye(3)
        axis = np.cross(a, [1, 0, 0] if abs(a[0]) < .9 else [0, 1, 0]); axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    axis = cross / sine
    skew = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + sine * skew + (1 - cosine) * (skew @ skew)


def _rotate_subtree(frames, parents, joint, rotation):
    indices = {joint}
    for i, p in enumerate(parents):
        if int(p) in indices: indices.add(i)
    indices = sorted(indices); pivot = frames[joint, :3, 3].copy()
    frames[indices, :3, 3] = (frames[indices, :3, 3] - pivot) @ rotation.T + pivot
    frames[indices, :3, :3] = rotation @ frames[indices, :3, :3]


def _two_bone(frames, parents, shoulder, elbow, wrist, goal):
    origin = frames[shoulder, :3, 3].copy()
    old_elbow, old_wrist = frames[elbow, :3, 3].copy(), frames[wrist, :3, 3].copy()
    first, second = np.linalg.norm(old_elbow - origin), np.linalg.norm(old_wrist - old_elbow)
    axis = goal - origin
    distance = np.clip(np.linalg.norm(axis), abs(first - second) + 1e-5, first + second - 1e-5)
    axis /= max(np.linalg.norm(axis), 1e-8)
    pole = old_elbow - origin - axis * np.dot(old_elbow - origin, axis)
    if np.linalg.norm(pole) < 1e-6:
        pole = np.cross(axis, [0., 0., 1.])
    pole /= np.linalg.norm(pole)
    along = (first * first - second * second + distance * distance) / (2 * distance)
    elbow_goal = origin + along * axis + np.sqrt(max(first * first - along * along, 0.)) * pole
    _rotate_subtree(frames, parents, shoulder, _rotation_between(old_elbow - origin, elbow_goal - origin))
    wrist_goal = origin + distance * axis
    _rotate_subtree(frames, parents, elbow, _rotation_between(frames[wrist, :3, 3] - frames[elbow, :3, 3], wrist_goal - frames[elbow, :3, 3]))


def arm_correction(frames, names, parents, side, palm_target, amount):
    """Move one palm toward a target with shoulder/elbow/wrist rotations only (no torso lean),
    keeping bone lengths and the elbow's original bend plane."""
    amount = float(np.clip(amount, 0, 1))
    frames = frames.copy()
    if amount == 0:
        return frames
    shoulder, elbow, wrist, palm = [names.index(f'{side}_{n}') for n in ('shoulder', 'elbow', 'wrist', 'middle1')]
    target = (1 - amount) * frames[palm, :3, 3] + amount * np.asarray(palm_target)
    # Rotating the forearm also swings the hand, so re-aim the wrist until the palm arrives.
    for _ in range(6):
        residual = target - frames[palm, :3, 3]
        if np.linalg.norm(residual) < 1e-4:
            break
        _two_bone(frames, parents, shoulder, elbow, wrist, frames[wrist, :3, 3] + residual)
    return frames
