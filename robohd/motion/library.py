"""The motion library of the reactive person: BONES-SEED takes (a standing hub, turns in place, walking start / loop /
stop, arcs, back and side steps, idles) retargeted onto the avatar at the origin facing +X, and an index of what
each take does (heading change, root displacement, speed, foot contacts, the dataset's temporal labels, a seamless
loop window for loop roles, start and end pose features for joining takes)."""
import json

import numpy as np

from . import retarget

POSE_JOINTS = ('left_foot', 'right_foot', 'left_wrist', 'right_wrist', 'head', 'left_knee', 'right_knee')
CONTACT_HEIGHT_M, CONTACT_SPEED_MS = .06, .2


def phases(pelvis, fps, speed=.25):
    """'walk_to' while the pelvis moves horizontally, otherwise 'stop'."""
    velocity = np.linalg.norm(np.gradient(pelvis[:, :2], axis=0), axis=1) * fps
    smooth = np.convolve(velocity, np.ones(9) / 9, mode='same')
    return np.where(smooth > speed, 'walk_to', 'stop')


def import_take(retargeter, clip, face_xy=(1., 0.), stand_xy=(0., 0.)):
    """A whole clip at 30 fps, turned so the performer faces ``face_xy`` at the first frame (hip axis turned +90 deg)
    and moved so the mean pelvis position is ``stand_xy``; returns the trajectory arrays."""
    fps = retarget.FPS
    times = np.arange(0., clip.duration + 1e-9, 1 / fps)
    times = times[times <= clip.duration]
    T = retargeter.poses(clip, times)
    across = retargeter.source_positions(clip, times[:1])[0]
    across = across[clip.names.index('RightLeg'), :2] - across[clip.names.index('LeftLeg'), :2]
    yaw = np.arctan2(face_xy[1], face_xy[0]) - np.arctan2(across[0], -across[1])
    turn = np.eye(4); turn[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
    T = turn @ T
    T[..., :2, 3] += np.asarray(stand_xy, float) - T[:, 0, :2, 3].mean(axis=0)
    names = retargeter.names; hand = names.index('right_middle1')
    return {'transforms': T, 'hand': T[:, hand].copy(), 'phase': phases(T[:, 0, :3, 3], fps), 'names': np.array(names),
            'parents': retargeter.parents, 'fps': np.array(fps), 'object_target': T[-1, hand, :3, 3].copy(),
            'object_names': np.array([], dtype='<U1')}


def heading(frame, names):
    across = frame[names.index('right_hip'), :2, 3] - frame[names.index('left_hip'), :2, 3]
    return np.arctan2(across[0], -across[1])


def local_frame(T, names, k):
    """Positions of POSE_JOINTS relative to the pelvis in the heading frame at frame k (feature vector)."""
    yaw = heading(T[k], names); c, s = np.cos(-yaw), np.sin(-yaw)
    p = np.stack([T[k, names.index(j), :3, 3] - T[k, 0, :3, 3] for j in POSE_JOINTS])
    return np.c_[c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1], p[:, 2]]


def contacts(T, names, fps):
    """Per-frame foot contact (low and slow), left and right."""
    out = {}
    for side in ('left', 'right'):
        p = T[:, names.index(f'{side}_foot'), :3, 3]
        v = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1) * fps]
        out[side] = (p[:, 2] - p[:, 2].min() < CONTACT_HEIGHT_M) & (v < CONTACT_SPEED_MS)
    return out


def loop_window(T, names, fps, min_s=.8):
    """Frames (i, j) with the closest pose and the same foot contacts, j - i >= min_s: a seamless cycle."""
    F = len(T); feats = np.stack([local_frame(T, names, k).ravel() for k in range(F)])
    c = contacts(T, names, fps); key = c['left'].astype(int) * 2 + c['right']
    gap, best = int(min_s * fps), (np.inf, 0, F - 1)
    for i in range(0, F - gap, 2):
        j = np.arange(i + gap, F); j = j[key[j] == key[i]]
        if not len(j): continue
        d = np.linalg.norm(feats[j] - feats[i], axis=1); k = int(np.argmin(d))
        if d[k] < best[0]: best = (float(d[k]), i, int(j[k]))
    return {'start': best[1], 'end': best[2], 'pose_error': round(best[0], 3)}


def describe(T, names, fps, events, loop=False):
    """What a take does, measured in its own start frame."""
    yaw0, yaw = heading(T[0], names), np.unwrap([heading(f, names) for f in T])
    d = T[-1, 0, :2, 3] - T[0, 0, :2, 3]; c, s = np.cos(-yaw0), np.sin(-yaw0)
    path = np.linalg.norm(np.diff(T[:, 0, :2, 3], axis=0), axis=1).sum()
    feet = contacts(T, names, fps)
    out = {'frames': len(T), 'seconds': round(len(T) / fps, 2), 'turn_deg': round(float(np.degrees(yaw[-1] - yaw[0])), 1),
           'root_delta_m': [round(float(c * d[0] - s * d[1]), 3), round(float(s * d[0] + c * d[1]), 3)],
           'path_m': round(float(path), 3), 'speed_ms': round(float(path * fps / max(1, len(T) - 1)), 3),
           'contact_fraction': {k: round(float(v.mean()), 3) for k, v in feet.items()},
           'start_pose': local_frame(T, names, 0).round(3).tolist(), 'end_pose': local_frame(T, names, len(T) - 1).round(3).tolist(),
           'events': events}
    if loop: out['loop'] = loop_window(T, names, fps)
    return out


def temporal_labels(path, filenames):
    """The dataset's temporal labels (events) of the given takes; empty when the labels file is absent."""
    labels = {}
    if path.exists():
        with open(path) as f:
            for line in f:
                j = json.loads(line)
                if j['filename'] in filenames: labels[j['filename']] = j['events']
    return labels


def write_index(out, rows, takes, labels):
    index = []
    for r in rows:
        T, names, fps = takes[r['filename']]['transforms'], takes[r['filename']]['names'].tolist(), float(takes[r['filename']]['fps'])
        index.append({**r, **describe(T, names, fps, labels.get(r['filename'], []), loop=r['role'].endswith('_loop') or r['role'] == 'idle_hub')})
    (out / 'index.json').write_text(json.dumps({'fps': fps, 'names': names, 'takes': index}, indent=1) + '\n')
