import numpy as np

from robohd.motion import library

NAMES = ['pelvis', 'left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_foot', 'right_foot', 'left_wrist', 'right_wrist', 'head']


def walk(frames=60, fps=30, speed=1.):
    T = np.tile(np.eye(4), (frames, len(NAMES), 1, 1))
    offsets = {'left_hip': [0, .1, 0], 'right_hip': [0, -.1, 0], 'left_knee': [0, .1, -.45], 'right_knee': [0, -.1, -.45],
               'left_foot': [0, .1, -.9], 'right_foot': [0, -.1, -.9], 'left_wrist': [0, .3, 0], 'right_wrist': [0, -.3, 0], 'head': [0, 0, .6]}
    for k in range(frames):
        T[k, :, :3, 3] = [speed * k / fps, 0, .95]
        for n, o in offsets.items():
            T[k, NAMES.index(n), :3, 3] += o
    return T


def test_describe_straight_walk():
    d = library.describe(walk(), NAMES, 30., [], loop=False)
    assert d['frames'] == 60 and abs(d['turn_deg']) < 1e-6 and np.allclose(d['root_delta_m'], [59 / 30, 0], atol=1e-3)
    assert np.isclose(d['speed_ms'], 1., atol=1e-3) and 'loop' not in d


def test_phases():
    pelvis = np.c_[np.r_[np.zeros(30), np.arange(30) / 30], np.zeros(60), np.zeros(60)]
    p = library.phases(pelvis, 30)
    assert p[0] == 'stop' and p[-10] == 'walk_to'
