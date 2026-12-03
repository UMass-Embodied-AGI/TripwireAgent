import numpy as np

from robohd.motion import store


def test_paths_follow_env(tmp_path, monkeypatch):
    monkeypatch.setenv('ROBOHD_DATA', str(tmp_path))
    assert store.data_root() == tmp_path and store.library_dir() == tmp_path / 'motion_library'
    assert store.dataset_dir('WashFish') == tmp_path / 'robocasa365/WashFish/lerobot'


def test_load(tmp_path, monkeypatch):
    monkeypatch.setenv('ROBOHD_DATA', str(tmp_path))
    (tmp_path / 'motions').mkdir()
    T = np.tile(np.eye(4), (3, 2, 1, 1))
    base = dict(transforms=T, names=np.array(['pelvis', 'spine1']), parents=np.array([-1, 0]), fps=np.array(20))
    np.savez(tmp_path / 'motions/a.npz', **base)
    np.savez(tmp_path / 'motions/b.npz', **base, baked_fps=np.array(20), baked_prop_names=np.array(['knife']), baked_prop_pos=np.zeros((3, 1, 3)),
             baked_prop_quat=np.zeros((3, 1, 4)), baked_door_joints=np.array([], dtype='<U1'), baked_door_qpos=np.zeros((3, 0)))
    a, b = store.load('a'), store.load('b')
    assert a['baked'] is None and a['names'] == ['pelvis', 'spine1'] and a['fps'] == 20 and a['transforms'].shape == (3, 2, 4, 4)
    assert b['baked']['prop_names'] == ['knife'] and b['baked']['door_joints'] == [] and b['baked']['fps'] == 20
