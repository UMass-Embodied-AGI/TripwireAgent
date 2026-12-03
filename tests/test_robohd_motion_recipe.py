import numpy as np
from scipy.spatial.transform import Rotation

from robohd.motion import recipe

PARENTS = np.array([-1, 0, 1, 1])


def random_poses(n, seed=0):
    rng = np.random.default_rng(seed)
    local = np.tile(np.eye(4), (n, len(PARENTS), 1, 1))
    local[..., :3, :3] = Rotation.from_rotvec(rng.normal(size=(n * len(PARENTS), 3)) * .5).as_matrix().reshape(n, len(PARENTS), 3, 3)
    local[..., :3, 3] = rng.normal(size=(n, len(PARENTS), 3)) * .3
    return recipe.to_world(local, PARENTS)


def test_local_round_trip():
    W = random_poses(5)
    assert np.allclose(recipe.to_world(recipe.to_local(W, PARENTS), PARENTS), W)


def test_blends_hit_their_ends():
    a, b = random_poses(4, 1), random_poses(4, 2)
    for mix in (lambda w: recipe.blend_local(a, b, w, PARENTS), lambda w: recipe.interp_world(a, b, w)):
        assert np.allclose(mix(np.zeros(4)), a) and np.allclose(mix(np.ones(4)), b)


def test_local_blend_keeps_bone_lengths():
    a, b = random_poses(3, 3), random_poses(3, 4)
    la, lm = recipe.to_local(a, PARENTS), recipe.to_local(recipe.blend_local(a, b, np.full(3, .5), PARENTS), PARENTS)
    lb = recipe.to_local(b, PARENTS)
    assert np.allclose(lm[:, 1:, :3, 3], (la[:, 1:, :3, 3] + lb[:, 1:, :3, 3]) / 2)


def test_edit_applies_parent_relative_residual():
    W = random_poses(2, 5)
    rot = np.array([[0., 0., .3]]); pos = np.array([[.01, 0., 0.]])
    out = recipe.edit(W.copy(), np.array([1]), np.array([2]), np.c_[rot, pos][:, None], PARENTS)
    assert np.allclose(out[0], W[0]) and np.allclose(out[1, :2], W[1, :2])
    L, L0 = recipe.to_local(out, PARENTS), recipe.to_local(W, PARENTS)
    assert np.allclose(L[1, 2, :3, :3], L0[1, 2, :3, :3] @ Rotation.from_rotvec(rot[0]).as_matrix())
    assert np.allclose(L[1, 2, :3, 3], L0[1, 2, :3, 3] + pos[0]) and np.allclose(L[1, 3], L0[1, 3])


def test_residual_coding_round_trip():
    v = np.random.default_rng(7).normal(size=(9, 3, 6)) * .2
    assert np.abs(recipe.decode(recipe.encode(v)) - v).max() <= recipe.RES_UNIT


def test_evaluate_runs_stages_in_order():
    src = random_poses(6, 6)
    sample = lambda clip, t: src[np.round(np.asarray(t)).astype(int)]
    place = np.array([[0., 0., np.pi / 2, 1., 2., 0.]])
    empty = lambda k: {f's{k}_res_rows': np.zeros(0, int), f's{k}_res_joints': np.zeros(0, int), f's{k}_res': np.zeros((0, 0, 6), np.int32)}
    r = {'clips': np.array(['soma_uniform/bvh/x/a.bvh']), 'sample_clip': np.zeros(6, int), 'sample_time': np.arange(6.),
         's1_mode': np.array('world'), 's1_a': np.arange(6), 's1_b': np.full(6, -1), 's1_w': np.zeros(6),
         's1_seg': np.zeros(6, int), 's1_place': place, **empty(1),
         's2_mode': np.array('local'), 's2_a': np.array([0, 2]), 's2_b': np.array([-1, 3]), 's2_w': np.array([0., .25]),
         's2_seg': np.full(2, -1), 's2_place': np.zeros((0, 6)), **empty(2)}
    out = recipe.evaluate(r, sample, PARENTS)
    M = recipe.rigid(place)[0]
    assert np.allclose(out[0], M @ src[0])
    assert np.allclose(out[1], recipe.blend_local(M @ src[2:3], M @ src[3:4], np.array([.25]), PARENTS)[0])
    assert np.allclose(recipe.evaluate(r, sample, PARENTS, upto=1), M @ src)
