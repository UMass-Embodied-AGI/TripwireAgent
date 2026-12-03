import xml.etree.ElementTree as ET

import numpy as np

from robohd.scene import props
from robohd.scene.geometry import aabbs, motion_is_clear, restore, restore_cameras
from robohd.scene.skeleton import arm_correction, blend, capsule_model, chain, heading, local_frame, matrix_quaternion, palm_frame


def arm(angle):
    """Shoulder at the origin, elbow 0.3 m out along a direction turned by ``angle``, hand 0.25 m further."""
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
    frames = np.tile(np.eye(4), (3, 1, 1)); frames[:, :3, :3] = rot
    frames[1, :3, 3] = rot @ [.3, 0, 0]; frames[2, :3, 3] = rot @ [.55, 0, 0]
    return frames


def walker(x, yaw=0.):
    """Pelvis and hips at (x, 0) facing ``yaw``."""
    f = np.tile(np.eye(4), (3, 1, 1)); f[:, 0, 3] = x; f[:, 2, 3] = .9
    left = np.array([-np.sin(yaw), np.cos(yaw)]) * .1; f[1, :2, 3] += left; f[2, :2, 3] -= left
    return f


def test_blend_on_parent_relative_transforms_keeps_bone_lengths():
    mid = blend(arm(0.), arm(np.pi), .5, parents=[-1, 0, 1])
    assert np.isclose(np.linalg.norm(mid[1, :3, 3] - mid[0, :3, 3]), .3) and np.isclose(np.linalg.norm(mid[2, :3, 3] - mid[1, :3, 3]), .25)
    assert np.linalg.norm(blend(arm(0.), arm(np.pi), .5)[2, :3, 3]) < .1  # a world blend collapses the arm


def test_chain_continues_each_segment_where_the_last_one_ends():
    names, parents = ['pelvis', 'left_hip', 'right_hip'], [-1, 0, 0]
    seg = lambda: (np.stack([walker(x) for x in np.linspace(0, 1, 21)]), np.tile(np.eye(4), (21, 1, 1)), np.array(['walk'] * 21))
    frames, hand, phase, starts = chain([seg(), seg()], 0, .2, names, parents, 20)
    assert len(frames) == len(hand) == len(phase) == 21 + 21 - 4 and starts == [0., 17 / 20]
    x = frames[:, 0, 0, 3]
    assert np.all(np.diff(x) > 0) and np.isclose(x[-1], 1.85)  # the second starts on the first's frame -4
    assert np.allclose([heading(f, names) for f in frames], 0.)


def test_capsule_model_follows_the_skeleton():
    names = ['pelvis', 'spine1', 'head', 'left_wrist', 'left_index1', 'left_knee', 'twist']
    parents = np.array([-1, 0, 1, 1, 3, 0, 0])
    frame = np.tile(np.eye(4), (7, 1, 1))
    frame[:, :3, 3] = [[0, 0, 1], [0, 0, 1.3], [0, 0, 1.6], [.5, 0, 1.3], [.56, 0, 1.3], [0, 0, .5], [0, 0, 1.001]]
    turn = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.]]); frame[:, :3, :3] = turn  # local offsets are in the parent's frame
    m = capsule_model(names, parents, frame)
    assert m['edges'].tolist() == [0, 1, 1, 3, 0, 2]  # the 1 mm twist bone is left out; the head sphere comes last
    assert np.allclose(m['radii'], [.085, .035, .035, .008, .055, .09]) and m['hand'].tolist() == [False, False, True, True, False, False]
    assert np.allclose(m['local_ends'][2], turn.T @ [.5, 0, 0]) and np.allclose(m['local_ends'][-1], [0, .04, 0])
    ends = frame[m['edges'], :3, 3] + np.einsum('nij,nj->ni', frame[m['edges'], :3, :3], m['local_ends'])
    assert np.allclose(ends[:5], frame[[1, 2, 3, 4, 5], :3, 3])


def test_matrix_quaternion_handles_half_turns():
    q = matrix_quaternion(np.stack([np.eye(3), np.diag([-1., -1., 1.]), np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.]])]))
    assert np.allclose(q[0], [1, 0, 0, 0]) and np.allclose(np.abs(q[1]), [0, 0, 0, 1]) and np.allclose(q[2], [np.sqrt(.5), 0, 0, np.sqrt(.5)])


def test_local_frame_is_heading_free():
    names = ['pelvis', 'left_hip', 'right_hip', 'left_foot', 'right_foot', 'left_wrist', 'right_wrist', 'head', 'left_knee', 'right_knee']
    def pose(yaw):
        c, s = np.cos(yaw), np.sin(yaw); f = np.tile(np.eye(4), (10, 1, 1))
        local = np.array([[0, 0, .9], [0, .1, .9], [0, -.1, .9], [.2, .1, 0], [-.2, -.1, 0], [.3, .3, 1], [0, -.3, 1], [0, 0, 1.6], [.1, .1, .5], [0, -.1, .5]])
        f[:, 0, 3] = 2 + c * local[:, 0] - s * local[:, 1]; f[:, 1, 3] = 1 + s * local[:, 0] + c * local[:, 1]; f[:, 2, 3] = local[:, 2]
        return f[None]
    assert np.allclose(local_frame(pose(0.), names, 0), local_frame(pose(1.1), names, 0))


def test_palm_frame_and_arm_correction():
    names = ['pelvis', 'right_shoulder', 'right_elbow', 'right_wrist', 'right_middle1', 'right_index1', 'right_pinky1']
    parents = np.array([-1, 0, 1, 2, 3, 3, 3])
    f = np.tile(np.eye(4), (7, 1, 1))
    f[:, :3, 3] = [[0, 0, 1], [0, -.2, 1.4], [.25, -.2, 1.25], [.5, -.2, 1.3], [.58, -.2, 1.3], [.58, -.16, 1.3], [.58, -.24, 1.3]]
    R, origin = palm_frame(f, names, 'right')
    assert np.allclose(R, np.eye(3)) and np.allclose(origin, [.54, -.2, 1.3])
    target = np.array([.5, -.1, 1.2]); out = arm_correction(f, names, parents, 'right', target, 1.)
    assert np.allclose(out[4, :3, 3], target, atol=5e-3) and np.allclose(out[:2, :3, 3], f[:2, :3, 3])
    for a, b in ((1, 2), (2, 3), (3, 4)): assert np.isclose(np.linalg.norm(out[a, :3, 3] - out[b, :3, 3]), np.linalg.norm(f[a, :3, 3] - f[b, :3, 3]))
    assert arm_correction(f, names, parents, 'right', target, 0.) is not f and np.allclose(arm_correction(f, names, parents, 'right', target, 0.), f)


def test_motion_is_clear_checks_every_given_frame():
    starts = np.array([[[0., 0., 1.]], [[3., 0., 1.]], [[0., 0., 1.]]]); ends = starts + [0., 0., .5]
    low = np.array([[2.8, -.2, .8]]); high = low + [.4, .4, 1.]
    assert motion_is_clear(starts, ends, [.05], low, high, [0, 2]) and not motion_is_clear(starts, ends, [.05], low, high, range(3))


def test_restore_aabbs_and_cameras():
    import mujoco
    xml = ('<mujoco><worldbody><camera name="view" pos="0 0 2" fovy="60"/><body name="b"><joint name="j" type="slide" axis="1 0 0"/>'
           '<geom name="g" type="box" size=".1 .2 .3" euler="0 0 90"/></body></worldbody></mujoco>')
    root = ET.fromstring(xml)
    restore_cameras(root, {'cam_configs': {'view': {'pos': [1, 0, 2], 'quat': [1, 0, 0, 0], 'camera_attribs': {'fovy': 45}},
                                           'extra': {'pos': [0, 1, 1], 'quat': [1, 0, 0, 0]}}})
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode')); data = mujoco.MjData(model)
    assert np.allclose(model.cam_pos[model.camera('view').id], [1, 0, 2]) and model.cam_fovy[model.camera('view').id] == 45 and model.ncam == 2
    restore(model, data, np.array([.5, 1., 0.]))
    lo, hi = aabbs(model, data, np.array([0]))
    assert np.allclose(lo, [[.8, -.1, -.3]]) and np.allclose(hi, [[1.2, .1, .3]]) and data.time == .5


def test_props_are_visual_mocap_bodies(tmp_path, monkeypatch):
    import mujoco
    d = tmp_path / 'lightwheel/tool/Tool001'; (d / 'visual').mkdir(parents=True)
    (d / 'visual/a.obj').write_text('v 0 0 0\nv .1 0 0\nv 0 .1 0\nv 0 0 .1\nf 1 2 3\nf 1 2 4\nf 1 3 4\nf 2 3 4\n')
    (d / 'model.xml').write_text(
        '<mujoco><asset><mesh file="visual/a.obj" name="a_vis"/><material name="m" rgba="1 0 0 1"/></asset>'
        '<default><default class="visual"><geom group="1" contype="0" conaffinity="0" type="mesh"/></default></default>'
        '<worldbody><body><body name="object"><geom mesh="a_vis" type="mesh" class="visual" material="m"/>'
        '<geom mesh="a_vis" type="mesh" group="0"/>'
        '<body name="part" pos="0 0.2 0"><geom mesh="a_vis" type="mesh" class="visual" material="m"/></body>'
        '</body></body></worldbody></mujoco>')
    monkeypatch.setattr(props, 'object_dir', lambda asset: tmp_path / asset)
    root = ET.fromstring('<mujoco><asset/><worldbody/></mujoco>')
    bodies = props.add(root, [{'name': 'tool', 'asset': 'lightwheel/tool/Tool001', 'scale': [2, 1, 1]}, {'name': 'mop', 'primitive': 'mop'}])
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    assert bodies == ['scene_prop_tool', 'scene_prop_mop'] and model.nmocap == 2 and model.ngeom == 2 + 3  # the collision geom is left out
    assert not model.geom_contype.any() and not model.geom_conaffinity.any() and set(model.geom_group) == {1}
    tool = [g for g in range(model.ngeom) if model.geom_bodyid[g] == model.body('scene_prop_tool').id]
    assert np.allclose(model.geom_pos[tool[1]] - model.geom_pos[tool[0]], [0, .2, 0])  # the nested part's offset
    assert root.find(".//mesh[@name='scene_prop_tool_a_vis']").get('scale') == '2.0 1.0 1.0'
    assert props.baked_index({'fps': 30, 'prop_pos': np.zeros((10, 1, 3))}, .1) == 3 and props.baked_index({'fps': 30, 'prop_pos': np.zeros((10, 1, 3))}, 9.) == 9
