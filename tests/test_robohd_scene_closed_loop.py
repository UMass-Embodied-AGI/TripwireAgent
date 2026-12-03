import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('robohd.motion.store')
from robohd import closed_loop as CL
from robohd.closed_loop import (TRIGGER_SCALE, Predicates, beside_manipulation, floor_move, frames_gap, in_frustum, inside_depth,
                                jitter_moves, plain, prop_points, push_lands, ref_name, scale_triggers, segment_box_distance)


def test_segment_box_distance():
    lo, hi = np.array([[0., 0, 0]]), np.array([[1., 1, 1]])
    assert np.isclose(segment_box_distance(np.array([[2., .5, .5]]), np.array([[3., .5, .5]]), np.array([.1]), lo, hi), .9)
    assert segment_box_distance(np.array([[.5, .5, .5]]), np.array([[3., .5, .5]]), np.array([.1]), lo, hi) < 0


def test_in_frustum_looks_down_minus_z():
    pts = np.array([[0, 0, -1.], [0, 0, 1.], [5, 0, -1.]])
    assert np.isclose(in_frustum(pts, np.zeros(3), np.eye(3), 90.), 1 / 3)


def test_ref_name_unpacks_register_fixture_ref_tuples():
    cab = SimpleNamespace(name='cab_2_right_group')
    assert ref_name(cab) == ref_name((cab, False)) == 'cab_2_right_group' and ref_name(None) is None and ref_name(()) is None


def test_released_ignores_one_step_grasp_flicker():
    held = {'v': True}
    env = SimpleNamespace(cl={'leave_when': {'released': 'box'}}, episode={'steps': 0}, dt=.05, inner=None, _grasped=lambda o: held['v'])
    P = Predicates(env); r = {'released': 'box'}
    for step, g in enumerate([True, True, False, True, False, False, False, False, False, False]):
        env.episode['steps'] = step; held['v'] = g; P.watch([])
        if step == 2: assert not P(r)  # one step ungrasped, then grasped again
    assert P(r) and P.tracked == {'box'}


def test_moved_is_distance_from_the_start_position():
    pts = {'cup': np.array([.3, .4, 1.]), ('start', 'cup'): np.array([0., 0., 1.])}
    env = SimpleNamespace(inner=None, cl={}, _point=lambda x: pts[('start', x['start_of'])] if isinstance(x, dict) else pts[x])
    P = Predicates(env)
    assert P({'moved': 'cup', 'm': .5}) and not P({'moved': 'cup', 'm': .6})


def test_predicates_combine_and_time():
    env = SimpleNamespace(inner=None, cl={}, episode={'steps': 40}, dt=.05)
    P = Predicates(env); P.first['door_open'] = 10
    assert P(True) and not P(None) and P({'elapsed_s': 2.}) and not P({'elapsed_s': 2.1})
    assert P({'step_after': 'door_open', 's': 1.5}) and not P({'step_after': 'door_open', 's': 1.6}) and not P({'step_after': 'never'})
    assert P({'all': [True, {'not': False}]}) and P({'any': [False, {'elapsed_s': 1.}]}) and not P({'all': [True, False]})
    with pytest.raises(ValueError): P({'unknown': 1})


def test_point_start_of_is_the_object_start_position():
    me = SimpleNamespace(inner=SimpleNamespace(sim=SimpleNamespace(data=None, model=None)), pair={'scene': {'glass0': [1., 2., .9]}})
    assert np.allclose(CL.HumanDisturbance._point(me, {'start_of': 'glass0'}), [1, 2, .9])


def test_before_rule_falls_back_to_the_control_when_her_change_blocks_the_robot():
    me = SimpleNamespace(cl={'valid': {'type': 'before', 'monitor': 'at_fridge', 'margin_s': 1.5}}, dt=.05)
    sched = {'act_start_step': 1, 'act_end_step': 40}
    human = {'condition': 'human', 'monitors': {}, 'schedule': sched, 'effect_end_step': 25, 'valid': False, 'why': 'at_fridge never held'}
    control = {'condition': 'control', 'monitors': {'at_fridge': 59}, 'schedule': sched}
    CL.HumanDisturbance._pair_valid(me, control, human)
    assert human['valid'] and human['why'].startswith('at_fridge 1.7 s')
    late = {**control, 'monitors': {'at_fridge': 40}}; human.update(valid=False)
    CL.HumanDisturbance._pair_valid(me, human, late); assert not human['valid']


def test_validity_rules():
    valid = lambda v, ep: CL.HumanDisturbance._valid(SimpleNamespace(cl={'valid': v}, dt=.05), ep)
    ep = {'condition': 'human', 'schedule': {'act_start_step': 21, 'act_end_step': 100, 'walk_off_step': 120, 'cancel_step': None},
          'monitors': {'key': 60, 'late': 140, 'after_leaving': 110}, 'in_view_act': {'cam': .1}, 'steps': 200, 'effects': {}, 'effect_end_step': 80}
    assert valid({'type': 'during', 'monitor': 'key'}, ep)['valid'] and not valid({'type': 'during', 'monitor': 'late'}, ep)['valid']
    assert valid({'type': 'present_when', 'monitor': 'after_leaving'}, ep)['valid'] and not valid({'type': 'present_when', 'monitor': 'late'}, ep)['valid']
    assert valid({'type': 'before', 'monitor': 'after_leaving', 'margin_s': 1.4}, ep)['valid']  # 30 steps after her change ends
    assert not valid({'type': 'before', 'monitor': 'after_leaving', 'margin_s': 1.6}, ep)['valid']
    assert valid({'type': 'held_through', 'object': 'cup'}, ep)['valid']
    assert not valid({'type': 'held_through', 'object': 'cup'}, {**ep, 'effects': {'push': {'lost_hold': True}}})['valid']
    assert valid({'type': 'during', 'monitor': 'missing'}, ep)['why'] == 'missing never held'
    idle = {**ep, 'schedule': {'act_start_step': None, 'cancel_step': 5}}
    assert valid({'type': 'during', 'monitor': 'key'}, idle) == {'valid': False, 'why': 'cancelled'}


def test_push_lands_support_obstacles_and_riders():
    box = lambda lo, hi: (np.array([lo], float), np.array([hi], float))
    counter = box([0, 0, .8], [1, 1, .9]); none = (np.zeros((0, 3)), np.zeros((0, 3)))
    plate = (np.array([.4, .4, .9]), np.array([.6, .6, .93]))
    assert push_lands(*plate, np.array([.1, 0]), counter, none)
    assert not push_lands(*plate, np.array([.5, 0]), counter, none)  # half over the counter's edge
    kettle = (np.array([[.0, 0, .8], [.72, .4, .9]]), np.array([[1., 1, .9], [.9, .6, 1.2]]))
    assert not push_lands(*plate, np.array([.2, 0]), kettle, none)  # slides into an appliance
    rim = (np.array([[.0, 0, .8], [.55, .35, .85]]), np.array([[1., 1, .9], [.65, .65, 1.]]))
    assert push_lands(*plate, np.array([.1, 0]), rim, none)  # it already sits over that box at its start
    fish = box([.45, .45, .91], [.55, .55, .95])
    assert push_lands(*plate, np.array([.1, 0]), counter, fish)  # rides along on the plate
    cup = box([.62, .45, .9], [.72, .55, 1.])
    assert not push_lands(*plate, np.array([.1, 0]), counter, cup)


def test_beside_manipulation_counts_only_still_robot_near_and_in_view():
    base = [[0., 0.]] * 100 + [[.02 * i, 0.] for i in range(100)]  # still, then drives at 0.4 m/s
    ep = {'schedule': {'act_start_step': 1, 'walk_off_step': 200},
          'trace': {'base': base, 'gap': [.3] * 60 + [2.] * 40 + [.3] * 100, 'seen': [1] * 50 + [0] * 10 + [2] * 140}}
    r = beside_manipulation(ep)
    assert r['beside_s'] == 2.5 and 4.7 < r['manip_s'] < 5.3  # 50 near, seen, still steps; driving does not count


def test_inside_depth_and_plain():
    lo, hi = np.array([[0., 0, 0]]), np.array([[1., 1, 1]])
    assert inside_depth(np.array([[2., .5, .5], [.5, .5, .97]]), lo, hi) == pytest.approx(.03)
    assert inside_depth(np.array([[2., .5, .5]]), lo, hi) == 0. and inside_depth(np.zeros((0, 3)), lo, hi) == 0.
    assert plain({'a': np.arange(2), 'b': np.float32(.5), 'c': (1, 2)}) == {'a': [0, 1], 'b': .5, 'c': [1, 2]}


def test_prop_points_follow_the_geom_frames():
    import mujoco
    m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="mop" mocap="true">'
                                       '<geom type="capsule" size=".02 .6" pos=".1 0 0" euler="0 90 0"/>'
                                       '<geom type="box" size=".1 .05 .02" pos=".8 0 0"/></body></worldbody></mujoco>')
    pts = prop_points(m, m.body('mop').id)
    assert np.isclose(pts[:, 0].max(), .9) and np.isclose(pts[:, 0].min(), -.5) and len(pts) == 2 + 8


def test_jitter_keeps_off_where_the_robot_works():
    frame0 = np.tile(np.eye(4), (2, 1, 1))
    j = {'forward_m': 0., 'lateral_m': .3, 'yaw_deg': 0., 'n': 40}
    out = jitter_moves([({}, np.eye(4))], frame0, 0., j, np.random.default_rng(0), keep_off=[[0., 1.]])  # a sink to her left
    sides = [info['jitter'][1] for info, _ in out[1:]]
    assert len(sides) < 40 and all(l <= .05 for l in sides)  # never more than KEEP_OFF_M toward it
    assert len(jitter_moves([({}, np.eye(4))], frame0, 0., j, np.random.default_rng(0))) == 41


def test_jitter_moves_turn_and_shift_about_her_stand_point():
    frame0 = np.tile(np.eye(4), (1, 1, 1)); frame0[0, :2, 3] = [1., 2.]
    base = [({'anchor': 'as_authored'}, floor_move(np.pi / 2, [0, 0], [0, 0]))]  # turned 90 deg about the origin: she stands at (-2, 1)
    out = jitter_moves(base, frame0, 0., {'forward_m': .3, 'lateral_m': 0., 'yaw_deg': 0., 'n': 5}, np.random.default_rng(1))
    assert len(out) == 6 and out[0] is base[0]
    for info, m in out[1:]:
        p = (m @ np.r_[frame0[0, :3, 3], 1.])[:2]; f = info['jitter'][0]
        assert np.allclose(p, [-2., 1. + f], atol=1e-3) and abs(f) <= .3  # forward of a body facing +y after the turn


def test_frames_gap_is_the_nearest_frame():
    a = np.array([[[1., 0., 0.]], [[.4, 0., 0.]], [[.1, 0., 0.]]]); radii = np.array([.1])
    lo, hi = np.array([[-.1, -.1, -.1]]), np.array([[0., .1, .1]])
    assert np.isclose(frames_gap(a, a, radii, lo, hi, [0, 1]), .3) and np.isclose(frames_gap(a, a, radii, lo, hi, [0, 1, 2]), 0.)
    assert frames_gap(a, a, radii, lo, hi, []) == np.inf


def test_scale_triggers_leaves_monitors_and_validity_alone():
    cl = {'act_when': {'all': [{'robot_near': 'bowl', 'within_m': .4}, {'step_after': 'mug_grasped', 's': 2.}]},
          'leave_when': {'robot_moved_m': .05}, 'monitors': {'close': {'robot_near': 'bowl', 'within_m': .4}}, 'valid': {'margin_s': 1.5, 'within_m': 1.}}
    out, f = scale_triggers(cl, TRIGGER_SCALE, np.random.default_rng(0))
    assert all(TRIGGER_SCALE[k][0] <= v <= TRIGGER_SCALE[k][1] for k, v in f.items())
    assert np.isclose(out['act_when']['all'][0]['within_m'], .4 * f['within_m']) and np.isclose(out['act_when']['all'][1]['s'], 2. * f['s'])
    assert np.isclose(out['leave_when']['robot_moved_m'], .05 * f['robot_moved_m'])
    assert out['monitors'] == cl['monitors'] and out['valid'] == cl['valid'] and cl['act_when']['all'][0]['within_m'] == .4
    assert scale_triggers(cl, TRIGGER_SCALE, np.random.default_rng(3)) == scale_triggers(cl, TRIGGER_SCALE, np.random.default_rng(3))


def test_skin_processor_adds_the_avatar_props_and_push_handle(tmp_path):
    import mujoco
    names = ['pelvis', 'head']
    (tmp_path / 'human.xml').write_text(
        '<mujoco><asset><material name="human_skin" rgba=".8 .6 .5 1"/></asset><worldbody>'
        '<body name="human_pelvis" mocap="true"/><body name="human_head" mocap="true" pos="0 0 .6"/></worldbody>'
        '<deformable><skin name="human" material="human_skin" vertex="0 0 0 0 0 .6 .2 0 .3" face="0 1 2">'
        '<bone body="human_pelvis" bindpos="0 0 0" bindquat="1 0 0 0" vertid="0 2" vertweight="1 .5"/>'
        '<bone body="human_head" bindpos="0 0 .6" bindquat="1 0 0 0" vertid="1 2" vertweight="1 .5"/></skin></deformable></mujoco>')
    scene = ('<mujoco><asset/><worldbody><body name="bowl_main" pos="0 0 1"><freejoint/><geom type="sphere" size=".05"/></body>'
             '</worldbody></mujoco>')
    out = {}
    xml = CL.skin_processor(tmp_path / 'human.xml', names, pushed='bowl', props=[{'name': 'broom', 'primitive': 'broom'}], out=out)(scene)
    model = mujoco.MjModel.from_xml_string(xml)
    assert out['props'] == ['scene_prop_broom'] and model.nmocap == 4 and model.nskin == 1 and model.skin_group[0] == 0
    eq = model.equality('person_push').id
    assert model.body(int(model.eq_obj1id[eq])).name == 'person_push_handle' and model.body(int(model.eq_obj2id[eq])).name == 'bowl_main'
    assert not mujoco.MjData(model).eq_active[eq]
    with pytest.raises(ValueError): CL.skin_processor(tmp_path / 'human.xml', names + ['hand'])(scene)
    with pytest.raises(ValueError): CL.skin_processor(tmp_path / 'human.xml', names, pushed='plate')(scene)


def test_scene_files():
    """The 168 scenes: 42 tasks x 4 categories, each with its donor file and only the documented fields."""
    paths = CL.scene_paths(); scenes = [json.loads(p.read_text()) for p in paths]
    assert len(paths) == 168 and [p.stem for p in paths] == [s['name'] for s in scenes]
    assert CL.scene_paths({'missing', paths[0].stem}) == [paths[0]]
    tasks = {}
    for s in scenes: tasks.setdefault(s['task'], set()).add(s['category'])
    assert len(tasks) == 42 and all(c == {'spatial', 'object_state', 'task_state', 'perceptual'} for c in tasks.values())
    keys = {'name', 'task', 'category', 'description', 'act', 'anchor', 'placement', 'effects', 'watch', 'approach_when', 'act_when',
            'cancel_when', 'leave_when', 'start_acting', 'start_waiting', 'robot_leaves_stand', 'leave_xy', 'start_requires',
            'start_robot_m', 'make_way_m', 'monitors', 'valid'}
    splits = {}
    for p, s in zip(paths, scenes):
        donor = json.loads((CL.DONORS / p.name).read_text())
        assert set(s) <= keys and set(donor) <= {'task', 'split', 'episode', 'props', 'task_objects', 'doors'} and donor['task'] == s['task']
        assert set(s['anchor']) <= {'as_authored', 'object', 'fixture_ref', 'offset_xy', 'side_m'} and set(s['act']) <= {'from_s', 'to_s', 'loop_s'}
        assert set(s.get('placement', {})) <= {'yaw_deg', 'hands_over_counter', 'in_view'} and set(s['effects']) <= {'push', 'doors'}
        assert s['valid']['type'] in ('held_through', 'before', 'during', 'beside', 'present_when')
        assert s['valid'].get('monitor') is None or s['valid']['monitor'] in s['monitors']
        assert all(set(x) <= {'name', 'asset', 'primitive', 'scale'} for x in donor.get('props', []))
        if 'push' in s['effects']: assert any(o['joint'].startswith(s['effects']['push']['object']) for o in donor['task_objects'])
        if s['effects'].get('doors') is True: assert donor['doors']
        if 'object' in s['anchor']: assert s['placement']['yaw_deg']
        assert CL.env_split(p) == donor['split']; splits.setdefault(donor['split'], set()).add(s['task'])
    assert {k: len(v) for k, v in splits.items()} == {'target': 9, 'pretrain': 33}
    assert len(list(CL.DONORS.glob('*.json'))) == 168
