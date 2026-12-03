import numpy as np

from robohd.human_controller import Composer, Grid, along, canonical, heading, lay_on_route, route_length

NAMES = ['pelvis', 'left_hip', 'right_hip']


def body(x, y, yaw):
    """A three-joint 'skeleton' at (x, y) facing yaw (hips across)."""
    f = np.tile(np.eye(4), (3, 1, 1)); f[:, :2, 3] = [x, y]; f[:, 2, 3] = .9
    c, s = np.cos(yaw), np.sin(yaw); left = np.array([-s, c]) * .1
    f[1, :2, 3] += left; f[2, :2, 3] -= left
    return f


def test_heading_and_canonical():
    T = np.stack([body(1., 2., .7), body(1.5, 2.4, .7)])
    assert np.isclose(heading(T[0], NAMES), .7)
    C = canonical(T, NAMES)
    assert np.allclose(C[0, 0, :2, 3], 0) and np.isclose(heading(C[0], NAMES), 0, atol=1e-9)


def test_route_goes_around_a_wall_and_stays_clear():
    g = Grid([0, 0], [4, 4], (np.array([[1.8, 0, 0]]), np.array([2.2, 3., 1]).reshape(1, 3)), radius=.2)
    pts = g.route([.5, .5], [3.5, .5])
    assert pts is not None and np.allclose(pts[0], [.5, .5]) and np.allclose(pts[-1], [3.5, .5])
    assert pts[:, 1].max() > 3.0 and route_length(pts) > 6.0
    dense = np.concatenate([np.linspace(a, b, 20) for a, b in zip(pts[:-1], pts[1:])])
    assert all(g.free(p) for p in dense[5:-5])


def test_along_and_straight_route_keeps_the_walk():
    pts = np.array([[0., 0], [2., 0]])
    p, t, n = along(pts, .5)
    assert np.allclose(p, [.5, 0]) and np.allclose(t, [1, 0]) and np.allclose(n, [0, 1])
    walk = np.stack([body(x, .02 * np.sin(x * 6), 0.) for x in np.linspace(0, 2, 30)])
    out, scale = lay_on_route(walk, NAMES, pts, progress=2.)
    ramp = walk[-1, 0, 1, 3] * np.linspace(0, 1, 30)  # only the drift by the end is taken out; the sway stays
    assert np.isclose(scale, 1) and np.allclose(out[:, :, 1, 3], walk[:, :, 1, 3] - ramp[:, None], atol=1e-6)
    assert np.allclose(out[:, :, 0, 3], walk[:, :, 0, 3], atol=1e-6) and np.allclose(out[-1, 0, :2, 3], pts[-1], atol=1e-6)


def test_a_walk_that_drifts_sideways_still_ends_on_the_route_end():
    pts = np.array([[0., 0], [2., 0], [2., -1.5]])
    walk = np.stack([body(x, .3 * x / 3.5, 0.) for x in np.linspace(0, 3.5, 40)])  # 0.3 m off to the side by its end
    out, _ = lay_on_route(walk, NAMES, pts, progress=3.5)
    assert np.allclose(out[-1, 0, :2, 3], pts[-1], atol=1e-6) and np.allclose(out[0, 0, :2, 3], pts[0], atol=1e-6)


def test_turn_in_place_ends_on_its_spot():
    import pytest
    from robohd.human_controller import Library, turn_in_place
    store = pytest.importorskip('robohd.motion.store')
    if not (store.library_dir() / 'index.json').exists(): pytest.skip('no motion library')
    lib = Library(store.library_dir()); _, (T, _, _) = lib.role('walk_loop'); start = T[0]
    for deg in (45, 135, 180, -90):
        for k in range(3):
            t = turn_in_place(lib, start, np.radians(deg), k)
            assert np.allclose(t[-1, 0, :2, 3], start[0, :2, 3], atol=1e-6)
            assert np.isclose(np.angle(np.exp(1j * (heading(t[-1], lib.names) - heading(start, lib.names) - np.radians(deg)))), 0, atol=1e-3)


def test_lay_on_turned_route_turns_the_walk():
    pts = np.array([[0., 0], [0., 2.]])
    walk = np.stack([body(x, 0., 0.) for x in np.linspace(0, 2, 20)])
    out, _ = lay_on_route(walk, NAMES, pts, progress=2.)
    assert np.allclose(out[-1, 0, :2, 3], [0, 2], atol=1e-6) and np.isclose(heading(out[-1], NAMES), np.pi / 2, atol=1e-6)


def test_route_can_leave_a_stand_pose_at_a_counter():
    counter = (np.array([[0., 0, 0]]), np.array([[3., .6, .9]]))
    g = Grid([0, -2], [3, 2.2], counter, radius=.35)
    stand = np.array([1.5, .8])  # 20 cm from the counter front: inside the walking inflation
    assert not g.free(stand)
    pts = g.route(stand, [1.5, 1.8])
    assert pts is not None and np.allclose(pts[0], stand)
    assert np.isfinite(g.reach(stand)[g.cell_of([1.5, 1.8])]) and not np.isfinite(g.reach(stand)[g.cell_of([1.5, -1.5])])


def test_route_steps_out_of_the_robot_margin():
    g = Grid([0, 0], [4, 4], (np.zeros((0, 3)), np.zeros((0, 3))), radius=.3)
    robot = (np.array([[1.6, 1.6, 0]]), np.array([[2.0, 2.0, 1.]]))
    g.with_robot(robot)
    here = np.array([2.25, 1.8])  # 25 cm from the robot: inside its margin
    assert not g.free(here) and g.route(here, [3.6, 3.6]) is not None


def test_plan_without_idle_spot_when_she_starts_at_her_place():
    grid = Grid(np.zeros(3), np.array([.6, .6, 2.]), (np.zeros((0, 3)), np.zeros((0, 3))))  # too small for an idle spot >= 1 m away
    frames = np.tile(np.eye(4), (2, 1, 1, 1)); frames[:, :, :2, 3] = .3
    none = (np.zeros((0, 3)), np.zeros((0, 3)))
    c = Composer(lib=None)
    assert c.plan(grid, [({}, frames)], none, lambda f: True)[1]['reason'] == 'no reachable idle spot'
    ok, info = Composer(lib=None).plan(grid, [({}, frames)], none, lambda f: True, need_idle=False)
    assert ok and info['idle_unneeded'] and info['idle'] == info['stand']


def test_idle_spot_keeps_away_from_where_the_robot_works():
    grid = Grid(np.zeros(3), np.array([6., 6., 2.]), (np.zeros((0, 3)), np.zeros((0, 3))))
    frames = np.tile(np.eye(4), (2, 1, 1, 1)); frames[:, :, :2, 3] = 3.
    none, work = (np.zeros((0, 3)), np.zeros((0, 3))), np.array([[3., 5.5], [3., .5]])
    for seed in range(5):
        c = Composer(lib=None, rng=np.random.default_rng(seed))
        ok, info = c.plan(grid, [({}, frames)], none, lambda f: True, avoid_xy=work)
        assert ok and info['idle_avoids_task'] and np.min(np.linalg.norm(c.idle_xy - work, axis=1)) >= Composer.IDLE_AVOID_M


def test_stand_pose_snug_against_a_counter_can_be_left():
    counter = (np.array([[0., 0, 0]]), np.array([[6., .5, .9]]))
    grid = Grid(np.zeros(3), np.array([6., 6., 2.]), counter)
    frames = np.tile(np.eye(4), (2, 1, 1, 1)); frames[:, :, :2, 3] = [3., .61]  # pelvis 11 cm from the counter
    none = (np.zeros((0, 3)), np.zeros((0, 3)))
    ok, info = Composer(lib=None).plan(grid, [({}, frames)], none, lambda f: True)
    assert ok and np.linalg.norm(np.asarray(info['idle']) - [3., .61]) > 1.


def test_robot_at_stand_false_ignores_the_robot_start_pose():
    grid = Grid(np.zeros(3), np.array([6., 6., 2.]), (np.zeros((0, 3)), np.zeros((0, 3))))
    frames = np.tile(np.eye(4), (2, 1, 1, 1)); frames[:, :, :2, 3] = 3.
    robot = (np.array([[2.7, 2.7, 0.]]), np.array([[3.3, 3.3, 1.2]]))  # stands where she will act
    assert Composer(lib=None).plan(grid, [({}, frames)], robot, lambda f: True)[1]['robot_at_stand'] == 1
    assert Composer(lib=None).plan(grid, [({}, frames)], robot, lambda f: True, robot_at_stand=False)[0]


def test_a_turn_into_the_counter_steps_back_while_turning():
    t = np.stack([body(0., .05 if k >= 5 else 0., a) for k, a in enumerate(np.linspace(0, np.pi, 10))])  # her last steps go 5 cm into the counter
    c = Composer.__new__(Composer); c.events = {}; c.clearance = lambda f: float(-f[:, 0, 1, 3].max())
    out = c._step_back(t)
    assert np.allclose(out[0, 0, :3, 3], t[0, 0, :3, 3]) and c.events['stepped_back_m'] == .1 and out[-1, 0, 1, 3] < -.04  # back from it, eased in
    assert np.allclose([heading(f, NAMES) for f in out], [heading(f, NAMES) for f in t])
    c.clearance = lambda f: 1.; assert c._step_back(t) is t
    c.clearance = lambda f: -1.; assert c._step_back(t) is t and c.events['turn_tight'] == 1


def test_make_way_ends_the_act_and_walks_off():
    c = Composer.__new__(Composer); c.events, c.n, c.state, left = {'act_end_step': None}, 7, 'idle', []
    c._leave = lambda boxes: left.append(boxes)
    c.make_way('boxes'); assert not left and 'made_way_step' not in c.events
    c.state = 'act'; c.make_way('boxes')
    assert left == ['boxes'] and c.events['made_way_step'] == c.events['act_end_step'] == 7
