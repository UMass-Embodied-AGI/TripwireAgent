import unittest

import numpy as np

from robohd.scene import doors

NAMES = ['pelvis', 'right_shoulder', 'right_elbow', 'right_wrist', 'right_middle1']
PARENTS = np.array([-1, 0, 1, 2, 3])


def arm(palm):
    """A right arm reaching from a shoulder at (0, -0.6, 1.4) so the palm centre sits at ``palm``."""
    f = np.tile(np.eye(4), (len(NAMES), 1, 1))
    shoulder = np.array([0., -.6, 1.4]); palm = np.asarray(palm, float)
    reach = palm - shoulder
    f[1, :3, 3] = shoulder
    f[2, :3, 3] = shoulder + reach * .45 + [0, 0, -.05]
    f[3, :3, 3] = palm - reach / np.linalg.norm(reach) * .04
    f[4, :3, 3] = palm + reach / np.linalg.norm(reach) * .04
    return f


class FixtureDoorTests(unittest.TestCase):
    def door(self):
        # Vertical hinge at the origin; handle 0.4 m along +X; opens counterclockwise up to 90 deg.
        return {'spec': {'joint': 'j', 'hand': 'right', 'contact_s': [[0., 1.], [2., 3., 'close']]},
                'range': np.array([0., 1.57]), 'closed': 0., 'anchor': np.zeros(3),
                'axis': np.array([0., 0., 1.]), 'handle': np.array([.4, 0., 1.2])}

    def test_hand_angle_is_signed_around_the_hinge(self):
        door = self.door()
        self.assertAlmostEqual(doors.hand_angle(door, [0., .5, 1.]), np.pi / 2)
        self.assertAlmostEqual(doors.hand_angle(door, [0., -.5, 1.]), -np.pi / 2)
        np.testing.assert_allclose(doors.handle_point(door, np.pi / 2), [0., .4, 1.2], atol=1e-12)

    def test_door_follows_hand_holds_between_contacts_then_closes(self):
        door = self.door()
        times = np.arange(0, 4, .05)
        # Open to 60 deg during the first contact, wander off, then push back to 5 deg.
        def palm_at(t):
            if t <= 1: a = np.radians(60) * t
            elif t < 2: return [-.2, .1, 1.]
            elif t <= 3: a = np.radians(60) - np.radians(55) * (t - 2)
            else: return [-.2, .1, 1.]
            return [.4 * np.cos(a), .4 * np.sin(a), 1.2]
        frames = np.stack([arm(palm_at(t)) for t in times])
        out, angles, report = doors.plan([door], frames, NAMES, PARENTS, times)
        held = angles[(times > 1.4) & (times < 1.6), 0]
        np.testing.assert_allclose(held, np.radians(60), atol=1e-6)
        self.assertLess(abs(angles[np.argmin(abs(times - 3.)), 0]), np.radians(2))  # the close gain shuts it
        self.assertEqual(angles[-1, 0], 0.)
        self.assertLess(report[0]['max_palm_handle_gap_m'], .01)
        # Outside the eased windows the arm is the clip's own.
        np.testing.assert_allclose(out[times == 1.5], frames[times == 1.5])

    def test_from_recorded_follows_the_robots_door_until_the_person_closes_it(self):
        door = self.door(); door['spec'] = {'joint': 'j', 'hand': 'right', 'contact_s': [[3., 4., 'close']], 'from_recorded': True}
        times = np.arange(0, 5, .05)
        recorded = np.clip(times - 1., 0., 1.)[:, None] * 1.4  # the robot swings it open over 1-2 s and leaves it
        def palm_at(t):  # the person's hand pushes the handle round from 80 to 0 deg during 3-4 s
            a = np.radians(80) * (1 - np.clip(t - 3, 0, 1))
            return [.4 * np.cos(a), .4 * np.sin(a), 1.2] if 2.7 <= t <= 4.3 else [-.3, -.2, 1.]
        frames = np.stack([arm(palm_at(t)) for t in times])
        _, angles, _ = doors.plan([door], frames, NAMES, PARENTS, times, recorded)
        before = (times > .2) & (times < 2.8)
        np.testing.assert_allclose(angles[before, 0], recorded[before, 0], atol=.03)
        self.assertEqual(angles[-1, 0], 0.)
        # Without the opt-in (or without recorded angles) the door stays shut until the person opens it.
        door['spec']['from_recorded'] = False
        _, angles, _ = doors.plan([door], frames, NAMES, PARENTS, times, recorded)
        self.assertEqual(np.abs(angles[before, 0]).max(), 0.)

    def test_open_window_swings_the_door_fully_open(self):
        door = self.door(); door['spec']['contact_s'] = [[0., 1., 'open']]
        times = np.arange(0, 1.5, .05)
        frames = np.stack([arm([.4 * np.cos(a), .4 * np.sin(a), 1.2]) for a in np.radians(50) * np.clip(times, 0, 1)])
        _, angles, _ = doors.plan([door], frames, NAMES, PARENTS, times)
        self.assertAlmostEqual(angles[-1, 0], 1.57, places=6)
        door['spec']['max_deg'] = 40
        _, angles, _ = doors.plan([door], frames, NAMES, PARENTS, times)
        self.assertAlmostEqual(angles[-1, 0], np.radians(40), places=6)

    def test_release_deg_lets_go_short_of_shut_then_the_door_coasts_shut(self):
        door = self.door(); door['spec'] = {'joint': 'j', 'hand': 'right', 'contact_s': [[1., 2., 'close']], 'from_recorded': True,
                                            'release_deg': 30, 'coast_s': .5}
        times = np.arange(0, 3.5, .05)
        recorded = np.full((len(times), 1), np.radians(80))  # open from the start
        def palm_at(t):  # the hand pushes the handle from 80 to 50 deg over 1-2 s, then drops away
            a = np.radians(80) - np.radians(30) * np.clip(t - 1, 0, 1)
            return [.4 * np.cos(a), .4 * np.sin(a), 1.2] if t <= 2 else [-.3, -.2, 1.]
        frames = np.stack([arm(palm_at(t)) for t in times])
        _, angles, _ = doors.plan([door], frames, NAMES, PARENTS, times, recorded)
        at = lambda t: angles[np.argmin(abs(times - t)), 0]
        self.assertAlmostEqual(at(.5), np.radians(80), places=6)
        self.assertAlmostEqual(at(2.), np.radians(30), delta=np.radians(2))  # let go 30 deg short of shut
        self.assertTrue(0 < at(2.25) < np.radians(30))  # still swinging
        self.assertEqual(at(3.), 0.)
        # Without the opt-in the window shuts the door itself.
        del door['spec']['release_deg']
        _, angles, _ = doors.plan([door], frames, NAMES, PARENTS, times, recorded)
        self.assertLess(abs(angles[np.argmin(abs(times - 2.)), 0]), np.radians(2))


class FixtureDoorSetupTests(unittest.TestCase):
    def test_setup_reads_hinge_handle_and_bar_extent(self):
        import mujoco
        xml = '''<mujoco><compiler inertiagrouprange="0 0"/><worldbody><body name="door" pos="1 0 0">
          <joint name="hinge" type="hinge" axis="0 0 1" range="0 1.57"/>
          <geom name="panel" type="box" pos="-.2 0 1" size=".2 .01 .5" mass="1"/>
          <geom name="door_handle" type="box" pos="-.38 -.03 1" size=".01 .01 .3"/></body></worldbody></mujoco>'''
        model = mujoco.MjModel.from_xml_string(xml); data = mujoco.MjData(model); mujoco.mj_forward(model, data)
        door, = doors.setup(model, data, [{'joint': 'hinge', 'handle': 'door_handle', 'hand': 'right', 'contact_s': []}])
        np.testing.assert_allclose(door['anchor'], [1, 0, 0]); np.testing.assert_allclose(door['handle'], [.62, -.03, 1])
        np.testing.assert_allclose(door['bar'], (-.3, .3), atol=1e-9)
        self.assertEqual(set(door['geoms']), {0, 1})


class ClosedQposTests(unittest.TestCase):
    def test_setup_uses_the_shut_handle_for_a_door_open_at_the_start(self):
        try:
            import mujoco
        except ImportError:
            self.skipTest('mujoco')
        xml = """<mujoco><worldbody><body name="door"><joint name="hinge" type="hinge" axis="0 0 1" range="-1.6 0"/>
        <geom name="panel" type="box" size=".2 .01 .2" pos=".2 0 1"/><geom name="handle_bar" type="box" size=".01 .01 .05" pos=".38 .03 1"/>
        </body></worldbody></mujoco>"""
        model = mujoco.MjModel.from_xml_string(xml); data = mujoco.MjData(model)
        data.qpos[0] = -np.pi / 2; mujoco.mj_forward(model, data)
        door, = doors.setup(model, data, [{'joint': 'hinge', 'handle': 'handle_bar', 'hand': 'right', 'contact_s': [], 'closed_qpos': 0.}])
        self.assertEqual(door['closed'], 0.)
        np.testing.assert_allclose(door['handle'][:2], [.38, .03], atol=1e-6)
        opened, = doors.setup(model, data, [{'joint': 'hinge', 'handle': 'handle_bar', 'hand': 'right', 'contact_s': []}])
        self.assertAlmostEqual(opened['closed'], -np.pi / 2)


class DriveTimeTests(unittest.TestCase):
    def test_time_drive_turns_to_the_goal_whatever_the_hand_does(self):
        door = {'spec': {'joint': 'j', 'hand': 'right', 'contact_s': [[1., 2., 'open']], 'drive': 'time', 'max_deg': 90},
                'range': np.array([0., 3.14]), 'closed': 0., 'anchor': np.zeros(3),
                'axis': np.array([0., -1., 0.]), 'handle': np.array([0., -.02, 0.])}
        times = np.arange(0, 3, .05)
        frames = np.stack([np.tile(np.eye(4), (5, 1, 1)) for _ in times])  # the hand never moves
        frames[:, :, :3, 3] = [0., -.3, 0.]
        _, angles, _ = doors.plan([door], frames, ['pelvis', 'right_shoulder', 'right_elbow', 'right_wrist', 'right_middle1'],
                                          np.array([-1, 0, 1, 2, 3]), times)
        self.assertAlmostEqual(float(angles[0, 0]), 0.)
        self.assertAlmostEqual(float(angles[-1, 0]), np.pi / 2, places=2)


class ShowSiteTests(unittest.TestCase):
    def test_turned_knob_lights_its_site_in_group_5_only_past_the_threshold(self):
        import mujoco
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body name="knob"><joint name="knob_joint" type="hinge" axis="0 1 0"/>'
            '<geom name="knob_g" type="cylinder" size=".02 .01"/></body>'
            '<site name="flame" type="cylinder" size=".04 .01" rgba=".3 .4 1 .5"/></worldbody></mujoco>')
        data = mujoco.MjData(model)
        door = {'spec': {'joint': 'knob_joint', 'show_site': 'flame'}, 'qpos': 0, 'closed': 0.}
        doors.apply(model, data, [door], [np.radians(10)])
        self.assertEqual(int(model.site_group[0]), 5)
        self.assertEqual(float(model.site_rgba[0, 3]), 0.)
        doors.apply(model, data, [door], [-np.radians(90)])
        self.assertAlmostEqual(float(model.site_rgba[0, 3]), .5)
        self.assertAlmostEqual(float(data.qpos[0]), -np.pi / 2)


class RejoinRecordedTests(unittest.TestCase):
    def door(self, **extra):
        return {'spec': {'joint': 'j', 'hand': 'right', 'contact_s': [[1., 2., 'open']], 'from_recorded': True, **extra},
                'range': np.array([0., 1.57]), 'closed': 0., 'anchor': np.zeros(3),
                'axis': np.array([0., 0., 1.]), 'handle': np.array([.4, 0., 1.2])}

    def test_door_opened_for_the_robot_holds_until_the_recording_catches_up(self):
        times = np.arange(0, 8, .05)
        recorded = (np.clip((times - 4.) / 2., 0., 1.) * 1.57)[:, None]  # the robot's own opening over 4-6 s
        def palm_at(t):  # the person swings it fully open during 1-2 s, then lets go
            a = np.radians(90) * np.clip(t - 1, 0, 1)
            return [.4 * np.cos(a), .4 * np.sin(a), 1.2] if .7 <= t <= 2.3 else [-.3, -.2, 1.]
        frames = np.stack([arm(palm_at(t)) for t in times])
        door = self.door(rejoin_recorded=True)
        _, angles, _ = doors.plan([door], frames, NAMES, PARENTS, times, recorded)
        held = (times > 2.3) & (times < 5.5)
        np.testing.assert_allclose(angles[held, 0], 1.57, atol=1e-6)  # open before the robot gets there
        np.testing.assert_allclose(angles[times > 6.2, 0], recorded[times > 6.2, 0], atol=1e-6)
        # A recording that later shuts the door again is followed once rejoined.
        recorded2 = recorded.copy(); recorded2[times > 7, 0] = 0.
        _, angles2, _ = doors.plan([door], frames, NAMES, PARENTS, times, recorded2)
        self.assertEqual(angles2[-1, 0], 0.)
        # Without the opt-in the person's door simply stays where she left it.
        _, angles3, _ = doors.plan([self.door()], frames, NAMES, PARENTS, times, recorded2)
        np.testing.assert_allclose(angles3[times > 2.3, 0], 1.57, atol=1e-6)


class PushButtonTests(unittest.TestCase):
    XML = ('<mujoco><worldbody><body name="machine"><geom name="body_g" type="box" size=".1 .1 .1"/>'
           '<body name="button"><joint name="button_joint" type="slide" axis="1 0 0" range="0 .0025"/>'
           '<geom name="button_g" type="cylinder" pos=".1 0 .05" size=".01 .002"/></body></body>'
           '<site name="stream" type="cylinder" pos=".12 0 -.05" size=".0015 .08" rgba=".8 .5 .25 1"/></worldbody></mujoco>')

    def test_slide_button_is_set_up_only_with_time_drive_and_springs_back(self):
        import mujoco
        model = mujoco.MjModel.from_xml_string(self.XML); data = mujoco.MjData(model); mujoco.mj_forward(model, data)
        spec = {'joint': 'button_joint', 'handle': 'button_g', 'hand': 'right', 'contact_s': [[1., 1.4, 'open']]}
        with self.assertRaises(ValueError):
            doors.setup(model, data, [spec])
        door, = doors.setup(model, data, [dict(spec, drive='time', attach_hand=False)])
        times = np.arange(0, 3, .05)
        frames = np.stack([np.tile(np.eye(4), (5, 1, 1)) for _ in times])
        _, angles, _ = doors.plan([door], frames, NAMES, PARENTS, times)
        self.assertGreater(float(angles[:, 0].max()), .002)  # pressed (to the end of its range)
        self.assertLessEqual(float(angles[:, 0].max()), .0025 + 1e-9)
        self.assertEqual(float(angles[-1, 0]), 0.)  # released


class DrawerTests(unittest.TestCase):
    XML = ('<mujoco><worldbody><body name="fridge"><geom name="box_g" type="box" pos=".5 0 .5" size=".3 .3 .5"/>'
           '<body name="drawer"><joint name="drawer_joint" type="slide" axis="-1 0 0" range="0 .4"/>'
           '<geom name="drawer_front" type="box" pos=".2 0 .8" size=".01 .2 .1"/></body></body></worldbody></mujoco>')

    def test_drawer_handle_slides_and_closes_from_recorded(self):
        import mujoco
        model = mujoco.MjModel.from_xml_string(self.XML); data = mujoco.MjData(model)
        data.qpos[0] = .3; mujoco.mj_forward(model, data)  # open 30 cm at the first state
        spec = {'joint': 'drawer_joint', 'handle': 'drawer_front', 'hand': 'right', 'contact_s': [[1., 2., 'close']],
                'drive': 'time', 'drawer': True, 'closed_qpos': 0., 'from_recorded': True}
        door, = doors.setup(model, data, [spec])
        np.testing.assert_allclose(door['handle'], [.2, 0., .8], atol=1e-9)  # the shut front, not the open one
        self.assertEqual(door['bar'], (0., 0.))
        np.testing.assert_allclose(doors.handle_point(door, .3), [-.1, 0., .8], atol=1e-9)
        self.assertAlmostEqual(doors.hand_angle(door, [-.1, .05, .7]), .3)
        times = np.arange(0, 3, .05)
        frames = np.stack([arm([-.1, 0., .8]) for _ in times])
        recorded = np.full((len(times), 1), .3)
        out, angles, report = doors.plan([door], frames, NAMES, PARENTS, times, recorded)
        self.assertAlmostEqual(float(angles[0, 0]), .3)  # open as recorded until she pushes it
        self.assertEqual(float(angles[-1, 0]), 0.)  # shut
        k = int(np.argmin(np.abs(times - 1.5)))
        np.testing.assert_allclose(doors.palm(out[k], NAMES, 'right'), doors.handle_point(door, angles[k, 0]), atol=.03)

    def test_hinge_and_button_unchanged_without_drawer(self):
        import mujoco
        model = mujoco.MjModel.from_xml_string(self.XML); data = mujoco.MjData(model); mujoco.mj_forward(model, data)
        door, = doors.setup(model, data, [{'joint': 'drawer_joint', 'handle': 'drawer_front', 'hand': 'right',
                                                   'contact_s': [], 'drive': 'time'}])
        self.assertNotIn('drawer', door)
