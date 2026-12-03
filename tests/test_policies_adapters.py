"""The policy adapters' own arithmetic, over stand-ins for the models."""
import unittest

import numpy as np

from policies import serve as S
from robohd.policy_client import chunk_steps


def observation(conn=0, first=True):
    obs = {f'video.{c}': np.zeros((4, 4, 3), np.uint8) for c in ('robot0_agentview_left', 'robot0_agentview_right',
                                                                   'robot0_eye_in_hand')}
    obs.update({'state.base_position': np.array([1., 2., 3.]), 'state.base_rotation': np.array([0., 0., 0., 1.]),
                'state.end_effector_position_relative': np.array([4., 5., 6.]),
                'state.end_effector_rotation_relative': np.array([0., 0., np.sin(.25), np.cos(.25)]),
                'state.gripper_qpos': np.array([.04, -.04]), 'annotation.human.task_description': 'open the drawer',
                'meta': {'conn': conn, 'first': first}})
    return obs


class Adapters(unittest.TestCase):
    def test_the_registry_has_the_paper_s_four_policies_and_zero(self):
        self.assertEqual(sorted(S.ADAPTERS), ['gr00t', 'patchwam', 'reki', 'xr1', 'zero'])

    def test_reki_keeps_one_register_memory_per_connection_and_replies_in_flat_order(self):
        seen = []

        class Model:
            _register_cache = None

        class Policy:
            policy = Model()

            def predict(self, images, state, task):
                if self.policy._register_cache is None:
                    self.policy._register_cache = {'calls': 0}          # the model's lazily made cache
                self.policy._register_cache['calls'] += 1
                seen.append((sorted(images), state.copy(), task, self.policy._register_cache['calls']))
                self.wrist = int(images['camera_wrist_left'].max())
                return np.tile(np.arange(12, dtype=np.float32), (20, 1))

        adapter = S.RekiAdapter.__new__(S.RekiAdapter)
        adapter.np, adapter.policy, adapter.caches = np, Policy(), {}
        adapter.cameras = S.RekiAdapter.CAMERAS
        first = observation(1, True)
        first['video.robot0_eye_in_hand'][:] = 7
        reply = adapter.infer(first)
        self.assertEqual(seen[0][0], ['camera_side_1', 'camera_top', 'camera_wrist_left'])
        # REKI: base 0-3, mode 4, position 5-7, rotation 8-10, gripper 11 -> position, rotation, gripper, base, mode
        self.assertEqual(reply['actions'].shape, (20, 12))
        self.assertEqual(reply['actions'][0].tolist(), [5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4])
        steps = chunk_steps(reply['actions'])
        self.assertEqual(steps[0]['action.base_motion'].tolist(), [0, 1, 2, 3])
        self.assertEqual(steps[0]['action.control_mode'].tolist(), [4])
        self.assertEqual(adapter.policy.wrist, 7)                    # the wrist camera is RoboCasa's eye_in_hand
        state = seen[0][1]
        self.assertEqual(state.shape, (16,))
        np.testing.assert_allclose(state[:10], [1, 2, 3, 0, 0, 0, 1, 4, 5, 6])
        np.testing.assert_allclose(state[14:], [.04, -.04])
        adapter.infer(observation(2, True))
        adapter.infer(observation(1, False))
        adapter.infer(observation(2, False))
        adapter.infer(observation(1, False))
        self.assertEqual([calls for *_, calls in seen], [1, 1, 2, 2, 3])        # each connection its own memory
        adapter.infer(observation(1, True))                                      # a new episode on connection 1
        adapter.infer(observation(2, False))
        self.assertEqual([calls for *_, calls in seen][-2:], [1, 3])

    def test_xr1_state_is_end_effector_gripper_base_with_axis_angles(self):
        adapter = S.Xr1Adapter.__new__(S.Xr1Adapter)
        adapter.np, adapter.crop_ratio = np, .95
        o = observation()
        o['state.base_rotation'] = np.array([0., 0., -np.sin(.5), -np.cos(.5)])      # the same turn as (0, 0, sin, cos)
        state = adapter.state(o)
        self.assertEqual(state.shape, (14,))
        np.testing.assert_allclose(state, [4, 5, 6, 0, 0, .5, .04, -.04, 1, 2, 3, 0, 0, 1.], atol=1e-6)
        np.testing.assert_allclose(S.Xr1Adapter.axis_angle([0., 0., 0., 1.]), [0, 0, 0])
        image = np.zeros((256, 256, 3), np.uint8)
        image[:6] = 255                                    # a border the 0.95 crop cuts away
        cropped = np.asarray(adapter.crop(image))
        self.assertEqual(cropped.shape, (256, 256, 3))
        self.assertEqual(int(cropped[0].max()), 0)

    def test_patchwam_gets_the_16_number_state_and_its_chunk_splits_in_lerobot_order(self):
        seen = []

        class Policy:
            image_keys = ('robot0_agentview_left', 'robot0_agentview_right', 'robot0_eye_in_hand')

            def act(self, images, state, task):
                seen.append((sorted(images), state, task))
                return np.tile(np.arange(12, dtype=np.float32), (16, 1))

        adapter = S.PatchWamAdapter.__new__(S.PatchWamAdapter)
        adapter.np, adapter.policy = np, Policy()
        out = adapter.infer(observation())['actions']
        (keys, state, task), = seen
        self.assertEqual(keys, sorted(Policy.image_keys))
        self.assertEqual(task, 'open the drawer')
        np.testing.assert_allclose(state, [1, 2, 3, 0, 0, 0, 1, 4, 5, 6, 0, 0, np.sin(.25), np.cos(.25), .04, -.04], atol=1e-6)
        self.assertEqual({k: v.shape for k, v in out.items()},
                         {'action.base_motion': (16, 4), 'action.control_mode': (16, 1), 'action.end_effector_position': (16, 3),
                          'action.end_effector_rotation': (16, 3), 'action.gripper_close': (16, 1)})
        np.testing.assert_array_equal(out['action.gripper_close'][0], [11])
        self.assertEqual(chunk_steps(out)[0]['action.base_motion'].tolist(), [0, 1, 2, 3])


if __name__ == '__main__':
    unittest.main()
