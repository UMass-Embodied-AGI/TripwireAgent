"""The policy protocol: action chunks, the observation window, and the websocket round trip with policies.serve."""
import socket
import threading
import time
import unittest

import numpy as np

from policies import serve as S
from robohd import policy_client as P


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


class Chunks(unittest.TestCase):
    def test_flat_chunk_splits_in_robocasa_order(self):
        steps = P.chunk_steps(np.arange(2 * 12, dtype=np.float32).reshape(2, 12))
        self.assertEqual(len(steps), 2)
        self.assertEqual(steps[1]['action.end_effector_position'].tolist(), [12, 13, 14])
        self.assertEqual(steps[1]['action.end_effector_rotation'].tolist(), [15, 16, 17])
        self.assertEqual(steps[1]['action.gripper_close'].tolist(), [18])
        self.assertEqual(steps[1]['action.base_motion'].tolist(), [19, 20, 21, 22])
        self.assertEqual(steps[1]['action.control_mode'].tolist(), [23])

    def test_dict_chunk_matches_the_flat_one(self):
        flat = np.random.default_rng(0).uniform(-1, 1, (16, 12))
        as_dict, start = {}, 0
        for key, dim in P.FLAT_ORDER:
            as_dict[key] = flat[:, start:start + dim]
            start += dim
        as_dict['action.gripper_close'] = as_dict['action.gripper_close'][:, 0]   # (T,) is fine
        for a, b in zip(P.chunk_steps(flat), P.chunk_steps(as_dict)):
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])

    def test_a_single_action_is_a_chunk_of_one(self):
        self.assertEqual(len(P.chunk_steps(np.zeros(12))), 1)

    def test_malformed_chunks_are_refused(self):
        for bad in (np.zeros((4, 11)), np.full((4, 12), np.nan), {'action.end_effector_position': np.zeros((4, 3))}):
            with self.assertRaises(ValueError):
                P.chunk_steps(bad)

    def test_the_zero_policy_holds_still_one_step_at_a_time(self):
        policy = P.make_policy('zero')
        self.assertEqual(policy.metadata['replan_steps'], 1)
        self.assertEqual(policy.infer({})['actions'].tolist(), [[0.] * 12])


class History(unittest.TestCase):
    def frame(self, t):
        return {'video.robot0_eye_in_hand': np.full((2, 2, 3), t, np.uint8), 'state.gripper_qpos': np.array([t, -t], np.float32),
                'annotation.human.task_description': 'open the drawer'}

    def test_a_window_is_the_last_frames_an_interval_apart_oldest_first(self):
        h = P.ObsHistory({'length': 4, 'interval': 2})
        self.assertEqual(h.span, 6)
        for t in range(10):
            h.add(self.frame(t))
        w = h.window()
        self.assertEqual(sorted(w), ['state.gripper_qpos', 'video.robot0_eye_in_hand'])      # cameras and state, not the text
        self.assertEqual(w['state.gripper_qpos'][:, 0].tolist(), [3, 5, 7, 9])
        self.assertEqual(w['video.robot0_eye_in_hand'].shape, (4, 2, 2, 3))

    def test_a_young_episode_repeats_its_first_frame(self):
        h = P.ObsHistory({'length': 4, 'interval': 2})
        h.add(self.frame(0))
        self.assertEqual(h.window()['state.gripper_qpos'][:, 0].tolist(), [0, 0, 0, 0])
        for t in (1, 2, 3):
            h.add(self.frame(t))
        self.assertEqual(h.window()['state.gripper_qpos'][:, 0].tolist(), [0, 0, 1, 3])


class RoundTrip(unittest.TestCase):
    def serve(self, adapter, max_batch=16):
        port = free_port()
        threading.Thread(target=S.serve, args=(adapter, '127.0.0.1', port, max_batch), daemon=True).start()
        return f'ws://127.0.0.1:{port}'

    def test_a_request_reaches_the_server_and_its_chunk_comes_back(self):
        seen = {}

        class Echo:
            metadata = {'name': 'echo', 'replan_steps': 4}

            def infer(self, obs):
                seen.update(obs)
                return {'actions': {k: np.full((4, d), 0.5) for k, d in P.FLAT_ORDER}}

        policy = P.RemotePolicy(self.serve(Echo()), wait_s=30)
        self.assertEqual(policy.metadata, {'name': 'echo', 'replan_steps': 4})
        reply = policy.infer({'video.robot0_eye_in_hand': np.zeros((256, 256, 3), np.uint8),
                              'state.gripper_qpos': np.array([0.01, -0.01], np.float32),
                              'annotation.human.task_description': 'open the drawer',
                              'meta': {'task': 'OpenDrawer', 'episode': 3, 'step': 0, 'first': True}})
        self.assertEqual(seen['annotation.human.task_description'], 'open the drawer')
        self.assertEqual(seen['video.robot0_eye_in_hand'].dtype, np.uint8)
        self.assertEqual(seen['meta']['episode'], 3)
        self.assertIsInstance(seen['meta']['conn'], int)             # the handler's mark of which worker asks
        self.assertIn('infer_ms', reply['server_timing'])
        self.assertEqual(len(P.chunk_steps(reply['actions'])), 4)

    def test_concurrent_requests_are_batched_and_answered_each_their_own(self):
        sizes = []

        class Slow:
            metadata = {'name': 'slow'}

            def infer(self, obs):
                return self.infer_batch([obs])[0]

            def infer_batch(self, observations):
                sizes.append(len(observations))
                time.sleep(0.05)             # a model long enough for requests to queue up
                return [{'actions': np.full((2, 12), o['meta']['episode'], np.float32)} for o in observations]

        uri = self.serve(Slow(), 8)
        policies = [P.RemotePolicy(uri, wait_s=30) for _ in range(6)]
        got = {}

        def ask(k):
            for step in range(5):
                reply = policies[k].infer({'meta': {'episode': 100 * k + step}})
                got[(k, step)] = float(reply['actions'][0, 0])

        threads = [threading.Thread(target=ask, args=(k,)) for k in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(got, {(k, s): 100. * k + s for k in range(6) for s in range(5)})
        self.assertGreater(max(sizes), 1)
        self.assertLessEqual(max(sizes), 8)

    def test_a_server_error_surfaces_as_its_traceback(self):
        class Broken:
            metadata = {}

            def infer(self, obs):
                raise KeyError('video.robot0_agentview_left')

        policy = P.RemotePolicy(self.serve(Broken()), wait_s=30)
        with self.assertRaisesRegex(RuntimeError, 'agentview_left'):
            policy.infer({'x': np.zeros(1)})

    def test_the_zero_server_sends_sixteen_step_chunks(self):
        policy = P.RemotePolicy(self.serve(S.ZeroAdapter()), wait_s=30)
        self.assertEqual(policy.metadata['replan_steps'], 16)
        self.assertEqual(len(P.chunk_steps(policy.infer({'meta': {'step': 0}})['actions'])), 16)


if __name__ == '__main__':
    unittest.main()
