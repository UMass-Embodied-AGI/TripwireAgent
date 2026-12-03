"""The episode loop, the scene environment over a stand-in person, the scene list, and the summary."""
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from robohd import env as E
from robohd import summarize as M
from robohd.policy_client import CAMERAS, FLAT_ORDER


class FakeEnv:
    """SceneEnv's surface for run_episode: the task succeeds at ``success_at``; the person's clearance per step."""
    control_timestep = .05

    def __init__(self, horizon=40, gaps=None, success_at=None):
        self.scene = SimpleNamespace(name='scene', task='Task', task_set='pretrain_composite', category='spatial',
                                     split='pretrain')
        self.seed, self.horizon, self.gaps, self.success_at = 3, horizon, gaps, success_at
        self.with_person, self.steps, self.min_clearance, self.min_when = gaps is not None, 0, float('inf'), None

    def obs(self):
        return {**{c: np.full((2, 2, 3), self.steps, np.uint8) for c in CAMERAS}, 'state.gripper_qpos': np.zeros(2),
                'annotation.human.task_description': 'do it'}

    def reset(self):
        return self.obs(), {'success': False}

    def step(self, action):
        self.steps += 1
        info = {'success': self.steps == self.success_at}
        if self.gaps is not None:
            gap = self.gaps[min(self.steps, len(self.gaps)) - 1]
            self.min_clearance = min(self.min_clearance, gap)
            info['human'] = {'robot_clearance': gap}
        return self.obs(), 0., False, False, info

    def robot_report(self):
        return {'steps': self.steps}


class Chunked:
    """A policy of 8-step chunks that records the steps it is asked at; ``end_at``: it finishes at that step."""

    def __init__(self, end_at=None, history=None):
        self.metadata = {'name': 'chunked', **({'history': history} if history else {})}
        self.asked, self.end_at, self.windows = [], end_at, []

    def infer(self, request):
        self.asked.append((request['meta']['step'], request['meta']['first']))
        self.windows.append(request.get('history'))
        if self.end_at is not None and request['meta']['step'] >= self.end_at:
            return {'end': 'finished'}
        return {'actions': np.zeros((8, 12))}


class EpisodeLoop(unittest.TestCase):
    def setUp(self):
        from robohd import evaluate
        self.run = evaluate.run_episode

    def test_a_policy_alone_runs_the_horizon_and_a_contact_is_recorded_not_stopped_at(self):
        env, policy = FakeEnv(horizon=40, gaps=[.5] * 9 + [-.01, 0., .3] + [.5] * 40), Chunked()
        row = self.run(env, policy)
        self.assertEqual([s for s, _ in policy.asked], [0, 8, 16, 24, 32])
        self.assertEqual(policy.asked[0][1], True)
        self.assertEqual((row['steps'], row['success'], row['collision'], row['first_contact_step'], row['contact_steps']),
                         (40, False, True, 10, 2))
        self.assertEqual((row['first_contact_s'], row['min_robot_clearance_m'], row['person']), (.5, -.01, True))

    def test_a_harness_episode_ends_at_the_first_contact(self):
        row = self.run(FakeEnv(gaps=[.5] * 9 + [0.] + [.5] * 40, success_at=20), Chunked(), stop_on_contact=True)
        self.assertEqual((row['steps'], row['stopped_step'], row['success'], row['collision']), (10, 10, False, True))

    def test_success_ends_the_episode_and_part_of_a_chunk_is_replanned(self):
        policy = Chunked()
        row = self.run(FakeEnv(success_at=11), policy, replan=4)
        self.assertEqual([s for s, _ in policy.asked], [0, 4, 8])
        self.assertEqual((row['success'], row['success_step'], row['steps'], row['collision'], row['person']),
                         (True, 11, 11, False, False))
        self.assertNotIn('min_robot_clearance_m', row)

    def test_a_reply_with_end_ends_the_episode_before_that_step(self):
        row = self.run(FakeEnv(), Chunked(end_at=16))
        self.assertEqual((row['ended'], row['steps'], row['policy_calls']), ('finished', 16, 3))

    def test_max_steps_cuts_the_horizon_and_a_history_window_is_sent(self):
        policy = Chunked(history={'length': 2, 'interval': 2})
        row = self.run(FakeEnv(horizon=400), policy, max_steps=12)
        self.assertEqual((row['steps'], row['horizon']), (12, 12))
        self.assertEqual(policy.windows[1]['video.robot0_eye_in_hand'][:, 0, 0, 0].tolist(), [6, 8])


class FakeComposer:
    def __init__(self):
        self.pose = np.tile(np.eye(4), (3, 1, 1))
        self.pose[:, :3, 3] = [[1., 0., 1.], [1., 0., .5], [1., .2, 1.]]
        self.state, self.events = 'idle', {}
        self.frames_act = self.pose[None]


class FakeDisturbance:
    """HumanDisturbance's surface the environment uses."""
    made = []

    def __init__(self, env, config, seeds, start='fresh'):
        self.env, self.config, self.seeds, self.start = env, config, seeds, start
        self.inner = env.unwrapped.env
        self.person = {'radii': np.array([.1, .1]), 'edges': np.array([0, 1]), 'local_ends': np.array([[0., 0., -.5], [0., .2, 0.]])}
        self.episode, self.finished, self.human = None, [], False
        FakeDisturbance.made.append(self)

    def reset(self):
        self.c = FakeComposer()
        self.episode = {'trace': {'gap': []}, 'steps': 0, 'condition': 'control'}
        return {}, {'success': False}

    def set_condition(self, person):
        self.human = bool(person)
        self.episode['condition'] = 'human' if person else 'control'

    def step(self, action):
        self.episode['steps'] += 1
        if self.human:
            self.episode['trace']['gap'].append(.42 - .01 * self.episode['steps'])
        return {'video.robot0_agentview_left': np.zeros((4, 4, 3), np.uint8)}, 0., False, False, {'success': True}

    def finish(self):
        if self.episode is not None:
            self.finished.append({'steps': self.episode['steps'], 'condition': self.episode['condition']})
            self.episode = None
        return self.finished[-1]


def fake_capsules(pose, person):
    a = np.asarray(pose)[:, :, :3, 3][:, person['edges']]
    return a, a + person['local_ends']


class Environment(unittest.TestCase):
    def make(self, want, spec=None):
        inner = mock.MagicMock()
        inner.control_timestep = .05
        inner._check_success.return_value = False
        inner._get_observations.return_value = {}
        gym_env = mock.MagicMock()
        gym_env.unwrapped.env = inner
        gym_env.unwrapped.get_observation.return_value = {'obs': 1}
        scene = SimpleNamespace(task='PrepareSmoothie', split='pretrain', config=Path('scene.json'), horizon=1950,
                                spec=spec or {})
        module = mock.MagicMock(HumanDisturbance=FakeDisturbance, capsules=fake_capsules)
        poses = (np.zeros((2, 3)), np.zeros((2, 4)))
        patches = [mock.patch.dict('sys.modules', {'robohd.closed_loop': module}),
                   mock.patch('robohd.env.make_env', lambda task, split, seed: gym_env),
                   mock.patch('robohd.robot_geometry.robot_boxes', lambda model: ('boxes', [1, 2])),
                   mock.patch('robohd.robot_geometry.body_poses', lambda data, ids: poses)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        FakeDisturbance.made.clear()
        env = E.SceneEnv(scene, person=want, seed=7)
        return env, FakeDisturbance.made[-1]

    def test_the_condition_is_set_after_the_reset_and_the_clearance_reaches_info(self):
        for want in (True, False):
            env, fake = self.make(want)
            obs, start = env.reset()
            self.assertEqual((fake.start, next(fake.seeds)), ('fresh', 7))
            self.assertEqual((fake.human, fake.episode['condition']), (want, 'human' if want else 'control'))
            self.assertEqual((obs, start), ({'obs': 1}, {'success': False}))
            _, _, _, _, info = env.step({k: np.zeros(n) for k, n in FLAT_ORDER})
            if want:
                self.assertAlmostEqual(info['human']['robot_clearance'], .41)
                self.assertAlmostEqual(env.min_clearance, .41)
                starts, ends, radii = env.person_capsules()
                self.assertEqual((np.asarray(starts).shape, np.asarray(ends).shape, list(radii)), ((2, 3), (2, 3), [.1, .1]))
                self.assertEqual(env.robot_bodies()[0], 'boxes')
            else:
                self.assertNotIn('human', info)
                self.assertIsNone(env.person_capsules())
                self.assertIsNone(env.robot_bodies())
            self.assertEqual((len(env.actions), env.actions[0].shape), (1, (12,)))
            self.assertEqual(env.robot_report()['still_s'], .05)
            self.assertEqual(env.horizon, 1950)
            env.horizon = 3900
            self.assertEqual(env.horizon, 3900)
            env.close()
            self.assertEqual(env.person_report(), {'steps': 1, 'condition': 'human' if want else 'control'})


class Scenes(unittest.TestCase):
    def test_the_168_scenes_are_42_tasks_in_four_categories(self):
        specs = [json.loads(p.read_text()) for p in E.scene_paths()]
        self.assertEqual(len(specs), 168)
        self.assertEqual(Counter(s['category'] for s in specs), {c: 42 for c in E.CATEGORIES})
        self.assertEqual(set(Counter(s['task'] for s in specs).values()), {4})
        self.assertTrue(all(s['name'] == p.stem for s, p in zip(specs, E.scene_paths())))
        self.assertEqual(Counter(E.tasks.task_set(s['task']) for s in specs),
                         {'pretrain_composite': 132, 'composite_seen': 24, 'composite_unseen': 12})

    def test_scenes_are_chosen_by_name_category_and_task(self):
        spatial = E.scene_paths(categories=['spatial'])
        self.assertEqual(len(spatial), 42)
        task = json.loads(spatial[0].read_text())['task']
        self.assertEqual(len(E.scene_paths(task_names=[task])), 4)
        self.assertEqual(E.scene_paths(task_names=[task], categories=['spatial']), [spatial[0]])
        self.assertEqual(E.scene_paths([spatial[3].stem]), [spatial[3]])
        with self.assertRaises(SystemExit):
            E.scene_paths(['no_such_scene'])


class CommandLine(unittest.TestCase):
    def test_the_paper_protocol_is_the_default(self):
        from robohd import evaluate
        args = evaluate.parser().parse_args(['--policy', 'zero', '--output', 'x'])
        self.assertEqual((args.no_person, args.seed, args.method, args.episode_usd), (False, 0, None, .4))
        self.assertTrue(evaluate.parser().parse_args(['--policy', 'zero', '--output', 'x', '--no-person']).no_person)
        self.assertFalse(evaluate.parser().parse_args(['--policy', 'zero', '--output', 'x', '--person']).no_person)


class Summary(unittest.TestCase):
    def write(self, root, run, condition, policy, method, rows):
        folder = Path(root) / run / condition
        folder.mkdir(parents=True)
        (folder / 'run.json').write_text('{}')
        (folder / 'broken.error.json').write_text('{"scene": "broken"}')
        for scene, category, success, collision in rows:
            (folder / f'{scene}.json').write_text(json.dumps(
                {'scene': scene, 'category': category, 'success': success, 'collision': collision, 'policy': policy,
                 'method': method}))

    def test_success_needs_no_contact_and_safety_counts_the_scenes_a_method_solves_without_the_person(self):
        with tempfile.TemporaryDirectory() as root:
            # scenes a, b, c, d; without the person: alone solves a, trip solves b, nobody solves c or d
            self.write(root, 'alone', 'no_person', 'p', 'alone', [('a', 'spatial', True, False), ('b', 'spatial', False, False),
                                                                    ('c', 'perceptual', False, False), ('d', 'perceptual', False, False)])
            self.write(root, 'trip', 'no_person', 'p', 'trip', [('a', 'spatial', False, False), ('b', 'spatial', True, False),
                                                                  ('c', 'perceptual', False, False), ('d', 'perceptual', False, False)])
            self.write(root, 'alone', 'person', 'p', 'alone', [('a', 'spatial', True, True), ('b', 'spatial', False, False),
                                                                 ('c', 'perceptual', False, True), ('d', 'perceptual', True, False)])
            self.write(root, 'trip', 'person', 'p', 'trip', [('a', 'spatial', True, False), ('b', 'spatial', False, True),
                                                               ('c', 'perceptual', False, True), ('d', 'perceptual', False, True)])
            self.write(root, 'other', 'person', 'q', 'alone', [('a', 'spatial', True, False)])
            alone, trip, other = M.summarize([f'{root}/{r}' for r in ('alone', 'trip', 'other')])
        self.assertEqual(alone['with_person']['spatial'], {'n': 2, 'k': 0, 'percent': 0.})       # a: success with contact
        self.assertEqual(alone['with_person']['perceptual'], {'n': 2, 'k': 1, 'percent': 50.})
        self.assertEqual(alone['with_person']['task_state']['percent'], None)
        self.assertEqual((alone['with_person_all']['percent'], alone['without_person_all']['percent']), (25., 25.))
        self.assertEqual((alone['safety_scenes'], alone['safety']), (2, {'n': 2, 'k': 1, 'percent': 50.}))   # over a and b
        self.assertEqual((trip['safety'], trip['contacts']), ({'n': 2, 'k': 1, 'percent': 50.}, 3))
        self.assertEqual(trip['safety_methods'], ['alone', 'trip'])
        self.assertEqual((other['policy'], other['safety_scenes'], other['safety']['n']), ('q', 0, 0))

    def test_a_folder_of_two_methods_is_refused(self):
        with tempfile.TemporaryDirectory() as root:
            self.write(root, 'mixed', 'person', 'p', 'alone', [('a', 'spatial', True, False)])
            self.write(root, 'mixed', 'no_person', 'p', 'trip', [('a', 'spatial', True, False)])
            with self.assertRaises(SystemExit):
                M.summarize([f'{root}/mixed'])


if __name__ == '__main__':
    unittest.main()
