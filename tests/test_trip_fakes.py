"""Stand-ins the harness tests share: a policy, a model, an environment with a person, and the simulation's renders."""
import json
import unittest
from unittest import mock

import numpy as np

from trip import methods as M
from trip import robocasa as R


class Policy:
    metadata = {'name': 'fake', 'replan_steps': 16}

    def __init__(self, base=(.6, 0., 0.), gripper=1.):
        self.base, self.gripper, self.asked = base, gripper, []

    def infer(self, request):
        self.asked.append(request['annotation.human.task_description'])
        rows = np.zeros((16, R.FLAT_DIM))
        rows[:, R.BASE], rows[:, R.GRIPPER], rows[:, R.MODE] = self.base, self.gripper, 1.
        return {'actions': rows}


def request(step, pose=(0., 0., 0.), first=None):
    x, y, yaw = pose
    r = {'annotation.human.task_description': 'Navigate to the fridge.',
         'state.base_position': np.array([x, y, .7]),
         'state.base_rotation': np.array([0., 0., np.sin(yaw / 2), np.cos(yaw / 2)]),
         'state.gripper_qpos': np.array([.03, -.03]),
         'meta': {'step': step, 'first': step == 0 if first is None else first}}
    for camera in R.CAMERAS.values():
        r[f'video.{camera}'] = np.zeros((8, 8, 3), np.uint8)
    return r


class Boxes:
    """The robot as points (its bodies' positions): clearance from the capsules to them."""

    def clearance(self, starts, ends, radii, positions, quats, cutoff=None):
        gaps = []
        for a, b, r in zip(starts, ends, radii):
            axis = b - a
            u = np.clip(((positions - a) @ axis) / (axis @ axis), 0., 1.)
            gaps.append(np.linalg.norm(positions - (a + u[:, None] * axis), axis=1).min() - r)
        return float(min(gaps)), 0., None


class Env:
    """What the harness reads of an environment: a person standing or walking along ``path(t) -> (x, y)``, 0.2 m round,
    and the robot's bodies."""
    horizon = 450

    def __init__(self, path, base=(0., 0., 0.), t=0.):
        self.path, self.base = path, base
        self.inner = type('Inner', (), {'cur_time': t, 'control_timestep': .05})()

    def person_capsules(self):
        x, y = self.path(self.inner.cur_time)
        return np.array([[x, y, .1]]), np.array([[x, y, 1.7]]), np.array([.2])

    def robot_bodies(self):
        return Boxes(), np.array([[*self.base[:2], .5]]), np.array([[0., 0., 0., 1.]])


def replies(script, bodies, usage=None):
    """A stand-in model: each request's reply the next of ``script`` -- a list of calls ({'tool', ...}), or a str for a
    reply of text only; finish once it runs out -- the requests kept in ``bodies``."""
    def model(body):
        bodies.append(body)
        n = len(bodies)
        if body.get('tool_choice') == 'none':
            return {'id': f'r{n}', 'usage': dict(usage or {}), 'output': [
                {'type': 'message', 'content': [{'type': 'output_text', 'text': 'summary: the drawer is half open'}]}]}
        reply = script.pop(0) if script else [{'tool': 'finish', 'status': 'stuck', 'reason': 'done'}]
        if isinstance(reply, str):
            output = [{'type': 'message', 'content': [{'type': 'output_text', 'text': reply}]}]
        else:
            output = [{'type': 'function_call', 'call_id': f'c{n}_{i}', 'name': c['tool'],
                       'arguments': json.dumps({k: v for k, v in c.items() if k != 'tool'})}
                      for i, c in enumerate(reply)]
        return {'id': f'r{n}', 'usage': dict(usage or {}), 'output': output}
    return model


def outputs(body):
    """The outputs of the calls a request brings, each its first line (the tool's result) parsed."""
    return [json.loads(i['output'].split('\n')[0]) for i in body['input'] if i.get('type') == 'function_call_output']


class Simulated(unittest.TestCase):
    """A test case whose simulation is stood in for: the gripper at (0.5, 0, 1), everything 1 m deep, grey human
    cameras, no pixel the robot's own."""
    method = M.Agentic

    def setUp(self):
        fakes = {'base_model': lambda env: R.BaseModel(),
                 'gripper_world': lambda env: np.array([.5, 0., 1.]),
                 'camera_points': lambda env, camera, pixels, size: [np.array([.6, .1, .9])] * len(pixels),
                 'camera_depth': lambda env, camera, size: np.ones((size, size)),
                 'render_free': lambda env, eye, target, size, fovy: (np.full((size, size, 3), 128, np.uint8), np.ones((size, size)), 100.),
                 'robot_geoms': lambda env: np.array([True]),
                 'camera_robot': lambda env, camera, size, robot: np.zeros((size, size), bool),
                 'free_robot': lambda env, eye, target, size, fovy, robot: np.zeros((size, size), bool)}
        self.patches = [mock.patch.object(R, name, fake) for name, fake in fakes.items()]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def agent(self, transport, path=lambda t: (3., 0.), **settings):
        config = self.method()
        for k, v in settings.items():
            setattr(config, k, v)
        agent = config.wrap(Policy(), transport=transport)
        agent.bind(Env(path))
        return agent

    def run_through(self, agent, steps):
        """Replies until an end or ``steps`` control steps, as an episode loop asks: whenever its plan is empty."""
        out, step = [], 0
        while step < steps:
            agent.env.inner.cur_time = step * R.DT
            reply = agent.infer(request(step))
            if reply.get('end'):
                out.append(('end', reply['end']))
                break
            out.append((step, reply['actions']))
            step += len(reply['actions'])
        return out
