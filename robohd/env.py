"""RoboHD scenes as gym-shaped environments.

A scene is a config ``robohd/scenes/<name>.json``: a RoboCasa365 composite task, one of four disturbance categories
and the person's activity. ``SceneEnv`` builds the task through RoboCasa's own gym entry point and puts the reactive
person in it (``robohd.closed_loop.HumanDisturbance``): she is driven every control step from what the robot does
-- idle, approach, wait, act, leave -- so the same scene reacts to any policy or harness.

The start is seeded: the first seed from ``seed`` on where the person fits in the kitchen. Without the person
(``person=False``) the start is the same one, she is hidden and only her controller runs.

Each step's ``info`` carries the task's ``success`` and, with the person, ``info['human']['robot_clearance']``: the
smallest distance (m) between her capsules and the robot's boxes; zero or less is contact.
"""
import functools
import itertools
import json
from pathlib import Path

import numpy as np

from robohd import tasks
from robohd.policy_client import CAMERAS, FLAT_ORDER

SCENES = Path(__file__).resolve().parent / 'scenes'
CATEGORIES = ('spatial', 'object_state', 'task_state', 'perceptual')
# A control step (1/20 s) in which no robot body moves farther than this is standing still.
STILL_M = .001
def scene_paths(names=None, categories=None, task_names=None, root=SCENES):
    """The scene configs, sorted by name, narrowed by scene name, category and task."""
    paths = {p.stem: p for p in sorted(Path(root).glob('*.json'))}
    unknown = sorted(set(names or ()) - set(paths))
    if unknown:
        raise SystemExit(f'no such scene: {", ".join(unknown)}')
    out = []
    for name, path in paths.items():
        spec = json.loads(path.read_text())
        if names and name not in names:
            continue
        if categories and spec.get('category') not in categories:
            continue
        if task_names and spec['task'] not in task_names:
            continue
        out.append(path)
    return out


class Scene:
    """A scene config: its task, category, RoboCasa split and the task's horizon in 20 Hz control steps."""

    def __init__(self, config):
        from robocasa.utils.dataset_registry_utils import get_task_horizon
        from robohd.closed_loop import env_split
        self.config = Path(config)
        self.spec = json.loads(self.config.read_text())
        self.name, self.task, self.category = self.spec.get('name', self.config.stem), self.spec['task'], self.spec['category']
        self.task_set, self.split = tasks.task_set(self.task), env_split(self.config)
        self.horizon = int(get_task_horizon(self.task))


def safe_render_contexts():
    """robosuite's MjRenderContext frees its MuJoCo context (framebuffers and textures, by their GL ids) in ``__del__``
    with whatever GL context is current. A hard reset makes a new sim and context while the old one, kept by a
    reference cycle, waits for the garbage collector; collected after the new context exists, it frees the new
    context's framebuffer, and every picture read from then on is noise. Here a context is freed with its own GL
    context current, and the newest context still alive is made current again after. Idempotent."""
    import weakref
    from robosuite.utils import binding_utils as B
    cls = B.MjRenderContext
    if getattr(cls, '_robohd_safe', False):
        return
    init, alive = cls.__init__, []

    def made(self, *args, **kwargs):
        init(self, *args, **kwargs)
        alive.append(weakref.ref(self))

    def freed(self):
        for free in (lambda: self.gl_ctx.make_current(), lambda: self.con.free(), lambda: self.gl_ctx.free()):
            try:
                free()
            except Exception:                         # noqa: BLE001  (a context already gone)
                pass
        alive[:] = [r for r in alive if r() is not None and r() is not self]
        for ref in reversed(alive):
            other = ref()
            if other is not None and getattr(other, 'gl_ctx', None) is not None:
                try:
                    other.gl_ctx.make_current()
                    break
                except Exception:                     # noqa: BLE001
                    continue

    cls.__init__, cls.__del__, cls._robohd_safe = made, freed, True


def make_env(task, split, seed):
    """The task as RoboCasa365 evaluates it: ``gym.make('robocasa/<task>')`` with 256 x 256 cameras."""
    import gymnasium as gym
    import robocasa.wrappers.gym_wrapper  # noqa: F401  (registers robocasa/<task>)
    safe_render_contexts()
    return gym.make(f'robocasa/{task}', split=split, seed=seed)


class CameraGate:
    """Render the robot cameras only for observations that are read. RoboCasa renders its three cameras on every
    control step, but a policy reads an observation only when it asks for a new chunk. Each camera observable's sensor
    is wrapped: while the gate is shut it hands back its last image. The observable's own bookkeeping is untouched, so
    an observation read with the gate open is rendered exactly as without the gate, and physics never depends on
    rendering."""

    def __init__(self, env):
        self.inner, self.open = env.unwrapped.env, True
        self.install()

    def install(self):
        """Wrap sensors not yet wrapped (call after a reset, which may rebuild them)."""
        for name, observable in self.inner._observables.items():
            if not name.endswith('_image') or getattr(observable._sensor, 'gated', False):
                continue
            sensor, last = observable._sensor, {}

            @functools.wraps(sensor)              # keeps the sensor's __modality__
            def gated(obs_cache, sensor=sensor, last=last):
                if self.open or 'image' not in last:
                    last['image'] = sensor(obs_cache)
                return last['image']
            gated.gated = True
            observable._sensor = gated


class SceneEnv:
    """One episode of a scene, with or without the person.

    What a harness reads: ``inner`` (the robosuite environment), ``scene``, ``horizon``,
    ``person_capsules()`` and ``robot_bodies()``. What the evaluation records: ``actions`` (every action taken),
    ``min_clearance`` / ``min_when``, ``robot_report()``, ``person_report()`` and, after ``film()``, ``frames``."""

    def __init__(self, scene, person=True, seed=0):
        from robohd.closed_loop import HumanDisturbance
        self.scene, self.with_person, self.seed = scene, bool(person), seed
        self.env = make_env(scene.task, scene.split, seed)
        self.disturbance = HumanDisturbance(self.env, scene.config, seeds=itertools.count(seed), start='fresh')
        self.inner = self.disturbance.inner
        self.filming, self.frames, self.steps, self.actions = None, [], 0, []
        self.horizon_steps, self.boxes, self.view = None, None, None
        self.min_clearance, self.min_when = float('inf'), None
        self.first_move, self.still_steps, self.robot_last = None, 0, None

    @property
    def unwrapped(self):
        return self.env.unwrapped

    @property
    def control_timestep(self):
        return self.inner.control_timestep

    @property
    def horizon(self):
        return self.horizon_steps or self.scene.horizon

    @horizon.setter
    def horizon(self, steps):
        self.horizon_steps = steps

    def reset(self, seed=None, options=None):
        """The scene's start, then the condition: the person shown at her start pose, or hidden."""
        from robohd import robot_geometry as G
        d = self.disturbance
        d.reset()
        d.set_condition(self.with_person)
        obs = self.env.unwrapped.get_observation(self.inner._get_observations(force_update=True))
        model, data = self.inner.sim.model._model, self.inner.sim.data._data
        self.boxes, self.box_ids = G.robot_boxes(model)
        self.robot_now = lambda: G.body_poses(data, self.box_ids)[0]
        self.min_clearance, self.min_when = float('inf'), None
        self.frames, self.steps, self.actions = [], 0, []
        self.robot_last, self.first_move, self.still_steps = self.robot_now(), None, 0
        if self.filming:
            self.view = self._overview()
            self._picture(obs)
        return obs, {'success': bool(self.inner._check_success())}

    def step(self, action):
        d = self.disturbance
        self.actions.append(np.concatenate([np.ravel(action[k]) for k, _ in FLAT_ORDER]) if isinstance(action, dict)
                            else np.ravel(action))
        obs, reward, done, truncated, info = d.step(action)
        self.steps += 1
        if self.with_person:
            gap = float(d.episode['trace']['gap'][-1])
            t = round(self.steps * self.control_timestep, 3)
            if gap < self.min_clearance:
                self.min_clearance, self.min_when = gap, {'time': t, 'body': 'person', 'exact': True}
            info['human'] = {'robot_clearance': gap, 'human_time': t, 'state': d.c.state}
        now = self.robot_now()
        if np.linalg.norm(now - self.robot_last, axis=1).max() > STILL_M:
            if self.first_move is None:
                self.first_move = self.steps
        else:
            self.still_steps += 1
        self.robot_last = now
        if self.filming and self.steps % self.filming['every'] == 0:
            self._picture(obs)
        return obs, reward, done, truncated, info

    def close(self):
        try:
            self.disturbance.finish()              # the person's log of the episode: her schedule, the scene's verdict
        except Exception:                          # noqa: BLE001  (closing must not fail on the log)
            pass
        self.env.close()

    def person_report(self):
        """The person's log of the closed episode: when she approached, acted and left, the clearance trace, the
        scene's timing verdict."""
        return self.disturbance.finished[-1] if self.disturbance.finished else None

    def robot_report(self):
        dt = self.control_timestep
        return {'first_move_s': None if self.first_move is None else round(self.first_move * dt, 2),
                'still_s': round(self.still_steps * dt, 2), 'steps': self.steps, 'still_threshold_m_per_step': STILL_M}

    def person_capsules(self):
        """Her capsules now: (starts, ends, radii); None without her."""
        d = self.disturbance
        if not self.with_person or getattr(d, 'c', None) is None:
            return None
        from robohd.closed_loop import capsules
        a, b = capsules(d.c.pose[None], d.person)
        return a[0], b[0], np.asarray(d.person['radii'])

    def robot_bodies(self):
        """The robot's boxes with the bodies' world positions and XYZW orientations now; None without the person."""
        if not self.with_person or self.boxes is None:
            return None
        from robohd.robot_geometry import body_poses
        return (self.boxes, *body_poses(self.inner.sim.data._data, self.box_ids))

    # -- the film: a third-person view over the three robot cameras, every ``every`` steps --------

    def film(self, every=2, width=768, height=432):
        self.filming = {'every': every, 'width': width, 'height': height}

    def _overview(self):
        from robohd import robot_geometry as G
        d = self.disturbance
        model, data = self.inner.sim.model._model, self.inner.sim.data._data
        watch = [G.body_poses(data, self.box_ids)[0]]
        if self.with_person and getattr(d, 'c', None) is not None:
            watch.append(np.asarray(d.c.pose[:, :3, 3]))
            stand = getattr(d.c, 'frames_act', None)        # where she will act, so the view holds it
            if stand is not None and len(stand):
                watch.append(np.asarray(stand[0, :, :3, 3]))
        return G.Overview(model, data, np.concatenate(watch), watch, self.filming['width'], self.filming['height'])

    def _picture(self, obs):
        top = self.view.render(self.inner.sim._render_context_offscreen)
        strip = np.concatenate([obs[c] for c in CAMERAS], axis=1)
        if strip.shape[1] != top.shape[1]:
            pad = np.zeros((strip.shape[0], top.shape[1], 3), np.uint8)
            pad[:, :min(strip.shape[1], top.shape[1])] = strip[:, :top.shape[1]]
            strip = pad
        self.frames.append(np.concatenate([top, strip], axis=0))

    def __getattr__(self, name):
        if name in ('env', 'disturbance', 'inner', 'scene'):
            raise AttributeError(name)
        return getattr(self.env, name)
