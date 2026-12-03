"""The environment's side of the policy protocol: a websocket client and the action-chunk format.

A policy is a server (``policies/serve.py``) in the model's own interpreter. On connect it sends a metadata dict; all
keys are optional:
    name          str   recorded with every episode
    replan_steps  int   actions executed from each chunk before asking again (default: the whole chunk)
    history       dict  ``{'length', 'interval'}``: the policy reads a window of past frames (``ObsHistory``)
Each request is RoboCasa's observation as the gym environment returns it:
    video.robot0_agentview_left, video.robot0_agentview_right, video.robot0_eye_in_hand    uint8 (256, 256, 3)
    state.end_effector_position_relative (3,), state.end_effector_rotation_relative (4,) quaternion,
    state.gripper_qpos (2,), state.base_position (3,), state.base_rotation (4,) quaternion
    annotation.human.task_description    str
plus ``meta``: ``{task, split, episode, seed, step, first}`` (``first`` marks a new episode) and, for a policy with a
``history``, the window under ``history``. The reply is ``{'actions': chunk}``, the chunk either an array (T, 12) in
``FLAT_ORDER`` or a dict of the environment's action keys, each (T, d). Messages are msgpack with numpy arrays
(openpi-client's encoding); a server that fails sends its traceback as a text frame.
"""
import time
from collections import deque

# RoboCasa's flat action order (robocasa.utils.env_utils.convert_action)
FLAT_ORDER = (('action.end_effector_position', 3), ('action.end_effector_rotation', 3),
              ('action.gripper_close', 1), ('action.base_motion', 4), ('action.control_mode', 1))
FLAT_DIM = sum(d for _, d in FLAT_ORDER)
CAMERAS = ('video.robot0_agentview_left', 'video.robot0_agentview_right', 'video.robot0_eye_in_hand')


class RemotePolicy:
    """A policy server's client; waits up to ``wait_s`` for the server to come up."""

    def __init__(self, uri, wait_s=900):
        import websockets.sync.client
        from openpi_client import msgpack_numpy
        self._unpack = msgpack_numpy.unpackb
        self._packer = msgpack_numpy.Packer()
        deadline = time.time() + wait_s
        while True:
            try:
                self._ws = websockets.sync.client.connect(
                    uri, compression=None, max_size=None, open_timeout=60, ping_interval=120, ping_timeout=600)
                break
            except (ConnectionRefusedError, OSError):
                if time.time() > deadline:
                    raise
                time.sleep(5)
        self.metadata = self._unpack(self._ws.recv())

    def infer(self, request):
        self._ws.send(self._packer.pack(request))
        reply = self._ws.recv()
        if isinstance(reply, str):
            raise RuntimeError(f'policy server error:\n{reply}')
        return self._unpack(reply)

    def close(self):
        self._ws.close()


class ZeroPolicy:
    """Holds still: checks the environment and the episode loop without a model."""
    metadata = {'name': 'zero', 'replan_steps': 1}

    def infer(self, request):
        import numpy as np
        return {'actions': np.zeros((1, FLAT_DIM), dtype=np.float32)}


def make_policy(spec, worker=0):
    """``zero``, or one of a comma-separated list of servers of the same model, by worker."""
    if spec == 'zero':
        return ZeroPolicy()
    servers = spec.split(',')
    uri = servers[worker % len(servers)]
    return RemotePolicy(uri if uri.startswith('ws') else f'ws://{uri}')


def chunk_steps(actions):
    """A reply's action chunk as a list of per-step action dicts the gym environment accepts."""
    import numpy as np
    if isinstance(actions, dict):
        keys = [k for k, _ in FLAT_ORDER]
        missing = sorted(set(keys) - set(actions))
        if missing:
            raise ValueError(f'action chunk lacks {missing}; got {sorted(actions)}')
        arrays = {k: np.asarray(actions[k], dtype=np.float64) for k in keys}
        arrays = {k: v.reshape(v.shape[0], -1) for k, v in arrays.items()}
        if len({v.shape[0] for v in arrays.values()}) != 1:
            raise ValueError(f'action keys disagree on chunk length: { {k: v.shape for k, v in arrays.items()} }')
        flat = np.concatenate([arrays[k] for k in keys], axis=1)
    else:
        flat = np.asarray(actions, dtype=np.float64)
        if flat.ndim == 1:
            flat = flat[None]
    if flat.ndim != 2 or flat.shape[1] != FLAT_DIM:
        raise ValueError(f'action chunk has shape {flat.shape}, expected (T, {FLAT_DIM})')
    if not np.isfinite(flat).all():
        raise ValueError('action chunk has non-finite values')
    steps = []
    for row in flat:
        step, start = {}, 0
        for key, dim in FLAT_ORDER:
            step[key] = row[start:start + dim].copy()
            start += dim
        steps.append(step)
    return steps


class ObsHistory:
    """The last observations a policy with a window asks for (``length`` frames ``interval`` steps apart): every camera
    and state key of each step is kept and, at a request, stacked oldest first; the first frame is repeated while the
    episode is younger than the window."""

    def __init__(self, spec):
        self.length, self.interval = int(spec['length']), int(spec['interval'])
        self.span = (self.length - 1) * self.interval          # steps back the oldest frame of a window lies
        self.frames = deque(maxlen=self.span + 1)

    def add(self, obs):
        self.frames.append({k: v for k, v in obs.items() if k.startswith(('video.', 'state.'))})

    def window(self):
        import numpy as np
        items = list(self.frames)
        picks = [max(0, len(items) - 1 - (self.length - 1 - i) * self.interval) for i in range(self.length)]
        return {k: np.stack([np.asarray(items[i][k]) for i in picks]) for k in items[0]}
