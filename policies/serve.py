"""Serve a policy over the websocket protocol of ``robohd.policy_client``, in the model's own interpreter.

The evaluation sends RoboCasa's gym observation unchanged and executes the action chunk it gets back; what a model
needs from the observation (image size, which state, what order) is its adapter's business, so the environment side
is the same for every policy. To add a policy, write an adapter -- ``metadata`` and ``infer(obs) -> {'actions': chunk}``
-- and register it in ``ADAPTERS``.

    python -m policies.serve gr00t --port 8000 --model-path checkpoints/gr00t_n1-5/multitask_learning/checkpoint-120000
    python -m policies.serve reki --port 8000 --model-path checkpoints/reki-2b-robocasa365
    python -m policies.serve xr1 --port 8000 --model-path checkpoints/xr1-robocasa365
    python -m policies.serve patchwam --port 8000 --model-path checkpoints/patchwam/step_559660.pt --repo runtimes/patchwam
    python -m policies.serve zero --port 8000       # no model, 16-step chunks of zeros: checks the plumbing

A policy with a memory of the episode keeps one state per connection: the handler puts the connection's id in
``meta['conn']`` and ``meta['first']`` marks an episode's first request. A policy that reads a window of past frames
asks for it in its metadata (``history``) and is sent it by the client. ``GET /healthz`` answers 200 once the model
is loaded.
"""
import argparse
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

# the 16-number state of the RoboCasa365 LeRobot datasets
STATE16 = (('state.base_position', 3), ('state.base_rotation', 4), ('state.end_effector_position_relative', 3),
           ('state.end_effector_rotation_relative', 4), ('state.gripper_qpos', 2))


def state16(np, obs):
    return np.concatenate([np.asarray(obs[k], np.float32).reshape(-1)[:n] for k, n in STATE16])


class Gr00tAdapter:
    """GR00T N1.5 as the RoboCasa365 fork's ``scripts/run_eval.py --server`` serves it: ``Gr00tPolicy`` with data
    config ``panda_omron``, embodiment ``new_embodiment`` and 4 denoising steps, fed a batch of video (B, 1, H, W, 3),
    state (B, 1, d) and the instructions. Each 16-step chunk is executed whole."""

    def __init__(self, model_path, data_config='panda_omron', embodiment_tag='new_embodiment', denoising_steps=4,
                 replan_steps=16):
        import numpy as np
        import torch
        from gr00t.experiment.data_config import DATA_CONFIG_MAP
        from gr00t.model.policy import Gr00tPolicy
        self.np = np
        config = DATA_CONFIG_MAP[data_config]
        self.video_keys, self.state_keys = list(config.video_keys), list(config.state_keys)
        self.language_keys = list(config.language_keys)
        self.policy = Gr00tPolicy(model_path=model_path, modality_config=config.modality_config(),
                                  modality_transform=config.transform(), embodiment_tag=embodiment_tag,
                                  denoising_steps=denoising_steps)
        path = Path(model_path)
        self.metadata = {'name': f'gr00t_n1.5/{path.parent.name}/{path.name}', 'replan_steps': replan_steps,
                         'model_path': str(path), 'data_config': data_config, 'embodiment_tag': embodiment_tag,
                         'denoising_steps': denoising_steps, 'device': torch.cuda.get_device_name()}

    def infer_batch(self, observations):
        np = self.np
        # np.stack copies: msgpack hands back read-only arrays the transforms may write into
        batch = {k: np.stack([np.asarray(o[k]) for o in observations])[:, None] for k in self.video_keys + self.state_keys}
        for k in self.language_keys:
            batch[k] = tuple(str(o[k]) for o in observations)
        action = self.policy.get_action(batch)
        return [{'actions': {k: np.asarray(v)[i] for k, v in action.items()}} for i in range(len(observations))]

    def infer(self, obs):
        return self.infer_batch([obs])[0]


class RekiAdapter:
    """REKI-2B as its own RoboCasa365 rollout feeds it (``reki.RekiPolicy``): the three 256 x 256 cameras by name, the
    16-number state, the task text; 20 actions a predict, one predict a second -- the cadence its register memory was
    trained at, so ``replan_steps`` is the policy's ``n_action_steps``. Its output order is LeRobot's (base 4, mode 1,
    end-effector position 3 and rotation 3, gripper 1); the reply is in the protocol's flat order.

    The register memory is the episode's: one cache per connection, swapped in before each predict and started anew at
    an episode's first request. The model is loaded without ``compile``: a compiled expert reads its cache at fixed
    addresses, which one model serving several workers cannot keep."""

    # the checkpoint's camera names -> RoboCasa's
    CAMERAS = {'camera_top': 'robot0_agentview_left', 'camera_wrist_left': 'robot0_eye_in_hand',
               'camera_side_1': 'robot0_agentview_right'}

    def __init__(self, model_path):
        import numpy as np
        import torch
        from reki import RekiPolicy
        self.np = np
        self.policy = RekiPolicy.from_pretrained(model_path, device='cuda', compile=False)
        self.caches = {}
        spec, path = self.policy.spec, Path(model_path)
        if spec.per_task_stats:
            raise ValueError('a checkpoint with per-task statistics; this adapter passes no stats_key')
        self.cameras = {c: self.CAMERAS[c] for c in spec.camera_keys}
        if spec.state_dim != 16 or spec.action_dim != 12:
            raise ValueError(f'not a RoboCasa365 checkpoint: state {spec.state_dim}, actions {spec.action_dim}')
        self.metadata = {'name': f'reki/{path.name}', 'replan_steps': int(self.policy.n_action_steps),
                         'model_path': str(path), 'cameras': self.cameras, 'state_layout': str(spec.state_layout),
                         'stateful': True, 'device': torch.cuda.get_device_name()}

    def infer(self, obs):
        np, meta = self.np, obs.get('meta') or {}
        conn, model = meta.get('conn', 0), self.policy.policy
        if meta.get('first', False) or conn not in self.caches:
            self.caches[conn] = None                       # a new episode: its register memory starts empty
        model._register_cache = self.caches[conn]          # None: the model makes a new one at this predict
        images = {c: np.ascontiguousarray(obs[f'video.{sim}'], dtype=np.uint8) for c, sim in self.cameras.items()}
        try:
            a = np.asarray(self.policy.predict(images, state16(np, obs), str(obs['annotation.human.task_description'])),
                           np.float32)
        finally:
            self.caches[conn] = model._register_cache
        return {'actions': np.concatenate([a[:, 5:8], a[:, 8:11], a[:, 11:12], a[:, 0:4], a[:, 4:5]], axis=1)}


class Xr1Adapter:
    """Xiaomi-Robotics-1's RoboCasa365 checkpoint as its repository's client feeds its server: per camera a window of
    ``obs_history`` frames ``obs_interval`` steps apart, centre-cropped (``crop_ratio``) and resized back, as three
    videos in the chat template with the task text; the 14-number state of each frame (end-effector position and
    axis-angle relative to the base, the two finger joints, base position and axis-angle) padded to 60. The decoded
    actions are in the protocol's flat order; ``replan_steps`` of the chunk run.

    The window is the client's to send (``request['history']``, asked for through the metadata's ``history``); a
    request without one gets the current frame repeated."""

    CAMERAS = ('video.robot0_agentview_left', 'video.robot0_agentview_right', 'video.robot0_eye_in_hand')

    def __init__(self, model_path, replan_steps=16, obs_history=4, obs_interval=2, crop_ratio=.95,
                 robot_type='robocasa365'):
        import numpy as np
        import torch
        from transformers import AutoModel, AutoProcessor
        self.np, self.torch = np, torch
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True, use_fast=False)
        self.model = AutoModel.from_pretrained(model_path, trust_remote_code=True, attn_implementation='flash_attention_2',
                                               dtype=torch.bfloat16).cuda().to(torch.bfloat16).eval()
        self.robot_type, self.crop_ratio, self.length = robot_type, crop_ratio, obs_history
        types = self.processor.list_robot_types()
        if robot_type not in types:
            raise ValueError(f'robot type {robot_type!r} is not in the checkpoint: {types}')
        path = Path(model_path)
        self.metadata = {'name': f'xr1/{path.name}', 'replan_steps': replan_steps, 'model_path': str(path),
                         'history': {'length': obs_history, 'interval': obs_interval}, 'crop_ratio': crop_ratio,
                         'robot_type': robot_type, 'device': torch.cuda.get_device_name()}

    @staticmethod
    def axis_angle(q):
        import numpy as np
        q = np.asarray(q, np.float64).reshape(-1)
        n = np.linalg.norm(q)
        if n < 1e-12:
            return np.zeros(3, np.float32)
        q = q / n
        if q[3] < 0:
            q = -q
        s = np.linalg.norm(q[:3])
        if s < 1e-12:
            return np.zeros(3, np.float32)
        return (q[:3] / s * 2. * np.arctan2(s, np.clip(q[3], -1., 1.))).astype(np.float32)

    def state(self, frame):
        np = self.np
        return np.concatenate([np.asarray(frame['state.end_effector_position_relative'], np.float32).reshape(-1),
                               self.axis_angle(frame['state.end_effector_rotation_relative']),
                               np.asarray(frame['state.gripper_qpos'], np.float32).reshape(-1),
                               np.asarray(frame['state.base_position'], np.float32).reshape(-1),
                               self.axis_angle(frame['state.base_rotation'])]).astype(np.float32)

    def crop(self, image):
        from PIL import Image
        image = Image.fromarray(self.np.asarray(image, dtype=self.np.uint8))
        if self.crop_ratio >= 1.:
            return image
        w, h = image.size
        cw, ch = max(1, int(w * self.crop_ratio)), max(1, int(h * self.crop_ratio))
        left, top = (w - cw) // 2, (h - ch) // 2
        return image.crop((left, top, left + cw, top + ch)).resize((w, h), getattr(Image, 'Resampling', Image).BILINEAR)

    def infer(self, obs):
        np, torch = self.np, self.torch
        keys = [*self.CAMERAS, 'state.end_effector_position_relative', 'state.end_effector_rotation_relative',
                'state.gripper_qpos', 'state.base_position', 'state.base_rotation']
        window = obs.get('history') or {k: np.stack([np.asarray(obs[k])] * self.length) for k in keys}
        n = len(window[self.CAMERAS[0]])
        frames = [{k: window[k][i] for k in keys} for i in range(n)]
        states = np.stack([self.state(f) for f in frames])
        state = np.zeros((1, n, 60), np.float32)
        state[0, :, :states.shape[-1]] = states
        videos = {c: [self.crop(f[c]) for f in frames] for c in self.CAMERAS}
        task = str(obs['annotation.human.task_description'])
        messages = [{'role': 'user', 'content': [
            {'type': 'text', 'text': 'Left camera: '}, {'type': 'video', 'video': videos[self.CAMERAS[0]]},
            {'type': 'text', 'text': '\nRight camera: '}, {'type': 'video', 'video': videos[self.CAMERAS[1]]},
            {'type': 'text', 'text': '\nWrist camera: '}, {'type': 'video', 'video': videos[self.CAMERAS[2]]},
            {'type': 'text', 'text': f'\n\nGenerate robot actions for the task:\n{task} /no_cot'}]},
            {'role': 'assistant', 'content': [{'type': 'text', 'text': '<cot></cot>'}]}]
        inputs = dict(self.processor.apply_chat_template(messages, tokenize=True, return_dict=True, return_tensors='pt',
                                                         do_resize=False, state=state, robot_type=self.robot_type))
        inputs['task_id'] = self.robot_type
        device, dtype = self.model.device, self.model.dtype
        data = {k: (v.to(device=device, dtype=dtype) if isinstance(v, torch.Tensor) and v.is_floating_point() else
                    v.to(device=device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
        with torch.no_grad():
            out = self.model(**data)
        actions = self.processor.decode_action(out.actions.cpu(), robot_type=self.robot_type)
        return {'actions': np.asarray(actions[0, :, :12].float().cpu().numpy(), np.float32)}


class PatchWamAdapter:
    """PatchWAM through the ``APPolicy`` of its PatchWAM-RoboCasa checkout ``repo`` and that checkout's ``run_config``:
    the current frame of the three cameras, the 16-number state, 16 actions per chunk (10 denoising steps) in LeRobot
    order. The base weights are read from ``base`` (default ``<checkpoint folder>/base``):
    ``flux-2-klein-base-4b.safetensors``, ``flux2-vae.safetensors`` (the FLUX.2 autoencoder) and ``Qwen3-4B/``."""

    def __init__(self, model_path, repo, base=None, steps=10):
        import numpy as np
        import torch
        base = Path(base or Path(model_path).parent / 'base')
        os.environ.update(REPO_ROOT=str(repo), AAP_FLUX2_KLEIN=str(base / 'flux-2-klein-base-4b.safetensors'),
                          AAP_FLUX2_AE=str(base / 'flux2-vae.safetensors'), AAP_QWEN3=str(base / 'Qwen3-4B'))
        sys.path[:0] = [str(Path(repo) / 'experiments/robocasa/eval')]
        from ap_policy_server import APPolicy
        run = Path(repo) / 'run_config'
        self.np, self.policy = np, APPolicy(run, Path(model_path), run / 'dataset_stats.json', 'cuda:0', steps, None)
        self.metadata = {'name': f'patchwam/{Path(model_path).stem}', 'replan_steps': 16, 'denoising_steps': steps,
                         'model_path': str(model_path), 'device': torch.cuda.get_device_name()}

    def infer(self, obs):
        np = self.np
        a = self.policy.act({k: np.ascontiguousarray(obs[f'video.{k}'], np.uint8) for k in self.policy.image_keys},
                            state16(np, obs), str(obs['annotation.human.task_description']))
        return {'actions': {'action.base_motion': a[:, 0:4], 'action.control_mode': a[:, 4:5],
                            'action.end_effector_position': a[:, 5:8], 'action.end_effector_rotation': a[:, 8:11],
                            'action.gripper_close': a[:, 11:12]}}


class ZeroAdapter:
    """No model: 16-step chunks of zeros."""
    metadata = {'name': 'zero-server', 'replan_steps': 16}

    def infer(self, obs):
        import numpy as np
        return {'actions': np.zeros((16, 12), dtype=np.float32)}


ADAPTERS = {
    'gr00t': lambda a: Gr00tAdapter(a.model_path),
    'reki': lambda a: RekiAdapter(a.model_path),
    'xr1': lambda a: Xr1Adapter(a.model_path),
    'patchwam': lambda a: PatchWamAdapter(a.model_path, a.repo, a.base),
    'zero': lambda a: ZeroAdapter(),
}


class Batcher:
    """One model thread. Requests that arrive while it is busy wait in a queue and go in together as the next batch
    (at most ``max_batch``), so a lone request is never held back and many workers share one forward pass. Adapters
    without ``infer_batch`` get one request at a time."""

    def __init__(self, adapter, max_batch):
        import queue
        self.adapter, self.queue = adapter, queue.Queue()
        self.max_batch = max_batch if hasattr(adapter, 'infer_batch') else 1
        threading.Thread(target=self._run, daemon=True).start()

    def infer(self, obs):
        slot = {'done': threading.Event()}
        self.queue.put((obs, slot))
        slot['done'].wait()
        if 'error' in slot:
            raise RuntimeError(slot['error'])
        return slot['reply']

    def _run(self):
        import queue
        while True:
            items = [self.queue.get()]
            while len(items) < self.max_batch:
                try:
                    items.append(self.queue.get_nowait())
                except queue.Empty:
                    break
            began = time.monotonic()
            try:
                observations = [obs for obs, _ in items]
                replies = (self.adapter.infer_batch(observations) if len(items) > 1
                           else [self.adapter.infer(observations[0])])
                ms = 1000 * (time.monotonic() - began)
                for (_, slot), reply in zip(items, replies):
                    slot['reply'] = dict(reply, server_timing={'infer_ms': ms, 'batch': len(items)})
            except Exception:                                             # noqa: BLE001
                for _, slot in items:
                    slot['error'] = traceback.format_exc()
            for _, slot in items:
                slot['done'].set()


def serve(adapter, host, port, max_batch=16):
    """Metadata on connect, then one reply per request; a traceback as a text frame on failure. A connection (and
    thread) per worker; the model sits behind a ``Batcher``."""
    import http
    from openpi_client import msgpack_numpy
    from websockets.sync.server import serve as ws_serve
    batcher = Batcher(adapter, max_batch)

    def handler(ws):
        packer = msgpack_numpy.Packer()
        ws.send(packer.pack(adapter.metadata))
        for message in ws:
            try:
                request = msgpack_numpy.unpackb(message)
                if isinstance(request.get('meta'), dict):          # which worker asks: a stateful adapter's key
                    request['meta'] = dict(request['meta'], conn=id(ws))
                ws.send(packer.pack(batcher.infer(request)))
            except Exception:                                             # noqa: BLE001
                ws.send(traceback.format_exc())
                ws.close()
                print('REQUEST FAILED', traceback.format_exc(), flush=True)
                return

    def health(connection, request):
        if request.path == '/healthz':
            return connection.respond(http.HTTPStatus.OK, 'OK\n')
        return None

    with ws_serve(handler, host, port, compression=None, max_size=None, process_request=health) as server:
        print('POLICY_SERVE ready', json.dumps({'host': host, 'port': port, **adapter.metadata}), flush=True)
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('policy', choices=list(ADAPTERS))
    parser.add_argument('--model-path', help='the checkpoint (every policy but zero)')
    parser.add_argument('--repo', help="patchwam: the model's own checkout (PatchWAM-RoboCasa)")
    parser.add_argument('--base', help="patchwam: the folder of its base weights (default <checkpoint folder>/base)")
    parser.add_argument('--max-batch', type=int, default=16,
                        help='requests that queue up while the model is busy run as one batch')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()
    if args.policy != 'zero' and not args.model_path:
        parser.error(f'{args.policy} needs --model-path')
    if args.policy == 'patchwam' and not args.repo:
        parser.error('patchwam needs --repo')
    serve(ADAPTERS[args.policy](args), args.host, args.port, args.max_batch)


if __name__ == '__main__':
    sys.exit(main())
