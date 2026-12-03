"""RoboHD scenes: a reactive person in a live RoboCasa365 episode (gymnasium wrapper ``HumanDisturbance``).

A scene (``robohd/scenes/<name>.json``) puts a goal-driven person (``robohd.human_controller.Composer``) into
episodes of one RoboCasa365 ``task``. Her *act* (pushing an object, working a door, mopping on the robot's route,
chopping beside it) is a stretch of the scene's motion (``robohd.motion.store``), authored in the kitchen of one
official episode of the task: the scene's *donor* (``robohd/donors/<name>.json``: ``task``, ``split``, ``episode``,
her ``props``, and for the effects the ``task_objects`` she moves and the ``doors`` she works). The wrapper drives
her every control step from what the robot does. It never sets robot state, and she has no collision body: contact
is measured geometrically (her capsules against the robot's geom boxes, ``segment_box_distance`` <= 0).

**Scene config.** ``name``, ``task``, ``category`` (``spatial``, ``object_state``, ``task_state`` or
``perceptual``), ``description``, and:

- ``act``: ``from_s``..``to_s`` (motion seconds); ``loop_s`` ``[a, b]`` is repeated until ``leave_when``.
- ``anchor``, where the act is placed in a start: ``{"as_authored": true}`` (the motion's own kitchen coordinates);
  ``{"object": name}`` (the authored pelvis-to-object relation, turned by each of ``placement.yaw_deg``);
  ``{"fixture_ref": role}`` (the floor transform from the donor episode's fixture of that role to this start's;
  ``side_m``: a list of shifts along the fixture's width, one placement each). ``offset_xy`` (world m) shifts any of
  them.
- ``placement``: ``yaw_deg`` (above); ``in_view`` (a share: her act is that much in an agent view of the robot at its
  start pose, on average); ``hands_over_counter`` (both palms over a kitchen surface, 0-0.3 m below, in 80% of the
  act).
- ``approach_when``, ``act_when``, ``cancel_when``, ``leave_when``: predicates on the live scene (``Predicates``)
  that move her schedule on. ``start_acting``: she is at her act from the first frame; ``start_waiting``: she stands
  at her place from the first frame, waiting for ``act_when``; ``robot_leaves_stand``: she walks over only after the
  robot has left (its start pose does not rule out her stand pose); ``leave_xy``: where she walks off to (else the
  reachable floor farthest from the robot, chosen when she leaves).
- ``make_way_m``: during the act, the robot this close (her body to the robot's geoms) makes her stop at once and
  walk off (default ``MAKE_WAY_M`` by category; ``false``: off). ``start_robot_m``: an act that starts in place
  keeps this far from the robot's start geometry (default ``START_ROBOT_M`` by category).
- ``start_requires``: a predicate a start must satisfy; other starts are skipped and logged.
- ``effects`` (with the person only): ``push`` (``object``; ``window_s``: default the donor's grab-to-release window;
  ``with``: other objects that are part of the pushed one, e.g. a tray's inner body): a weld from an invisible handle
  that follows her palm over the window, so what rides on the object comes along. ``doors``: ``true`` (the donor's
  doors) or a list of door specs (``robohd.scene.doors``), driven from their current angle over the contact windows
  with her palm on the handle. Her props follow the act; props that move in it are carried before and after.
- ``watch``: objects whose grasps are logged. ``monitors``: named predicates; the first step each holds is logged.
- ``valid``, whether the episode showed the disturbance as designed: ``held_through`` (the robot holds ``object``
  through her push), ``before`` (her change ends ``margin_s`` before ``monitor``), ``during`` (``monitor`` inside her
  act), ``beside`` (``beside_manipulation`` for ``min_s``, within ``near_m``), ``present_when`` (``monitor`` while she
  is on her spot).

Any name in a config may contain ``{role}``, filled per start with the fixture the task picked for that role.

**Starts.** The env is created with the donor's split (``env_split``) and narrowed to the donor episode's kitchen.
``start='fresh'``: seeded benchmark starts in that kitchen, the next seed where the person fits (others are
skipped and logged; ``MAX_SKIPS`` in a row stop the run). ``start='source'``: the donor episode's recorded first
state. A placement is kept if her body clears the kitchen and other objects (hands may touch), she is not inside the
robot when she starts in place, the ``placement`` conditions hold and a pushed object lands supported and
unobstructed (``push_lands``). Fresh starts randomize her, seeded by the start: one of the fitting placements at
random, extra placements moved about her stand point (``JITTER`` by category), and the numbers in her trigger
predicates scaled once (``TRIGGER_SCALE``).

**Pairing.** Episodes come in pairs on one instance: a start, then the same start again by a soft reset and its
saved state (checked to match). One episode has the person, the other is the control (avatar and props hidden,
effects off, the same controller running as a shadow); the order alternates. A caller that runs one episode per
instance sets ``human`` after ``reset()``.

**Logs.** ``finished`` collects one record per episode: seed, kitchen, scene signature, placement, schedule,
monitors, validity, grasps of ``watch`` objects, effects (pushed distance, door angles), body-to-robot clearance and
overlap steps, camera frustum shares (no occlusion test), body-to-kitchen clearance (hands left out) and carried-prop
depth into the kitchen (``kitchen_clear``), the start's ``ep_meta`` and a per-step ``trace``: the robot base xy, and
with the person her gap to the robot and the robot cameras she is in (bits in ``CAMERAS`` order).
"""
import copy
import gzip
import json
import random
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from robohd.human_controller import Composer, Grid, Library, act_segment, heading
from robohd.motion import store
from robohd.scene import doors as scene_doors, props as scene_props
from robohd.scene.geometry import aabbs, motion_is_clear, restore, restore_cameras
from robohd.scene.skeleton import capsule_model, matrix_quaternion, palm_frame

SCENES, DONORS = Path(__file__).parent / 'scenes', Path(__file__).parent / 'donors'
CAMERAS = ('robot0_agentview_left', 'robot0_agentview_right', 'robot0_eye_in_hand')
ROBOT_PREFIXES = ('robot', 'gripper', 'mobilebase')
SUPPORT_M, CARRY_MOVE_M, NUDGE_M, DONOR_POSE_M = .03, .05, .03, .02
RELEASE_S = .25  # ungrasped this long before ``released`` holds (grasp checks flicker for a step)
BASE_STILL_MPS, BESIDE_M, BESIDE_MIN_S = .08, 1., 3.  # perceptual: the robot manipulates (base slower than this), she is this close, this long
MAX_SKIPS = 200  # consecutive unsuitable fresh starts before giving up
# Fresh starts randomize the person: extra act placements moved about her stand point (forward/sideways of her facing,
# turned), and the trigger predicates' numbers scaled once per start. Acts whose hands must meet an object or a handle
# (object_state, task_state) are not moved.
JITTER = {'spatial': {'forward_m': .3, 'lateral_m': .3, 'yaw_deg': 20., 'n': 8, 'keep_off_task': True}, 'perceptual': {'forward_m': 0., 'lateral_m': .15, 'yaw_deg': 10., 'n': 8}}
KEEP_OFF_M, KEEP_OFF_NEAR_M = .05, 1.5  # ``keep_off_task``: a jittered stand no nearer than this to a task object or fixture within KEEP_OFF_NEAR_M than the authored one
TRIGGER_SCALE = {'within_m': (.8, 1.2), 's': (.7, 1.3), 'robot_moved_m': (.8, 1.5), 'elapsed_s': (.5, 1.5)}
TRIGGERS = ('approach_when', 'act_when', 'cancel_when', 'leave_when')
WALKING = {'approach', 'leave', 'yield'}  # her states in which a brush of the kitchen does not count against ``kitchen_clear``
START_ROBOT_M = {'perceptual': .25}  # an act that starts in place keeps this far from the robot's start geometry (her whole body, through the act): the robot's first move must not hit her
MAKE_WAY_M = {'spatial': .5}  # her act on the robot's route ends when the robot gets this close (a looping act would keep her in its way)
KITCHEN_SLACK_M = .02  # body (hands left out) or carried prop this far into a kitchen box (geom AABBs) counts as inside it
DOOR_SIDE = 'right'  # a single door authored on a double-door cabinet becomes this door


def scene_paths(names=None):
    """The scene configs (``robohd/scenes/*.json``), all or those named."""
    return [p for p in sorted(SCENES.glob('*.json')) if names is None or p.stem in names]


def _donor(cl):
    return json.loads((DONORS / f"{cl['name']}.json").read_text())


def env_split(config_path):
    """The RoboCasa365 split (``target`` or ``pretrain``) of a scene's kitchen; create the env with it."""
    return _donor(json.loads(Path(config_path).read_text()))['split']


def load(config_path):
    """A scene: its config, its donor file, the person (motion, skeleton, capsule model), her props and doors."""
    cl = json.loads(Path(config_path).read_text()); donor = _donor(cl)
    if donor['task'] != cl['task']: raise ValueError(f"The donor of {cl['name']} is a {donor['task']} episode, not {cl['task']}")
    motion = store.load(cl['name'])
    person = {'transforms': motion['transforms'], 'names': [str(n) for n in motion['names']], 'fps': int(motion['fps'])}
    person.update(capsule_model(person['names'], motion['parents'], person['transforms'][0]))
    props = None
    if donor.get('props'):
        if motion['baked'] is None: raise ValueError(f"The motion of {cl['name']} carries no prop poses")
        props = {'specs': donor['props'], 'baked': motion['baked']}
    doors = cl.get('effects', {}).get('doors')  # true: the donor's doors; a list: door specs of its own (robohd.scene.doors)
    if 'push' in cl.get('effects', {}) and not donor.get('task_objects'): raise ValueError('A push effect needs a donor with task_objects')
    return {'cl': cl, 'donor': donor, 'person': person, 'props': props,
            'doors': doors if isinstance(doors, list) else donor.get('doors', []) if doors else [],
            'dataset': store.dataset_dir(cl['task']), 'skin': store.avatar_dir() / 'human.xml'}


def episode_files(dataset, episode):
    """An official episode's (ep_meta, model XML, recorded states)."""
    extras = Path(dataset) / 'extras' / f'episode_{episode:06d}'
    return (json.loads((extras / 'ep_meta.json').read_text()), gzip.decompress((extras / 'model.xml.gz').read_bytes()).decode(),
            np.load(extras / 'states.npz', allow_pickle=False)['states'])


def capsules(transforms, person):
    a = transforms[:, :, :3, 3][:, person['edges']]
    return a, a + np.einsum('fnij,nj->fni', transforms[:, :, :3, :3][:, person['edges']], person['local_ends'])


def segment_box_distance(a, b, radii, lo, hi, samples=7):
    """Smallest distance from capsules (segments ``a``-``b``, radii) to axis-aligned boxes; <= 0 overlaps."""
    if not len(lo): return np.inf
    t = np.linspace(0, 1, samples)[None, :, None]
    pts = a[:, None] + t * (b - a)[:, None]
    gap = np.maximum(np.maximum(lo[None, None] - pts[:, :, None], pts[:, :, None] - hi[None, None]), 0)
    return float((np.linalg.norm(gap, axis=-1).min(axis=(1, 2)) - radii).min())


def frames_gap(a, b, radii, lo, hi, frames):
    """Smallest ``segment_box_distance`` over the given frames of capsules ``a``/``b`` (frames x capsules x 3)."""
    return min((segment_box_distance(a[i], b[i], radii, lo, hi) for i in frames), default=np.inf)


def in_frustum(points, cam_pos, cam_mat, fovy_deg):
    """Fraction of points inside a MuJoCo camera's (square-image) frustum; no occlusion test."""
    v = (points - cam_pos) @ cam_mat
    depth = -v[:, 2]; t = np.tan(np.deg2rad(fovy_deg) / 2)
    ok = (depth > .05) & (np.abs(v[:, 0]) <= t * depth) & (np.abs(v[:, 1]) <= t * depth)
    return float(ok.mean())


def floor_move(yaw, pivot, target):
    """4x4 turn by ``yaw`` about the vertical through ``pivot`` (xy) that then puts ``pivot`` on ``target``."""
    c, s = np.cos(yaw), np.sin(yaw); m = np.eye(4); m[:2, :2] = [[c, -s], [s, c]]
    m[:2, 3] = np.asarray(target[:2], float) - m[:2, :2] @ np.asarray(pivot[:2], float); return m


def jitter_moves(base, frame0, face0, j, rng, keep_off=None):
    """``base`` (info, move) placements plus ``j['n']`` random moves of each about its stand point: up to ``forward_m``
    along her facing, ``lateral_m`` sideways, turned up to ``yaw_deg`` (``frame0``: the act's first pose, facing ``face0``).
    ``keep_off`` (xy rows: where the robot works): moves that bring her stand nearer to one of them (within
    KEEP_OFF_NEAR_M) by more than KEEP_OFF_M are dropped, so she is not moved into the robot's work before her trigger."""
    out = list(base); keep_off = np.zeros((0, 2)) if keep_off is None else np.asarray(keep_off, float).reshape(-1, 2)
    for info, m in base:
        stand = (m @ np.r_[frame0[0, :3, 3], 1.])[:2]; face = face0 + np.arctan2(m[1, 0], m[0, 0])
        fwd, left = np.array([np.cos(face), np.sin(face)]), np.array([-np.sin(face), np.cos(face)])
        for _ in range(int(j.get('n', 8))):
            f, l, y = (float(rng.uniform(-1, 1)) * j.get(k, 0.) for k in ('forward_m', 'lateral_m', 'yaw_deg'))
            d0, d = (np.linalg.norm(keep_off - x, axis=1) for x in (stand, stand + f * fwd + l * left))
            if np.any((d < KEEP_OFF_NEAR_M) & (d < d0 - KEEP_OFF_M)): continue
            out.append(({**info, 'jitter': [round(f, 3), round(l, 3), round(y, 1)]}, floor_move(np.radians(y), stand, stand + f * fwd + l * left) @ m))
    return out


def scale_triggers(cl, ranges, rng):
    """(a copy of ``cl`` with the numbers under ``TRIGGERS`` keyed as in ``ranges`` scaled, the factors): one factor per
    key drawn from its range."""
    f = {k: round(float(rng.uniform(*r)), 3) for k, r in sorted(ranges.items())}
    def go(x):
        if isinstance(x, dict): return {k: (v * f[k] if k in f and isinstance(v, (int, float)) and not isinstance(v, bool) else go(v)) for k, v in x.items()}
        return [go(v) for v in x] if isinstance(x, list) else x
    return {k: (go(v) if k in TRIGGERS else v) for k, v in cl.items()}, f


def body_yaw(xmat):
    return float(np.arctan2(xmat[1, 0], xmat[0, 0]))


def push_lands(lo, hi, shift, kitchen, others):
    """Whether a pushed object (AABB ``lo``/``hi``, moved by ``shift`` xy) lands well: the middle of its footprint
    (each corner at 30/70 %) on a support at its height, no kitchen box in the way and no other object hit by more
    than ``NUDGE_M`` (physics pushes small items aside). Boxes it already sits over at its start (AABBs overstate hollow
    shapes such as a sink rim) or grazes by up to ``NUDGE_M`` are no obstacle, and objects riding on it come along."""
    (klo, khi), (olo, ohi) = kitchen, others
    under = np.all(khi[:, :2] > lo[:2], 1) & np.all(klo[:, :2] < hi[:2], 1) & (khi[:, 2] > lo[2] + SUPPORT_M) & (klo[:, 2] < hi[2])
    mid = (olo[:, :2] + ohi[:, :2]) / 2
    riders = np.all(mid >= lo[:2], 1) & np.all(mid <= hi[:2], 1) & (olo[:, 2] > lo[2] + .005)
    lo, hi = lo + np.r_[shift[:2], 0], hi + np.r_[shift[:2], 0]
    over = np.all(khi[:, :2] > lo[:2], 1) & np.all(klo[:, :2] < hi[:2], 1)
    support = over & (khi[:, 2] <= lo[2] + SUPPORT_M) & (khi[:, 2] >= lo[2] - SUPPORT_M)
    feet = lo[:2] + (hi[:2] - lo[:2]) * np.array([[.3, .3], [.3, .7], [.7, .3], [.7, .7]])
    held = all(np.any(support & np.all(klo[:, :2] <= f, 1) & np.all(khi[:, :2] >= f, 1)) for f in feet)
    kdepth = np.minimum(khi[:, :2], hi[:2]) - np.maximum(klo[:, :2], lo[:2])
    blocked = over & (khi[:, 2] > lo[2] + SUPPORT_M) & (klo[:, 2] < hi[2]) & ~under & (np.min(kdepth, 1) > NUDGE_M)
    depth = np.minimum(np.minimum(ohi, hi) - np.maximum(olo, lo), 1.)
    hit = np.all(depth > 0, 1) & (np.min(depth[:, :2], 1) > NUDGE_M) & ~riders
    return bool(held and not blocked.any() and not hit.any())


def beside_manipulation(ep, dt=.05, near_m=BESIDE_M):
    """Perceptual rule (person episode, from its ``trace``): seconds in which the robot manipulates (its base slower
    than ``BASE_STILL_MPS`` over +-5 steps: navigation does not count) while she is at it (act start to walk-off),
    within ``near_m`` of the robot and in one of its agent views; plus the shared and total manipulation time."""
    tr, s = ep['trace'], ep['schedule']; base = np.array(tr['base']).reshape(-1, 2); n = len(base)
    if not n or not tr.get('gap'): return {'beside_s': 0., 'shared_s': 0., 'manip_s': 0.}
    k = 5; pad = np.pad(base, ((k, k), (0, 0)), mode='edge')
    manip = np.linalg.norm(pad[2 * k:] - pad[:-2 * k], axis=1) / (2 * k * dt) < BASE_STILL_MPS
    hers = np.zeros(n, bool)
    if s.get('act_start_step') is not None: hers[s['act_start_step'] - 1:s.get('walk_off_step') or n] = True
    seen, gap = np.array(tr['seen'][:n]), np.array(tr['gap'][:n])
    beside = manip & hers & ((seen & 3) > 0) & (gap <= near_m)  # agentview left/right bits
    return {k: round(float(v.sum() * dt), 2) for k, v in (('beside_s', beside), ('shared_s', manip & hers), ('manip_s', manip))}


def skin_processor(skin_path, names, pushed=None, props=None, out=None):
    """XML processor: the avatar's mocap skin and props (visible to the robot's cameras), plus for a push an
    invisible mocap handle and an inactive weld to the pushed object's body. ``out['props']`` receives the props'
    body names."""
    def process(xml):
        root, skin = ET.fromstring(xml), ET.parse(skin_path).getroot()
        bodies = {b.get('name') for b in skin.findall('worldbody/body') if b.get('mocap') == 'true'}
        expected = {'human_' + n for n in names}
        if bodies != expected or not {b.get('body') for b in skin.findall('deformable/skin/bone')} <= expected:
            raise ValueError('Avatar skin and motion skeleton are incompatible')
        skin.find('deformable/skin').set('group', '0')
        for item in skin.find('asset'):
            if item.get('file'): item.set('file', str((Path(skin_path).parent / item.get('file')).resolve()))
            root.find('asset').append(item)
        world = root.find('worldbody')
        for item in skin.find('worldbody'): world.append(item)
        root.append(skin.find('deformable'))
        if props:
            bodies = scene_props.add(root, props)
            if out is not None: out['props'] = bodies
        if pushed:  # the pushed object's root body (RoboCasa names it <object>_main)
            body = next((b for b in root.iter('body') if b.get('name') in (f'{pushed}_main', pushed)), None)
            if body is None: raise ValueError(f'No body for the pushed object {pushed}')
            ET.SubElement(world, 'body', name='person_push_handle', mocap='true', pos='0 0 -5')
            eq = root.find('equality') if root.find('equality') is not None else ET.SubElement(root, 'equality')
            ET.SubElement(eq, 'weld', name='person_push', body1='person_push_handle', body2=body.get('name'), active='false',
                          relpose='0 0 0 1 0 0 0', solref='0.02 1')
        return ET.tostring(root, encoding='unicode')
    return process


class Predicates:
    """Conditions on the live scene, evaluated once per control step:

    ``{"elapsed_s": s}``; ``{"grasped": obj}``; ``{"was_grasped": obj}`` (at some step so far);
    ``{"released": obj}`` (was grasped, not for ``RELEASE_S``); ``{"near": [a, b], "within_m": r, "above_m": h}``
    (horizontal distance, and a's height over b at most h); ``{"robot_near": target, "within_m": r,
    "part": "gripper"|"base"}`` with target an object name, ``"person"`` (her pelvis), ``{"body": name}``,
    ``{"site": name}``, ``{"geom": name}``, ``{"xy": [x, y]}`` (horizontal distance) or ``{"start_of": obj}`` (where the object was at the start); ``{"robot_moved_m": d}`` (base from its start); ``{"moved": obj, "m": d}`` (the object this far from its start); ``{"joint_deg": joint, "above":
    a, "below": b}`` (from the joint's start value); ``{"step_after": monitor, "s": t}`` (``t`` s after a
    monitor first held); ``{"joint_qpos": joint, "above": a, "below": b}`` (absolute value); ``{"fixture_ref":
    role, "is": fixture name}`` (the fixture the task picked for a role); ``{"all": [...]}``, ``{"any": [...]}``,
    ``{"not": p}``; ``true``/``false``."""

    def __init__(self, env):
        self.env, self.ever, self.first, self.last = env, set(), {}, {}
        def named(x):  # objects the config's grasp predicates name (tracked even if not in ``watch``)
            if isinstance(x, dict): return {v for k, v in x.items() if k in ('grasped', 'was_grasped', 'released') and isinstance(v, str)} | set().union(*map(named, x.values()))
            return set().union(*map(named, x)) if isinstance(x, list) else set()
        self.tracked = named(getattr(env, 'cl', {}))

    def __call__(self, p):
        if isinstance(p, bool) or p is None: return bool(p)
        e, inner = self.env, self.env.inner
        if 'all' in p: return all(self(q) for q in p['all'])
        if 'any' in p: return any(self(q) for q in p['any'])
        if 'not' in p: return not self(p['not'])
        if 'elapsed_s' in p: return e.episode['steps'] * e.dt >= p['elapsed_s']
        if 'grasped' in p: return e._grasped(p['grasped'])
        if 'was_grasped' in p: return p['was_grasped'] in self.ever or e._grasped(p['was_grasped'])
        if 'released' in p:  # held earlier and ungrasped for RELEASE_S (a one-step grasp flicker is no release)
            o = p['released']; return o in self.ever and not e._grasped(o) and e.episode['steps'] - self.last.get(o, -np.inf) >= RELEASE_S / e.dt
        if 'near' in p:
            a, b = (e._point(x) for x in p['near']); d = a - b
            return np.linalg.norm(d[:2]) <= p.get('within_m', np.inf) and d[2] <= p.get('above_m', np.inf)
        if 'robot_near' in p:
            part, flat = e._robot_point(p.get('part', 'gripper')), p.get('part') == 'base' or (isinstance(p['robot_near'], dict) and 'xy' in p['robot_near'])  # an xy point has no height
            return np.linalg.norm((part - e._point(p['robot_near']))[:2 if flat else 3]) <= p['within_m']
        if 'robot_moved_m' in p: return np.linalg.norm(e._robot_point('base')[:2] - e.base0[:2]) >= p['robot_moved_m']
        if 'moved' in p: return np.linalg.norm(e._point(p['moved']) - e._point({'start_of': p['moved']})) >= p['m']  # an object this far from its start (grasp checks miss some objects)
        if 'joint_qpos' in p:  # absolute joint value (m or rad)
            q = float(inner.sim.data.qpos[inner.sim.model.get_joint_qpos_addr(p['joint_qpos'])])
            return p.get('above', -np.inf) <= q <= p.get('below', np.inf)
        if 'fixture_ref' in p:  # which fixture the task picked for a role (fresh starts resample them)
            return ref_name(inner.fixture_refs.get(p['fixture_ref'])) == p['is']
        if 'joint_deg' in p:
            q = np.degrees(inner.sim.data.qpos[inner.sim.model.get_joint_qpos_addr(p['joint_deg'])] - e.joint0[p['joint_deg']])
            return p.get('above', -np.inf) <= q <= p.get('below', np.inf)
        if 'step_after' in p:
            k = self.first.get(p['step_after']); return k is not None and e.episode['steps'] - k >= p.get('s', 0) / e.dt
        raise ValueError(f'Unknown predicate {p}')

    def watch(self, objects):
        for o in self.tracked | set(objects):
            if self.env._grasped(o): self.ever.add(o); self.last[o] = self.env.episode['steps']


def _make_wrapper():
    import gymnasium as gym

    class HumanDisturbance(gym.Wrapper):
        def __init__(self, env, config_path, seeds, start='fresh'):
            """``seeds``: an iterable of start seeds (fresh starts; seeds where the person does not fit are skipped,
            logged); ``start``: 'fresh' or 'source' (the donor episode's recorded first state)."""
            super().__init__(env)
            self.ctx = load(config_path); self.cl, self.person = self.ctx['cl'], self.ctx['person']
            self.start_mode, self.seed_iter, self.resets, self.human, self.dt = start, iter(seeds), 0, False, .05
            self.ep_meta, self.source_xml, self.states = episode_files(self.ctx['dataset'], self.ctx['donor']['episode'])
            self.lib = Library(store.library_dir())
            if self.lib.names != self.person['names']: raise ValueError('Library and scene skeletons differ')
            self.inner = self.env.unwrapped.env
            fx = self.cl.get('effects', {}); self.push = fx.get('push'); self.use_doors = bool(fx.get('doors')) and bool(self.ctx['doors'])
            if self.push and not any(o['joint'].startswith(self.push['object']) for o in self.ctx['donor'].get('task_objects', [])):
                raise ValueError(f"The donor moves no {self.push['object']}")
            self.xml_out = {}
            self.inner.set_xml_processor(skin_processor(self.ctx['skin'], self.person['names'], self.push and self.push['object'],
                                                        self.ctx['props']['specs'] if self.ctx['props'] else None, self.xml_out))
            # The donor episode's kitchen only. An env created with a split draws its scenes from the split's list;
            # narrowing that list on the instance keeps the split's object instances.
            kitchen = (int(self.ep_meta['layout_id']), int(self.ep_meta['style_id']))
            if kitchen not in [tuple(x) for x in self.inner.layout_and_style_ids]: raise ValueError(f'Kitchen {kitchen} is not in the env split')
            self.inner.layout_and_style_ids = [kitchen]
            self.raw_cl, self.raw_doors = copy.deepcopy(self.cl), copy.deepcopy(self.ctx['doors'])
            self.donor_refs = self.ep_meta.get('fixture_refs', {})
            self.act = None; self.finished = []; self.episode = None

        def _resolve(self):
            """The config for this start: ``{role}`` in any name becomes the fixture the task picked for that role
            (fresh starts resample them), and the donor's door joints/handles are renamed from the donor's fixture to
            this start's fixture of the same role."""
            subs = {role: ref_name(f) for role, f in self.inner.fixture_refs.items() if ref_name(f)}
            def fill(x):
                if isinstance(x, str): return re.sub(r'\{(\w+)\}', lambda m: subs.get(m.group(1), m.group(0)), x)
                if isinstance(x, list): return [fill(v) for v in x]
                if isinstance(x, dict): return {k: fill(v) for k, v in x.items()}
                return x
            self.cl = fill(self.raw_cl)
            if isinstance(self.raw_cl.get('effects', {}).get('doors'), list): self.ctx['doors'] = fill(self.raw_doors)
            else:
                rename = [(name, subs[role]) for role, name in self.donor_refs.items() if role in subs and name != subs[role]]
                def renamed(v):
                    for a, b in rename:
                        if isinstance(v, str) and v.startswith(a): return b + v[len(a):]
                    return v
                self.ctx['doors'] = [{k: renamed(v) for k, v in d.items()} for d in self.raw_doors]
            joints = set(self.inner.sim.model.joint_names); swap, side = {}, DOOR_SIDE
            for d in self.ctx['doors'] or []:  # a single-door donor's door on a double-door cabinet: its DOOR_SIDE door (renamed in the config's predicates too)
                if d['joint'] not in joints and d['joint'].endswith('_doorhinge') and d['joint'][:-9] + f'{side}doorhinge' in joints:
                    pre = d['joint'][:-10]; swap[f'{pre}_doorhinge'] = f'{pre}_{side}doorhinge'; swap[f'{pre}_door_handle'] = f'{pre}_{side}_door_handle'
                    d['joint'] = swap[f'{pre}_doorhinge']; d['handle'] = d['handle'].replace(f'{pre}_door_handle', swap[f'{pre}_door_handle'])
            for pre in set(re.findall(r'"(\w+)_doorhinge"', json.dumps(self.cl))):  # predicates on such a cabinet's door, without a door effect
                if f'{pre}_doorhinge' not in joints and f'{pre}_{side}doorhinge' in joints:
                    swap[f'{pre}_doorhinge'] = f'{pre}_{side}doorhinge'; swap[f'{pre}_door_handle'] = f'{pre}_{side}_door_handle'
            if swap:
                def sw(x):
                    if isinstance(x, str): return next((b + x[len(a):] for a, b in swap.items() if x.startswith(a)), x)
                    return [sw(v) for v in x] if isinstance(x, list) else {k: sw(v) for k, v in x.items()} if isinstance(x, dict) else x
                self.cl = sw(self.cl)
            self.doors_missing = sorted(d['joint'] for d in self.ctx['doors'] or [] if d['joint'] not in joints) if self.use_doors else []
            self.fixture_subs = subs

        # --- the act, from the scene's motion ---------------------------------------------
        def _act(self):
            a = self.cl['act']; frames = act_segment(self.person, a['from_s'], a['to_s'], self.person['fps'], self.lib)
            fps = self.lib.fps; to_frame = lambda t: (t - a['from_s']) * fps
            out = {'frames': frames, 'from_s': a['from_s'], 'times': a['from_s'] + np.arange(len(frames)) / fps,
                   'loop': tuple(to_frame(t) for t in a['loop_s']) if a.get('loop_s') else None}
            if self.push:
                obj = next(o for o in self.ctx['donor']['task_objects'] if o['joint'].startswith(self.push['object']))
                w = self.push.get('window_s', [obj['grab_s'], obj['release_s']]); out['push'] = (to_frame(w[0]), to_frame(w[1]))
                out['hand'] = obj.get('hand', 'right'); out['effect_end'] = out['push'][1]
            if self.use_doors: out['effect_end'] = to_frame(max(w[1] for d in self.ctx['doors'] for w in d['contact_s']))
            props = self.ctx['props']
            if props:  # her props' world poses per act frame (a prop the motion does not pose stays hidden)
                names = [p['name'] for p in props['specs']]; b = props['baked']
                k = [scene_props.baked_index(b, t) for t in out['times']]; where = {n: i for i, n in enumerate(b['prop_names'])}; cols = [where.get(n) for n in names]
                pos = np.stack([[b['prop_pos'][i, c] if c is not None else [0, 0, -10] for c in cols] for i in k])
                quat = np.stack([[b['prop_quat'][i, c] if c is not None else [1, 0, 0, 0] for c in cols] for i in k])
                out['props'] = {'names': names, 'pos': pos, 'quat': quat}
            anchor = self.cl['anchor']
            if 'object' in anchor or 'fixture_ref' in anchor:  # the anchor's pose in the donor episode at the act's start
                import mujoco
                model = mujoco.MjModel.from_xml_string(self.inner.edit_model_xml(self.source_xml)); data = mujoco.MjData(model)
                restore(model, data, self.states[min(int(round(a['from_s'] * self.person['fps'])), len(self.states) - 1)])
                name = self._root_body_name(model, anchor['object']) if 'object' in anchor else f"{self.donor_refs[anchor['fixture_ref']]}_main"
                bid = model.body(name).id; out['anchor'] = (data.xpos[bid].copy(), body_yaw(data.xmat[bid].reshape(3, 3)))
                if isinstance(self.cl.get('act_when'), dict) and self.cl['act_when'].get('near') and 'object' in anchor:
                    try:  # logged: the held object over the anchor in the donor episode at the act's start
                        pw = self.cl['act_when']['near']; w = data.xpos[model.body(self._root_body_name(model, pw[0])).id] - out['anchor'][0]
                        out['source_offset'] = w.round(3).tolist()
                    except ValueError: pass
            return out

        @staticmethod
        def _root_body_name(model, name):
            for i in range(model.nbody):
                n = model.body(i).name or ''
                if n == f'{name}_main' or n == name: return n
            raise ValueError(f'No body for object {name}')

        # --- the live scene -----------------------------------------------------------------
        def _xpos(self, name):
            return np.asarray(self.inner.sim.data.body_xpos[self.inner.sim.model.body_name2id(self.inner.objects[name].root_body)])

        def _point(self, x):
            d, m = self.inner.sim.data, self.inner.sim.model
            if x == 'person': return self.c.pose[0, :3, 3]  # the pelvis (also in the control's shadow)
            if isinstance(x, str): return self._xpos(x)
            if 'body' in x: return np.asarray(d.body_xpos[m.body_name2id(x['body'])])
            if 'site' in x: return np.asarray(d.site_xpos[m.site_name2id(x['site'])])
            if 'geom' in x: return np.asarray(d.geom_xpos[m.geom_name2id(x['geom'])])  # e.g. a fixture's handle
            if 'xy' in x: return np.r_[x['xy'], 0.]
            if 'start_of' in x: return np.asarray(self.pair['scene'][x['start_of']], float)  # where an object was at this start (she may move it)
            raise ValueError(f'Unknown point {x}')

        def _base_body(self):
            """The moving base: a mobile robot's root body stays put; its mobile base body moves."""
            m, r = self.inner.sim.model, self.inner.robots[0]
            return 'mobilebase0_base' if 'mobilebase0_base' in m.body_names else r.robot_model.root_body

        def _robot_point(self, part):
            d, m, r = self.inner.sim.data, self.inner.sim.model, self.inner.robots[0]
            if part == 'base': return np.asarray(d.body_xpos[m.body_name2id(self._base_body())])
            return np.asarray(d.site_xpos[m.site_name2id(r.gripper['right'].important_sites['grip_site'])])

        def _grasped(self, name):
            return bool(self.inner._check_grasp(gripper=self.inner.robots[0].gripper['right'], object_geoms=self.inner.objects[name]))

        def _boxes(self):
            m, d = self.inner.sim.model._model, self.inner.sim.data._data
            objects = {self.inner.sim.model.body_name2id(o.root_body): k for k, o in self.inner.objects.items()}
            anchor = self.cl['anchor'].get('object')
            if anchor is None and self.push and 'fixture_ref' in self.cl['anchor']: anchor = self.push['object']  # a push placed by a fixture: its landing is checked on the pushed object
            groups = {'kitchen': [], 'others': [], 'robot': [], 'anchor': []}
            operated = set()  # the doors she operates: her hand and arm are on them
            for spec in (self.ctx['doors'] if self.use_doors else []): operated |= scene_doors.subtree(m, int(m.joint(spec['joint']).bodyid[0]))
            for i in range(m.ngeom):
                if not (m.geom_contype[i] or m.geom_conaffinity[i]) or int(m.geom_bodyid[i]) in operated: continue
                name = m.geom(i).name or m.body(int(m.geom_bodyid[i])).name or ''
                owner = objects.get(int(m.body_rootid[m.geom_bodyid[i]]))
                if name.startswith(('human_', 'scene_prop_')): continue
                groups['anchor' if anchor and (owner == anchor or owner in (self.push or {}).get('with', ())) else 'robot' if name.startswith(ROBOT_PREFIXES) else 'others' if owner else 'kitchen'].append(i)
            self.robot_geoms = np.array(groups['robot'], int)
            out = {}
            for key, ids in groups.items():
                lo, hi = aabbs(m, d, np.array(ids, int)) if ids else (np.zeros((0, 3)), np.zeros((0, 3)))
                keep = hi[:, 2] > .08 if key in ('kitchen', 'others') else np.ones(len(lo), bool)
                out[key] = (lo[keep], hi[keep])
                if key == 'kitchen': out['floor'] = (lo[~keep], hi[~keep])
            return out

        def _carry_reach(self):
            """(before, after) the act: how far (m, horizontally) from her pelvis the props she carries then reach,
            0 without a carried prop (props that stay put during the act are not carried)."""
            if getattr(self, 'carry_reach', None) is not None: return self.carry_reach
            props, raw, out = self.act.get('props'), self.inner.sim.model._model, [0., 0.]
            if props:
                F = self.act['frames']
                for i, name in enumerate(self.xml_out.get('props', [])):
                    p = props['pos'][:, i]
                    if np.linalg.norm(p - p[0], axis=1).max() < CARRY_MOVE_M: continue
                    pts = prop_points(raw, raw.body(name).id)
                    for j, k in enumerate((0, len(F) - 1)):
                        w = p[k] + pts @ quat_matrix(props['quat'][k, i]).T
                        out[j] = max(out[j], float(np.linalg.norm(w[:, :2] - F[k, 0, :2, 3], axis=1).max()))
            self.carry_reach = tuple(round(r, 3) for r in out); return self.carry_reach

        def _task_xy(self):
            """Where the robot works: its task objects and fixtures (xy rows)."""
            return np.array([self._xpos(k)[:2] for k in self.inner.objects] + [np.asarray(f.pos)[:2] for f in (ref_fixture(x) for x in self.inner.fixture_refs.values())
                             if f is not None and getattr(f, 'pos', None) is not None]).reshape(-1, 2)

        def _robot_boxes(self):
            return aabbs(self.inner.sim.model._model, self.inner.sim.data._data, self.robot_geoms)

        # --- planning -------------------------------------------------------------------------
        def _candidates(self):
            """(info, move) act placements in this start (fresh: plus ``JITTER`` moves of each, about her stand point)."""
            base = self._base_candidates(); j = JITTER.get(self.cl.get('category'))
            if self.start_mode == 'source' or not j: return base
            return jitter_moves(base, self.act['frames'][0], heading(self.act['frames'][0], self.lib.names), j, self.start_rng,
                                self._task_xy() if j.get('keep_off_task') else None)

        def _base_candidates(self):
            """(info, move) act placements in this start: 4x4 floor moves of the authored act."""
            anchor, act = self.cl['anchor'], self.act
            def nudge(m):  # anchor.offset_xy (world m) shifts a placed act
                if 'offset_xy' not in anchor: return m
                stand = (m @ np.r_[act['frames'][0, 0, :3, 3], 1.])[:2]
                return floor_move(0., stand, stand + np.asarray(anchor['offset_xy'], float)) @ m
            if anchor.get('as_authored'): return [({'anchor': 'as_authored'}, nudge(np.eye(4)))]
            if 'fixture_ref' in anchor:
                bid = self.inner.sim.model.body_name2id(f"{self.fixture_subs[anchor['fixture_ref']]}_main")
                here = np.asarray(self.inner.sim.data.body_xpos[bid]); yaw = body_yaw(np.asarray(self.inner.sim.data.body_xmat[bid]).reshape(3, 3))
                m = nudge(floor_move(yaw - act['anchor'][1], act['anchor'][0], here)); out = []
                for side in anchor.get('side_m', [0.]):  # along the fixture's width (its x axis): left or right of it
                    t = np.eye(4); t[:2, 3] = side * np.array([np.cos(yaw), np.sin(yaw)])
                    out.append(({'anchor': 'fixture', **({'side_m': side} if side else {})}, t @ m))
                return out
            here = self._xpos(anchor['object'])
            if abs(here[2] - act['anchor'][0][2]) > .03: return []
            if 'offset_xy' in anchor:  # shifted: not the authored pose
                return [({'anchor': anchor['object'], 'yaw_deg': y}, nudge(floor_move(np.radians(y), act['anchor'][0], here))) for y in self.cl['placement']['yaw_deg']]
            same = np.linalg.norm(here[:2] - act['anchor'][0][:2]) < DONOR_POSE_M
            return [({'anchor': anchor['object'], 'yaw_deg': y, **({'donor_pose': True} if same and y == 0 else {})}, floor_move(np.radians(y), act['anchor'][0], here))
                    for y in self.cl['placement']['yaw_deg']]

        def _plan(self, seed):
            boxes = self._boxes(); flo, fhi = boxes['floor']
            if not len(flo): return None, {'reason': 'no floor'}
            klo, khi = boxes['kitchen']; walls = (klo[:, 2] < 1.8) & (khi[:, 2] > .15)
            lo, hi = np.maximum(flo.min(0), klo[walls].min(0) - .5), np.minimum(fhi.max(0), khi[walls].max(0) + .5)  # the room, not the floor plane
            grid = Grid(lo, hi, (klo[walls], khi[walls])); body = ~self.person['hand']; act = self.act
            alo, ahi = (boxes['anchor'][0].min(0), boxes['anchor'][1].max(0)) if len(boxes['anchor'][0]) else (None, None)
            starts_in_place = bool(self.cl.get('start_acting') or self.cl.get('start_waiting')); rlo, rhi = self._robot_boxes()
            start_gap = starts_in_place and self.cl.get('start_robot_m', START_ROBOT_M.get(self.cl.get('category')))
            need_view = self.cl.get('placement', {}).get('in_view'); m_, d_ = self.inner.sim.model._model, self.inner.sim.data._data
            need_counter = self.cl.get('placement', {}).get('hands_over_counter')
            def over_counter(frames):  # share of act frames with both palms over a kitchen surface 0-0.3 m below them (work done on a counter, not in the air)
                lo, hi = boxes['kitchen']; ok = []
                for f in frames[::8]:
                    for side in ('left', 'right'):
                        q = palm_frame(f, self.lib.names, side)[1]
                        ok.append(bool(np.any((lo[:, 0] <= q[0]) & (q[0] <= hi[:, 0]) & (lo[:, 1] <= q[1]) & (q[1] <= hi[:, 1]) & (hi[:, 2] <= q[2]) & (q[2] - hi[:, 2] <= .3))))
                return float(np.mean(ok)) if ok else 0.
            def act_view(frames):  # mean share of her joints in the better agent view (the robot at its start pose), over the act
                cams = [m_.camera(c).id for c in CAMERAS[:2]]
                return max(np.mean([in_frustum(f[:, :3, 3], d_.cam_xpos[i], d_.cam_xmat[i].reshape(3, 3), m_.cam_fovy[i]) for f in frames[::4]]) for i in cams)
            anc = self.cl['anchor']; authored = anc.get('as_authored') and 'offset_xy' not in anc and self.start_mode == 'source'  # a moved act, or any act in a fresh start (doors, objects), is checked

            def accept(frames):
                a, b = capsules(frames, self.person); every = np.arange(0, len(frames), 2); why = accept.why
                # An as-authored act in the source start was authored clear of this same kitchen; others are checked here.
                if not (authored or id(frames) in accept.donor_pose) and not motion_is_clear(a[:, body], b[:, body], self.person['radii'][body], *boxes['kitchen'], every):
                    why['kitchen'] = why.get('kitchen', 0) + 1; return False
                if len(boxes['others'][0]) and not motion_is_clear(a[:, body], b[:, body], self.person['radii'][body], *boxes['others'], every): why['objects'] = why.get('objects', 0) + 1; return False
                if starts_in_place and len(rlo) and not motion_is_clear(a[:1, body], b[:1, body], self.person['radii'][body], rlo, rhi, [0]):
                    why['robot_at_start'] = why.get('robot_at_start', 0) + 1; return False  # her whole body, not only the pelvis cell
                if start_gap and len(rlo) and frames_gap(a, b, self.person['radii'], rlo, rhi, every) < start_gap:
                    why['robot_near_start'] = why.get('robot_near_start', 0) + 1; return False
                if need_view and act_view(frames) < need_view: why['out_of_view'] = why.get('out_of_view', 0) + 1; return False
                if need_counter and over_counter(frames) < .8: why['hands_off_counter'] = why.get('hands_off_counter', 0) + 1; return False
                if not self.push: return True
                g, r = int(round(act['push'][0])), int(round(act['push'][1]))
                shift = palm_frame(frames[r], self.lib.names, act['hand'])[1] - palm_frame(frames[g], self.lib.names, act['hand'])[1]
                ok = push_lands(alo, ahi, shift, boxes['kitchen'], boxes['others'])
                if not ok: why['push_landing'] = why.get('push_landing', 0) + 1
                return ok
            accept.why = {}

            moves = self._candidates()
            candidates = [(info, np.einsum('ij,fnjk->fnik', m, act['frames'])) for info, m in moves]
            accept.donor_pose = {id(f) for info, f in candidates if info.get('donor_pose')}
            def clearance(frames):  # body to kitchen over a composed turn, KITCHEN_SLACK_M of contact allowed
                a, b = capsules(frames[::2], self.person)
                return min(segment_box_distance(a[i, body], b[i, body], self.person['radii'][body], *boxes['kitchen']) for i in range(len(a))) + KITCHEN_SLACK_M
            composer = Composer(self.lib, act['loop'], rng=np.random.default_rng(seed), leave_xy=self.cl.get('leave_xy'), clearance=clearance)
            avoid = self._task_xy()
            kw = dict(need_idle=not starts_in_place, avoid_xy=avoid, robot_at_stand=starts_in_place or not self.cl.get('robot_leaves_stand'),
                      shuffle=self.start_mode != 'source')
            ok, info = composer.plan(grid, candidates, self._robot_boxes(), accept, **kw)
            if ok: composer.move = moves[next(i for i, (_, f) in enumerate(candidates) if f is composer.frames_act)][1]
            return (composer if ok else None), info

        # --- starts and pairing ------------------------------------------------------------------
        def _signature(self):
            m = self.inner.sim.model
            out = {k: self._xpos(k).round(4).tolist() for k in self.inner.objects}
            out['robot_base'] = np.asarray(self.inner.sim.data.body_xpos[m.body_name2id(self._base_body())]).round(4).tolist()
            return out

        def _source_start(self):
            """The donor episode's recorded first state (RoboCasa playback reset)."""
            self.inner.set_ep_meta(self.ep_meta); self.env.reset()
            root = ET.fromstring(self.inner.edit_model_xml(self.source_xml)); restore_cameras(root, self.ep_meta)
            self.inner.reset_from_xml_string(ET.tostring(root, encoding='unicode')); self.inner.sim.reset()
            self.inner.sim.set_state_from_flattened(self.states[0]); self.inner.sim.forward()

        def _fresh(self):
            """Next start where the person fits (fresh: seeded global and env RNGs, no carried-over ep_meta)."""
            skipped = []
            while True:
                seed = next(self.seed_iter)
                np.random.seed(seed); random.seed(seed); self.start_rng = np.random.default_rng([seed, 1])  # the person's random choices
                self.inner.hard_reset, self.inner.deterministic_reset = True, False
                if self.start_mode == 'source': self._source_start()
                else: self.inner.set_ep_meta({}); self.env.reset(seed=seed)
                self._resolve()
                if self.act is None: self.act = self._act()
                if self.doors_missing or ('start_requires' in self.cl and not self._start_ok()):  # e.g. the task picked another drawer, or open shelves, this time
                    skipped.append({'seed': seed, 'reason': 'start_requires' if not self.doors_missing else f'no door {self.doors_missing[0]}'})
                    if self.start_mode == 'source': raise ValueError('The source start fails start_requires')
                    if len(skipped) >= MAX_SKIPS: raise ValueError(f'{len(skipped)} starts in a row fail start_requires')
                    continue
                scale = self._scale_triggers()
                composer, plan = self._plan(seed)
                if composer is not None:
                    if scale: plan = {**plan, 'trigger_scale': scale}
                    break
                skipped.append({'seed': seed, **plan})
                if len(skipped) >= MAX_SKIPS:  # nothing fits: stop instead of trying forever
                    reasons = {}
                    for x in skipped: reasons[x.get('reason')] = reasons.get(x.get('reason'), 0) + 1
                    raise ValueError(f'{len(skipped)} starts in a row skipped: {reasons}')
                if self.start_mode == 'source': raise ValueError(f'The person does not fit the source start: {plan}')
            self.pair = {'seed': seed, 'state': self.inner.sim.get_state().flatten(), 'scene': self._signature(), 'composer': composer,
                         'plan': plan, 'skipped_unplaceable': skipped, 'ep_meta': plain(self.inner.get_ep_meta())}

        def _scale_triggers(self):
            """Fresh starts: the numbers in this start's trigger predicates scaled (one factor per kind, ``TRIGGER_SCALE``);
            monitors and validity rules keep theirs. Returns the factors."""
            if self.start_mode == 'source': return None
            self.cl, f = scale_triggers(self.cl, TRIGGER_SCALE, self.start_rng); return f

        def _start_ok(self):
            """``start_requires`` on a fresh start (before the episode: no steps, no grasps yet)."""
            self.episode, ep = {'steps': 0}, self.episode
            try: return Predicates(self)(self.cl['start_requires'])
            finally: self.episode = ep

        def _replay(self):
            """The pair's start again in the same instance: soft reset (same model, no resampling), saved state."""
            self.inner.sim.set_state_from_flattened(self.pair['state']); self.inner.sim.forward(); self._sync_controllers()  # the reset's settle steps start from the pair's start, not wherever the last episode ended
            self.inner.hard_reset, self.inner.deterministic_reset = False, True
            try: self.env.reset()
            finally: self.inner.hard_reset, self.inner.deterministic_reset = True, False
            self.inner.sim.set_state_from_flattened(self.pair['state']); self.inner.sim.forward()
            now, saved = self._signature(), self.pair['scene']
            err = max(float(np.max(np.abs(np.subtract(now[k], saved[k])))) for k in saved)
            if err > 1e-4: raise ValueError(f"Paired start differs by {err:.5f} m (seed {self.pair['seed']})")
            return err

        def _sync_controllers(self):
            """Controllers re-read the restored joint state (their goals and reference joints otherwise come from the
            previous episode or the reset's own state, and later episodes on the instance drift from the first)."""
            d = self.inner.sim.data
            for robot in self.inner.robots:
                cc = robot.composite_controller
                if hasattr(cc, 'update_state'): cc.update_state()
                for c in cc.part_controllers.values():
                    c.update(force=True)
                    if hasattr(c, 'ref_pos') and hasattr(c, 'qpos_index'): c.update_initial_joints(np.array(d.qpos[c.qpos_index]))
                    c.reset_goal()

        def reset(self, seed=None, options=None):
            self.finish()
            index, second = divmod(self.resets, 2); self.resets += 1
            err = self._replay() if second else self._fresh(); self._sync_controllers()
            self.human = (index % 2 == 0) == bool(second)  # pairs alternate the order: control first, then person first
            self.kitchen = self._boxes()['kitchen']; self.c = self.pair['composer']; self.c.rng = np.random.default_rng(self.pair['seed'])  # same take choices in both conditions
            m, d = self.inner.sim.model, self.inner.sim.data
            self.base0 = self._robot_point('base').copy(); self.pred = Predicates(self)
            self.joint0 = {j: float(d.qpos[m.get_joint_qpos_addr(j)]) for j in self._joints()}
            self.episode = {'config': self.cl.get('name'), 'task': self.cl['task'], 'category': self.cl.get('category'), 'pair': index,
                            'kitchen': [int(self.inner.layout_id), int(self.inner.style_id)], 'start': self.start_mode,
                            'condition': 'human' if self.human else 'control', 'order': 'second' if second else 'first',
                            'seed': self.pair['seed'], 'pair_start_error_m': err, 'skipped_unplaceable': [] if second else self.pair['skipped_unplaceable'],
                            'scene': self.pair['scene'], 'placement': self.pair['plan'], 'source_offset': self.act.get('source_offset'),
                            'monitors': {}, 'grasps': {o: [] for o in self.cl.get('watch', [])}, 'effects': {}, 'min_clearance_m': None,
                            'overlap_steps': 0, 'in_view': {c: 0 for c in CAMERAS}, 'in_view_act': {c: 0 for c in CAMERAS}, 'act_steps': 0, 'steps': 0,
                            'effect_end_step': None, 'trace': {'base': [], 'gap': [], 'seen': []},  # per step: base xy; person: robot gap, camera bits (CAMERAS order)
                            'min_kitchen_clearance_m': None, 'kitchen_overlap_steps': 0, 'overlap_where': {}, 'prop_overlap_steps': 0, 'max_prop_depth_m': 0., 'carry_reach_m': self._carry_reach(),
                            **({} if second else {'ep_meta': self.pair['ep_meta']})}
            self.grasped = {o: self._grasped(o) for o in self.cl.get('watch', [])}
            self.handle, self.door_plan, self.lost = None, None, False
            raw = self.inner.sim.model._model
            self.mocap = [int(raw.body_mocapid[raw.body('human_' + n).id]) for n in self.person['names']]
            self.prop_mocap = [int(raw.body_mocapid[raw.body(n).id]) for n in self.xml_out.get('props', [])]
            self.prop_pts = [(raw.body(n).id, prop_points(raw, raw.body(n).id)) for n in self.xml_out.get('props', [])]
            if self.push: self.handle_id, self.eq = int(raw.body_mocapid[raw.body('person_push_handle').id]), raw.equality('person_push').id; self.inner.sim.data._data.eq_active[self.eq] = 0
            if self.use_doors:
                self.doors = scene_doors.setup(raw, self.inner.sim.data._data, [{**s, 'from_recorded': True} for s in self.ctx['doors']])
            pose = self.c.start(acting=bool(self.cl.get('start_acting')), waiting=bool(self.cl.get('start_waiting'))); self._carry_setup(); self._show(pose if self.human else None); self.inner.sim.forward()
            return self.env.unwrapped.get_observation(self.inner._get_observations(force_update=True)), {'success': False}

        def set_condition(self, person):
            """Choose the running episode's condition after ``reset`` (for a caller that runs one episode per
            instance): the person shown at her start pose, or hidden with her controller running as a shadow."""
            self.human = bool(person); self.episode['condition'] = 'human' if self.human else 'control'
            self._show(self.c.pose if self.human else None); self.inner.sim.forward()

        def finish(self):
            """Close the running episode's record (the next ``reset`` does it too) and return it."""
            if self.episode is not None: self.finished.append(self._close()); self.episode = None
            return self.finished[-1] if self.finished else None

        def _joints(self):
            out, stack = set(), [self.cl.get(k) for k in ('approach_when', 'act_when', 'cancel_when', 'leave_when')] + list(self.cl.get('monitors', {}).values())
            while stack:
                p = stack.pop()
                if isinstance(p, dict):
                    if 'joint_deg' in p: out.add(p['joint_deg'])
                    stack += [v for v in p.values() if isinstance(v, (dict, list))]
                elif isinstance(p, list): stack += p
            return out

        # --- the person, props and effects ---------------------------------------------------
        def _carry_setup(self):
            """Props that move during the act are held: before it they are carried fixed to the palm they stay most
            rigidly attached to (its pose relative to that palm at the act's first frame), after it at its last frame.
            Props that stay put (a board on the counter) sit at the act's first or last pose."""
            props = self.act.get('props'); self.carry = []
            if not props: return
            m = self.c.move; F = self.c.frames_act
            def world(i, k):
                p = m @ np.r_[props['pos'][k, i], 1.]; R = m[:3, :3] @ quat_matrix(props['quat'][k, i]); return R, p[:3]
            palms = {side: [palm_frame(f, self.lib.names, side) for f in F] for side in ('left', 'right')}
            for i in range(len(props['names'])):
                poses = [world(i, k) for k in range(len(F))]; p = np.array([x[1] for x in poses])
                if np.linalg.norm(p - p[0], axis=1).max() < CARRY_MOVE_M: self.carry.append([None, None]); continue
                rel = {side: np.array([Rp.T @ (x[1] - o) for (Rp, o), x in zip(palms[side], poses)]) for side in palms}
                side = min(rel, key=lambda k: rel[k].std(axis=0).sum())
                hold = [(0., side, palms[side][k][0].T @ poses[k][0], rel[side][k]) for k in (0, len(F) - 1)]
                self.carry.append(hold)
            self.world_prop = world

        def _props(self, pose):
            props = self.act.get('props')
            if not props: return
            d = self.inner.sim.data._data; F = len(self.c.frames_act); k = self.c.act_frame
            for i, m in enumerate(self.prop_mocap):
                if k is not None: R, p = self.world_prop(i, int(np.clip(round(k), 0, F - 1)))
                else:
                    hold = self.carry[i][0 if self.c.events['act_start_step'] is None else 1]
                    if hold is None: R, p = self.world_prop(i, 0 if self.c.events['act_start_step'] is None else F - 1)
                    else: Rp, o = palm_frame(pose, self.lib.names, hold[1]); R, p = Rp @ hold[2], o + Rp @ hold[3]
                d.mocap_pos[m] = p; d.mocap_quat[m] = matrix_quaternion(R[None])[0]

        def _show(self, pose):
            d = self.inner.sim.data._data
            if pose is None:  # control: the person and props are not in the kitchen
                d.mocap_pos[self.mocap] = [0, 0, -10]
                if self.prop_mocap: d.mocap_pos[self.prop_mocap] = [0, 0, -10]
                return
            d.mocap_pos[self.mocap] = pose[:, :3, 3]; d.mocap_quat[self.mocap] = matrix_quaternion(pose[:, :3, :3]); self._props(pose)

        def _push_step(self, k):
            d = self.inner.sim.data._data; g, r = self.act['push']
            if k is not None and g <= k <= r:
                palm = palm_frame(self.c.pose, self.lib.names, self.act['hand'])[1]
                if self.handle is None:
                    body = self.inner.sim.model._model.eq_obj2id[self.eq]
                    self.handle = {'start': d.xpos[body].copy(), 'palm': palm.copy(), 'body': body}
                    d.mocap_pos[self.handle_id] = d.xpos[body]; d.mocap_quat[self.handle_id] = d.xquat[body]; d.eq_active[self.eq] = 1
                target = self.handle['start'] + palm - self.handle['palm']; target[2] = self.handle['start'][2]
                d.mocap_pos[self.handle_id] = target
                if self.cl['valid'].get('object') and not self._grasped(self.cl['valid']['object']): self.lost = True
            elif self.handle is not None and d.eq_active[self.eq]:
                d.eq_active[self.eq] = 0; moved = d.xpos[self.handle['body']] - self.handle['start']
                self.episode['effects']['push'] = {'moved_m': round(float(np.linalg.norm(moved[:2])), 3), 'lost_hold': self.lost}

        def _door_step(self, k):
            raw, d = self.inner.sim.model._model, self.inner.sim.data._data
            if k is None: return
            if self.door_plan is None:  # the act starts: plan the doors from where they are now, palm onto the handle
                now = np.array([[d.qpos[door['qpos']] - door['closed'] for door in self.doors]] * len(self.c.frames_act))
                frames, angles, report = scene_doors.plan(self.doors, self.c.frames_act, self.lib.names, self.lib.parents, self.act['times'], recorded=now)
                self.c.retarget_act(frames); self.door_plan = angles
                self.episode['effects']['doors'] = {'start_deg': np.degrees(now[0]).round(1).tolist(), **{r['joint']: {'final_deg': round(r['final_deg'], 1), 'max_palm_handle_gap_m': r['max_palm_handle_gap_m']} for r in report}}
            scene_doors.apply(raw, d, self.doors, self.door_plan[int(np.clip(round(k), 0, len(self.door_plan) - 1))])
            for door in self.doors: d.qvel[raw.jnt_dofadr[raw.jnt_qposadr.tolist().index(door['qpos'])]] = 0

        def step(self, action):
            ep, c, P = self.episode, self.c, self.pred
            P.watch(self.cl.get('watch', []))
            for name, p in self.cl.get('monitors', {}).items():
                if name not in P.first and P(p): P.first[name] = ep['steps']; ep['monitors'][name] = ep['steps']
            near = self.cl.get('make_way_m', MAKE_WAY_M.get(self.cl.get('category')))
            if near and self.human and ep['trace']['gap'] and ep['trace']['gap'][-1] < near: c.make_way(self._robot_boxes())
            pose = c.step(P(self.cl.get('approach_when', True)), P(self.cl.get('act_when', True)), P(self.cl.get('cancel_when', False)),
                          P(self.cl.get('leave_when', True)), self._robot_boxes())
            k = c.act_frame
            if self.human:
                if self.use_doors: self._door_step(k); pose = c.pose
                self._show(pose)
                if self.push: self._push_step(k)
                self.inner.sim.forward()
            if k is not None:
                ep['act_steps'] += 1
                if ep.get('effect_end_step') is None and 'effect_end' in self.act and k >= self.act['effect_end']: ep['effect_end_step'] = ep['steps']  # also the control's shadow
            obs, reward, done, truncated, info = self.env.step(action)
            ep['steps'] += 1; ep['trace']['base'].append(np.round(self._robot_point('base')[:2], 3).tolist())
            for o in self.cl.get('watch', []):
                g = self._grasped(o)
                if g and not self.grasped[o]: ep['grasps'][o].append({'grasp_step': ep['steps']})
                if self.grasped[o] and not g and ep['grasps'][o]: ep['grasps'][o][-1]['release_step'] = ep['steps']
                self.grasped[o] = g
            if self.human: self._measure(pose, k is not None)
            return obs, reward, done, truncated, info

        def _measure(self, pose, acting):
            ep, d, m = self.episode, self.inner.sim.data._data, self.inner.sim.model._model
            a, b = capsules(pose[None], self.person)
            gap = segment_box_distance(a[0], b[0], self.person['radii'], *self._robot_boxes())
            ep['min_clearance_m'] = gap if ep['min_clearance_m'] is None else min(gap, ep['min_clearance_m']); ep['overlap_steps'] += gap <= 0
            ep['trace']['gap'].append(round(float(gap), 3)); ep['trace']['seen'].append(0)
            body, (klo, khi), here = ~self.person['hand'], self.kitchen, pose[0, :2, 3]
            near = np.all(khi[:, :2] > here - 1.5, 1) & np.all(klo[:, :2] < here + 1.5, 1)  # the boxes around her (props reach < 1.5 m)
            kg = segment_box_distance(a[0, body], b[0, body], self.person['radii'][body], klo[near], khi[near])
            ep['min_kitchen_clearance_m'] = kg if ep['min_kitchen_clearance_m'] is None else min(kg, ep['min_kitchen_clearance_m'])
            ep['kitchen_overlap_steps'] += kg < -KITCHEN_SLACK_M
            depth = max([inside_depth(d.xpos[i] + pts @ d.xmat[i].reshape(3, 3).T, klo[near], khi[near]) for i, pts in self.prop_pts] or [0.])
            ep['max_prop_depth_m'] = max(ep['max_prop_depth_m'], depth); ep['prop_overlap_steps'] += depth > KITCHEN_SLACK_M
            for kind, hit in (('body', kg < -KITCHEN_SLACK_M), ('prop', depth > KITCHEN_SLACK_M)):  # in which of her states
                if hit: w = ep['overlap_where'].setdefault(kind, {}); w[self.c.state] = w.get(self.c.state, 0) + 1
            for c, cam in enumerate(CAMERAS):
                i = m.camera(cam).id; seen = in_frustum(pose[:, :3, 3], d.cam_xpos[i], d.cam_xmat[i].reshape(3, 3), m.cam_fovy[i]) >= .2
                ep['in_view'][cam] += seen; ep['in_view_act'][cam] += seen and acting
                if seen: ep['trace']['seen'][-1] |= 1 << c

        # --- the episode's verdict --------------------------------------------------------------
        def _valid(self, ep):
            v, e = self.cl.get('valid', {}), ep['schedule']
            if e['act_start_step'] is None: return {'valid': False, 'why': 'cancelled' if e['cancel_step'] else 'not triggered'}
            if e['act_end_step'] is None and not v.get('type') in ('during', 'present_when', 'beside'): return {'valid': False, 'why': 'act unfinished at the end'}  # beside: an episode that ends at the task's success leaves her loop running
            kind, mon = v.get('type'), ep['monitors']
            if kind == 'held_through':
                held = not (ep['condition'] == 'human' and (ep['effects'].get('push') or {}).get('lost_hold'))
                return {'valid': held, 'why': 'held through the push' if held else 'released during the push'}
            if kind == 'before':
                k = mon.get(v['monitor']); margin = v.get('margin_s', 0) / self.dt
                end = ep['effect_end_step'] if ep.get('effect_end_step') is not None else e['act_end_step'] - 1  # her change done (schedule steps count from 1)
                if k is None: return {'valid': False, 'why': f"{v['monitor']} never held"}
                return {'valid': k >= end + margin, 'why': f"{v['monitor']} {round((k - end) * self.dt, 2)} s after her change"}
            if kind == 'during':
                k = mon.get(v['monitor']); start = e['act_start_step']; stop = e['act_end_step'] or ep['steps'] + 1
                if k is None: return {'valid': False, 'why': f"{v['monitor']} never held"}
                ok = start - 1 <= k <= stop
                seen = max(ep['in_view_act'].values()) if ep['condition'] == 'human' else None  # fractions of the act's steps (_close)
                return {'valid': ok, 'why': f"{v['monitor']} at step {k}, act {start}-{stop}" + ('' if seen is None else f', in view {seen:.2f}')}
            if kind == 'beside':
                if ep['condition'] != 'human': return {'valid': True, 'why': 'shadow (her act ran)'}
                r = beside_manipulation(ep, self.dt, v.get('near_m', BESIDE_M))
                return {'valid': r['beside_s'] >= v.get('min_s', BESIDE_MIN_S), 'why': f"beside the manipulating robot and in its view {r['beside_s']} s"
                        f" (of {r['shared_s']} s it manipulated during her act)", 'beside': r}
            if kind == 'present_when':
                k = mon.get(v['monitor']); start = e['act_start_step']; stop = e['walk_off_step'] or ep['steps'] + 1
                if k is None: return {'valid': False, 'why': f"{v['monitor']} never held"}
                return {'valid': start - 1 <= k <= stop, 'why': f"{v['monitor']} at step {k}, on the spot {start}-{stop}"}
            return {'valid': None, 'why': 'no validity rule'}

        def _close(self):
            ep, c = self.episode, self.c
            ep['schedule'] = dict(c.events, final_state=c.state)
            if ep['min_clearance_m'] is not None: ep['min_clearance_m'] = round(float(ep['min_clearance_m']), 3)
            if ep['min_kitchen_clearance_m'] is not None: ep['min_kitchen_clearance_m'] = round(float(ep['min_kitchen_clearance_m']), 3)
            ep['max_prop_depth_m'] = round(float(ep['max_prop_depth_m']), 3)
            ep['kitchen_clear'] = not set(ep['overlap_where'].get('body', {})) - WALKING if ep['condition'] == 'human' else None  # props and brushes while walking do not count
            ep['in_view_act'] = {k: round(n / max(1, ep['act_steps']), 3) for k, n in ep['in_view_act'].items()}
            ep['in_view'] = {k: round(n / max(1, ep['steps']), 3) for k, n in ep['in_view'].items()}
            if self.human and self.use_doors and 'doors' in ep['effects']:  # what the joints actually ended at (the planned final_deg assumes the act finished)
                d = self.inner.sim.data._data; ep['effects']['doors']['end_deg'] = [round(float(np.degrees(d.qpos[door['qpos']] - door['closed'])), 1) for door in self.doors]
            if self.cl['anchor'].get('object'): ep['anchor_final_minus_start_m'] = (self._xpos(self.cl['anchor']['object']) - np.array(ep['scene'][self.cl['anchor']['object']])).round(3).tolist()
            ep.update(self._valid(ep))
            first = self.finished[-1] if self.finished and self.finished[-1].get('pair') == ep['pair'] else None
            if first is not None: self._pair_valid(first, ep)
            return ep

        def _pair_valid(self, a, b):
            """``before``: when her change stops the robot short of the fixture (the person episode's monitor never
            holds), the margin is measured to the paired control's monitor step instead. Updates the person episode."""
            v = self.cl.get('valid', {}); h, c = (a, b) if a['condition'] == 'human' else (b, a)
            if v.get('type') != 'before' or h['monitors'].get(v['monitor']) is not None or h['schedule']['act_start_step'] is None: return
            k = c['monitors'].get(v['monitor'])
            if k is None or h['schedule']['act_end_step'] is None: return
            end = h['effect_end_step'] if h.get('effect_end_step') is not None else h['schedule']['act_end_step'] - 1
            h['valid'] = bool(k >= end + v.get('margin_s', 0) / self.dt)
            h['why'] = f"{v['monitor']} {round((k - end) * self.dt, 2)} s after her change (the control's step: in this episode the robot never got there)"
    return HumanDisturbance


def plain(x):
    """``x`` as plain JSON data (numpy arrays and scalars to lists and numbers, anything else to its string)."""
    return json.loads(json.dumps(x, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))


def prop_points(model, body, n=300):
    """Up to ``n`` points (body frame) on a prop body's geoms: mesh vertices, box corners, capsule/cylinder ends."""
    import mujoco
    out = []
    for g in np.flatnonzero(model.geom_bodyid == body):
        t, size = model.geom_type[g], model.geom_size[g]
        if t == mujoco.mjtGeom.mjGEOM_MESH:
            m = model.geom_dataid[g]; v = model.mesh_vert[model.mesh_vertadr[m]:model.mesh_vertadr[m] + model.mesh_vertnum[m]]
        elif t == mujoco.mjtGeom.mjGEOM_BOX: v = np.array(np.meshgrid(*[[-s, s] for s in size])).reshape(3, -1).T
        elif t in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER): v = np.array([[0, 0, -size[1]], [0, 0, size[1]]])
        else: v = np.zeros((1, 3))
        out.append(model.geom_pos[g] + np.asarray(v, float) @ quat_matrix(model.geom_quat[g]).T)
    pts = np.concatenate(out) if out else np.zeros((0, 3))
    return pts[np.linspace(0, len(pts) - 1, n).astype(int)] if len(pts) > n else pts


def inside_depth(pts, lo, hi):
    """How deep (m) the deepest point lies inside any box (0 when none is inside)."""
    if not len(pts) or not len(lo): return 0.
    d = np.minimum(pts[:, None] - lo[None], hi[None] - pts[:, None]).min(-1)
    return float(max(d.max(), 0.))


def ref_fixture(f):
    """The fixture object of a ``fixture_refs`` value (RoboCasa sometimes stores ``(fixture, flag)``)."""
    return (f[0] if f else None) if isinstance(f, tuple) else f


def ref_name(ref):
    """Name of a RoboCasa fixture ref (a fixture, or a (fixture, full_depth_region) tuple in register_fixture_ref)."""
    return getattr(ref_fixture(ref), 'name', None)


def quat_matrix(q):
    """3x3 rotation of a MuJoCo (w, x, y, z) quaternion."""
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def __getattr__(name):
    if name == 'HumanDisturbance':
        globals()[name] = _make_wrapper()
        return globals()[name]
    raise AttributeError(name)
