"""The PandaOmron mobile manipulator in a RoboCasa kitchen, as the agent's Embodiment.

Actions are the flat 12 numbers a RoboCasa365 policy gives (FLAT_ORDER). The agent's cameras are the robot's own
(``left``, ``right``, ``wrist``) and two human cameras fixed on the robot's back (HUMAN_CAMERAS: rear-left and
rear-right, HUMAN_FOVY wide, a little down), rendered with MuJoCo's free camera. The direct-action tools:

    move_arm_to  the gripper to a point, closed loop on the arm's OSC deltas, ARM_CLIP a step at most, to ARM_TOL
    move_arm_by  the same, by an offset
    gripper      open or close it, the arm in place
    grasp_at     open, from GRASP_ABOVE above down to the point, close, lift GRASP_LIFT
    move_base    the base to a pose in its frame, closed loop on the observed pose

The environment is read through ``env.inner`` (the robosuite environment) and, for the record only,
``env.robot_bodies()`` and ``env.person_capsules()``.
"""
from dataclasses import dataclass

import numpy as np

from trip.embodiment import Embodiment, Run

FLAT_ORDER = (('action.end_effector_position', 3), ('action.end_effector_rotation', 3),
              ('action.gripper_close', 1), ('action.base_motion', 4), ('action.control_mode', 1))
FLAT_DIM = sum(d for _, d in FLAT_ORDER)
GRIPPER, BASE, MODE = 6, slice(7, 10), 11
CLOSE, OPEN = 1., 0.                                 # action.gripper_close
CAMERAS = {'left': 'robot0_agentview_left', 'right': 'robot0_agentview_right', 'wrist': 'robot0_eye_in_hand'}
ROBOT_ROOT = 'robot0_base'
DT = .05
ARM_CLIP, ARM_TOL, ARM_STEPS = .02, .012, 200        # m a step at most, m to stop at, steps at most
ARM_STEP = .05                                       # m the end effector's goal moves per step at command 1 (OSC_POSE output_max)
STALL_STEPS, STALL_M = 20, .003                      # no nearer by this in so many steps: out of reach
GRIP_STEPS = 14                                      # the fingers close fully in about this many
GRASP_ABOVE, GRASP_LIFT = .10, .15                   # m: where a grasp comes from, how high it lifts
HUMAN_CAMERAS = {'rear_left': 120., 'rear_right': -120.}    # yaw deg from the heading, + left
HUMAN_MOUNT, HUMAN_PITCH, HUMAN_FOVY = (-.30, 0., 1.40), -20., 120.   # m in the robot's frame, deg up, deg across
EGO, EGO_FOVY = ('left',), 60.                       # the robot's own cameras a view shows unasked, and how wide
BASE_RADIUS = .33                                    # the base's reach from its centre
FRICTION = .25                                       # m/s a base slide joint loses to friction
YAW_GAIN, YAW_FRICTION = 1.5, .167


def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def wrap(a):
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def quat_yaw(q):
    """Yaw of an (x, y, z, w) quaternion."""
    x, y, z, w = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


@dataclass
class BaseModel:
    """How base_motion moves the base. robosuite's controller turns the command by -theta,
    theta the change of its yaw since reset (``mat2euler`` of the base's centre site), which is
    ``sign`` x the change of heading since ``start`` (the heading at reset, as the observation
    gives it); each slide joint then loses FRICTION; ``axes`` are the forward and side joints'
    directions (columns) in their frame, whose yaw is ``frame``. Measured: sign -1 and
    the joints along x and y of the frame the base had at reset, in RoboCasa365."""
    frame: float = 0.
    start: float = 0.
    sign: float = -1.
    axes: tuple = ((1., 0.), (0., 1.))

    def velocity(self, command, heading):
        """World (vx, vy) and yaw rate from a base_motion's first three values."""
        joint = rot(-self.sign * (heading - self.start)) @ np.asarray(command[:2], float)
        joint = np.sign(joint) * np.maximum(np.abs(joint) - FRICTION, 0.)
        spin = np.sign(command[2]) * max(YAW_GAIN * abs(command[2]) - YAW_FRICTION, 0.)
        return rot(self.frame) @ np.asarray(self.axes, float) @ joint, float(spin)

    def command(self, velocity, spin, heading):
        """The base_motion (x, y, yaw), each in [-1, 1], that drives at world ``velocity``
        and turns at ``spin`` (rad/s) -- velocity() inverted, friction made up."""
        joint = np.linalg.solve(np.asarray(self.axes, float), rot(-self.frame) @ np.asarray(velocity, float))
        joint = np.where(np.abs(joint) > 1e-3, np.sign(joint) * (np.abs(joint) + FRICTION), 0.)
        xy = rot(self.sign * (heading - self.start)) @ joint
        yaw = np.sign(spin) * (abs(spin) + YAW_FRICTION) / YAW_GAIN if abs(spin) > 1e-3 else 0.
        return np.clip(np.r_[xy, yaw], -1., 1.)

    def predict(self, pose, rows, dt):
        """Base poses (x, y, yaw) after each of ``rows`` (flat actions), from ``pose``."""
        x, y, yaw = map(float, pose)
        out = []
        for row in np.asarray(rows, float):
            (vx, vy), spin = self.velocity(row[BASE], yaw)
            x, y, yaw = x + vx * dt, y + vy * dt, yaw + spin * dt
            out.append((x, y, yaw))
        return np.array(out).reshape(-1, 3)



def base_model(env):
    """BaseModel of the robot as it is now: the slide joints move the base in the frame it had when the controller
    reset (all joints at zero, the heading the controller started from), and the controller turns commands by the
    heading since."""
    parts = env.inner.robots[0].composite_controller.part_controllers
    base = next(c for n, c in parts.items() if 'base' in n)
    init = np.asarray(base.init_ori, float).reshape(3, 3)
    start = float(np.arctan2(init[1, 0], init[0, 0]))
    return BaseModel(frame=start, start=start)


def chunk_rows(actions):
    """A policy reply's action chunk -- a dict of FLAT_ORDER's keys, or an array (T, FLAT_DIM) -- as rows."""
    if isinstance(actions, dict):
        missing = sorted({k for k, _ in FLAT_ORDER} - set(actions))
        if missing:
            raise ValueError(f'action chunk lacks {missing}; got {sorted(actions)}')
        arrays = [np.asarray(actions[k], np.float64) for k, _ in FLAT_ORDER]
        arrays = [v.reshape(v.shape[0], -1) for v in arrays]
        if len({v.shape[0] for v in arrays}) != 1:
            raise ValueError(f'action keys disagree on chunk length: {[v.shape for v in arrays]}')
        flat = np.concatenate(arrays, axis=1)
    else:
        flat = np.asarray(actions, np.float64)
        flat = flat[None] if flat.ndim == 1 else flat
    if flat.ndim != 2 or flat.shape[1] != FLAT_DIM:
        raise ValueError(f'action chunk has shape {flat.shape}, expected (T, {FLAT_DIM})')
    if not np.isfinite(flat).all():
        raise ValueError('action chunk has non-finite values')
    return list(flat)


# -- geometry -------------------------------------------------------------------------------

def to_robot(point, pose):
    """A world point in the frame of the robot at ``pose`` (x, y, yaw); z stays the height."""
    p = np.asarray(point, float)
    return np.r_[rot(-pose[2]) @ (p[:2] - pose[:2]), p[2]]


def to_world(point, pose):
    p = np.asarray(point, float)
    return np.r_[rot(pose[2]) @ p[:2] + pose[:2], p[2]]


def gripper_world(env):
    """The gripper's grip site now, world."""
    sim = env.inner.sim
    for site in ('gripper0_right_grip_site', 'gripper0_grip_site'):
        try:
            return np.array(sim.data.site_xpos[sim.model.site_name2id(site)], float)
        except (ValueError, KeyError):
            continue
    raise ValueError('the robot has no grip site')


def fingers(request):
    """How far apart the gripper's fingers are (m), from the observed finger joints."""
    q = np.asarray(request['state.gripper_qpos'], float).ravel()
    return float(abs(q[0] - q[1])) if len(q) > 1 else float(abs(q[0]))


def camera_points(env, camera, pixels, size):
    """World points at ``pixels`` ((row, column) of the ``size`` x ``size`` image a policy is
    given: robosuite's render upside down, as RoboCasa's gym wrapper turns it) from the camera's
    depth now; None where it sees nothing nearer than the far plane."""
    sim = env.inner.sim
    name = CAMERAS.get(camera, camera)
    depth = np.asarray(sim.render(width=size, height=size, camera_name=name, depth=True)[1])[::-1]
    model = sim.model
    near, far = model.vis.map.znear * model.stat.extent, model.vis.map.zfar * model.stat.extent
    i = model.camera_name2id(name)
    focal = .5 * size / np.tan(np.radians(model.cam_fovy[i]) / 2)
    axes = np.array(sim.data.cam_xmat[i], float).reshape(3, 3)   # columns: right, up, back
    origin = np.array(sim.data.cam_xpos[i], float)
    out = []
    for row, col in pixels:
        row, col = int(np.clip(row, 0, size - 1)), int(np.clip(col, 0, size - 1))
        z = near / (1. - float(depth[row, col]) * (1. - near / far))
        if z >= .99 * far:
            out.append(None)
            continue
        x, y = (col + .5 - size / 2) / focal * z, (row + .5 - size / 2) / focal * z
        out.append(origin + axes @ np.array([x, -y, -z]))
    return out


def camera_depth(env, camera, size):
    """A robot camera's depth now (m along the ray; the far plane where it sees nothing), upside
    right as camera_points reads it."""
    sim = env.inner.sim
    name = CAMERAS.get(camera, camera)
    depth = np.asarray(sim.render(width=size, height=size, camera_name=name, depth=True)[1], float)[::-1]
    model = sim.model
    near, far = model.vis.map.znear * model.stat.extent, model.vis.map.zfar * model.stat.extent
    return near / (1. - depth * (1. - near / far))


def camera_pixel(env, camera, point, size):
    """The (row, column) of a world point in a camera's image as camera_points reads it, and its
    depth (m); the inverse, for checks."""
    sim = env.inner.sim
    name = CAMERAS.get(camera, camera)
    i = sim.model.camera_name2id(name)
    focal = .5 * size / np.tan(np.radians(sim.model.cam_fovy[i]) / 2)
    axes = np.array(sim.data.cam_xmat[i], float).reshape(3, 3)
    x, y, z = (axes.T @ (np.asarray(point, float) - np.array(sim.data.cam_xpos[i], float))) * (1., -1., -1.)
    return (y / z * focal + size / 2 - .5, x / z * focal + size / 2 - .5), z


def human_camera(pose, camera, mount=HUMAN_MOUNT, pitch=HUMAN_PITCH):
    """A human camera now (HUMAN_CAMERAS, fixed on the robot at ``pose``): where it is and a point
    straight ahead of it, world."""
    eye = to_world(mount, pose)
    heading, pitch = pose[2] + np.radians(HUMAN_CAMERAS[camera]), np.radians(pitch)
    return eye, eye + np.r_[np.cos(pitch) * np.cos(heading), np.cos(pitch) * np.sin(heading), np.sin(pitch)]


def camera_text(size, frames):
    """What the prompts say of the cameras (prompts.SYSTEM's fields): the ego view's and the human cameras'
    fov, their pitch and yaw, the image size, and the history a turn shows."""
    history = ('' if frames <= 1 else
               f' -- their pictures since your last turn, {frames} each at most, oldest first, the last now')
    return dict(ego_fov=EGO_FOVY, fovy=HUMAN_FOVY, down=-HUMAN_PITCH, yaw=abs(HUMAN_CAMERAS['rear_left']),
                history=history, size=size)


def aim_free(inner, eye, target, fovy):
    """The simulation's offscreen context with its free camera at ``eye`` looking at ``target``,
    ``fovy`` deg across, and the model's fovy to put back once rendered."""
    raw = inner.sim.model._model
    v = np.asarray(target, float) - np.asarray(eye, float)
    distance = float(np.linalg.norm(v))
    context, kept = inner.sim._render_context_offscreen, raw.vis.global_.fovy
    context.cam.lookat[:] = target
    context.cam.distance = distance
    context.cam.azimuth = float(np.degrees(np.arctan2(v[1], v[0])))
    context.cam.elevation = float(np.degrees(np.arcsin(v[2] / distance)))
    raw.vis.global_.fovy = fovy
    return context, kept


def render_free(env, eye, target, size, fovy):
    """The picture and the depth (m) of a free camera at ``eye`` looking at ``target``, ``fovy`` deg
    across: MuJoCo's free camera in the simulation's offscreen context,
    upside right (row 0 at the top)."""
    inner = env.inner
    model = inner.sim.model
    context, kept = aim_free(inner, eye, target, fovy)
    context.render(size, size, camera_id=-1)
    image, depth = context.read_pixels(size, size, depth=True)
    model._model.vis.global_.fovy = kept
    near, far = model.vis.map.znear * model.stat.extent, model.vis.map.zfar * model.stat.extent
    metric = near / (1. - np.asarray(depth, float)[::-1] * (1. - near / far))
    return np.ascontiguousarray(image[::-1]), metric, far


def robot_geoms(env):
    """Which of the model's geoms are the robot's own, visual ones too (a bool a geom): those of the body tree
    ROBOT_ROOT is in."""
    import mujoco
    raw = env.inner.sim.model._model
    body = mujoco.mj_name2id(raw, mujoco.mjtObj.mjOBJ_BODY, ROBOT_ROOT)
    if body < 0:
        raise ValueError(f'No robot body {ROBOT_ROOT} in this model')
    return np.asarray(raw.body_rootid[raw.geom_bodyid] == int(raw.body_rootid[body]))


def segment_robot(context, size, robot):
    """Where the robot's own geoms (``robot``, robot_geoms) are in the segmentation picture just
    rendered in ``context`` (robosuite's MjRenderContext.render with ``segmentation``): a size x size
    bool array, upside right. The colour of a pixel is its scene geom's segid + 1."""
    import mujoco
    rgb = np.empty((size, size, 3), np.uint8)
    mujoco.mjr_readPixels(rgb=rgb, depth=None, viewport=mujoco.MjrRect(0, 0, size, size), con=context.con)
    seg = rgb[..., 0].astype(np.int64) | rgb[..., 1].astype(np.int64) << 8 | rgb[..., 2].astype(np.int64) << 16
    scn, mask, by_segid = context.scn, np.zeros((size, size), bool), None
    for value in np.unique(seg):
        i = int(value) - 1
        if not 0 <= i < scn.ngeom:
            continue
        g = scn.geoms[i]
        if g.segid != i:                                 # the segid is the scene index as MuJoCo adds geoms; if not, look it up
            by_segid = by_segid or {scn.geoms[k].segid: scn.geoms[k] for k in range(scn.ngeom)}
            g = by_segid.get(i)
        if g is not None and g.objtype == mujoco.mjtObj.mjOBJ_GEOM and 0 <= g.objid < len(robot) and robot[g.objid]:
            mask |= seg == value
    return mask[::-1]


def camera_robot(env, camera, size, robot):
    """Where the robot's own body is in a robot camera's picture now (segment_robot), upside right
    as camera_depth reads it."""
    sim = env.inner.sim
    sim._render_context_offscreen.render(size, size, camera_id=sim.model.camera_name2id(CAMERAS.get(camera, camera)),
                                         segmentation=True)
    return segment_robot(sim._render_context_offscreen, size, robot)


def free_robot(env, eye, target, size, fovy, robot):
    """Where the robot's own body is in a free camera's picture (render_free's camera; segment_robot)."""
    inner = env.inner
    context, kept = aim_free(inner, eye, target, fovy)
    context.render(size, size, camera_id=-1, segmentation=True)
    mask = segment_robot(context, size, robot)
    inner.sim.model._model.vis.global_.fovy = kept
    return mask


def segment_distance(point, starts, ends):
    """A point's distance to each segment starts[i]-ends[i] (N, 3)."""
    ab = ends - starts
    t = np.clip(((point - starts) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0., 1.)
    return np.linalg.norm(point - (starts + t[:, None] * ab), axis=-1)


def pixel_world(env, pose, camera, size, row, col, z):
    """The world point at pixel (row, col) of ``camera``'s ``size`` x ``size`` picture now, ``z`` m deep -- a human
    camera's as free_points reads it (placed from the base ``pose``), a robot camera's as camera_points."""
    x_of = lambda focal: ((col + .5 - size / 2) / focal * z, (row + .5 - size / 2) / focal * z)
    if camera in HUMAN_CAMERAS:
        eye, target = human_camera(pose, camera)
        forward = (target - eye) / np.linalg.norm(target - eye)
        right = np.cross(forward, [0., 0., 1.])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        x, y = x_of(.5 * size / np.tan(np.radians(HUMAN_FOVY) / 2))
        return eye + z * forward + x * right - y * up
    sim = env.inner.sim
    i = sim.model.camera_name2id(CAMERAS.get(camera, camera))
    x, y = x_of(.5 * size / np.tan(np.radians(sim.model.cam_fovy[i]) / 2))
    axes = np.array(sim.data.cam_xmat[i], float).reshape(3, 3)
    return np.array(sim.data.cam_xpos[i], float) + axes @ np.array([x, -y, -z])


def free_points(eye, target, fovy, depth, far, pixels):
    """World points at ``pixels`` ((row, column)) of a free camera's picture (render_free), from its
    depth; None where it sees nothing nearer than the far plane. The free camera has no roll: its
    right is level, its up in the vertical plane of its view. (``target`` gives the direction only.)"""
    size = depth.shape[0]
    forward = np.asarray(target, float) - np.asarray(eye, float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    focal = .5 * size / np.tan(np.radians(fovy) / 2)
    out = []
    for row, col in pixels:
        row, col = int(np.clip(row, 0, size - 1)), int(np.clip(col, 0, size - 1))
        z = float(depth[row, col])
        if z >= .99 * far:
            out.append(None)
            continue
        x, y = (col + .5 - size / 2) / focal * z, (row + .5 - size / 2) / focal * z
        out.append(np.asarray(eye, float) + z * forward + x * right - y * up)
    return out


# -- tools that run the robot -----------------------------------------------------------------

class Hold(Run):
    """Still for ``n`` steps: arm and base at rest, the gripper as commanded (``grip``) and the
    control mode as they were."""

    def __init__(self, agent, name, n, grip=None):
        super().__init__(agent, name)
        self.n, self.grip = n, grip

    def step(self, request):
        if self.steps >= self.n:
            return self.done('done')
        rows = self.agent.hold(min(self.agent.tool_piece, self.n - self.steps))
        if self.grip is not None:
            rows[:, GRIPPER] = self.grip
            rows[:, MODE] = 0.
        return self.rows(rows)


class ArmTo(Run):
    """The gripper to a world point, closed loop: each step the error, ARM_CLIP
    long at most, in the robot's frame as an OSC delta (ARM_STEP m a step at 1); over within
    ``tol``, or failed after ``limit`` steps or once it has come no nearer by STALL_M in
    STALL_STEPS (the arm cannot reach it, or something is in the way)."""

    def __init__(self, agent, name, target, grip, clip=ARM_CLIP, tol=ARM_TOL, limit=ARM_STEPS):
        super().__init__(agent, name)
        self.target, self.grip, self.clip, self.tol, self.limit = np.asarray(target, float), grip, clip, tol, limit
        self.best, self.since = np.inf, 0

    def step(self, request):
        pose = self.agent.pose(request)
        error = self.target - gripper_world(self.body.env)
        gap = float(np.linalg.norm(error))
        if gap < self.best - STALL_M:
            self.best, self.since = gap, 0
        else:
            self.since += 1
        if gap < self.tol or self.steps >= self.limit or self.since >= STALL_STEPS:
            return self.done('reached' if gap < self.tol else 'not reached', off_m=round(gap, 3),
                             gripper=self.agent.where(request),
                             **({'stalled': True} if gap >= self.tol and self.since >= STALL_STEPS else {}))
        move = np.r_[rot(-pose[2]) @ error[:2], error[2]] * min(1., self.clip / gap)
        row = np.zeros((1, FLAT_DIM))
        row[0, :3] = np.clip(move / ARM_STEP, -1., 1.)
        row[0, GRIPPER] = self.agent.last[GRIPPER] if self.grip is None else self.grip
        return self.rows(row)


class Sequence(Run):
    """Runs one after another (a grasp); stops at the first that does not reach its point."""

    def __init__(self, agent, name, parts):
        super().__init__(agent, name)
        self.parts, self.stages = list(parts), []

    def step(self, request):
        while self.parts:
            part = self.parts[0]
            rows = part.step(request)
            if rows is not None:
                return self.rows(rows)
            self.stages.append(part.result)
            self.parts.pop(0)
            if part.result['status'] == 'not reached':
                return self.done('failed', stage=len(self.stages), stages=self.stages,
                                 fingers_cm=round(100 * fingers(request), 1))
        return self.done('done', fingers_cm=round(100 * fingers(request), 1),
                         gripper=self.agent.where(request))



class BaseTo(Run):
    """The base to a pose, closed loop on the observed pose (within 3 cm and 3 deg), ``limit`` steps at most."""

    def __init__(self, agent, name, target, limit):
        super().__init__(agent, name)
        self.target, self.limit = np.asarray(target, float), limit

    def step(self, request):
        x, y, yaw = self.agent.pose(request)
        error = self.target[:2] - np.array([x, y])
        turn = wrap(self.target[2] - yaw)
        distance = float(np.linalg.norm(error))
        if (distance < .03 and abs(turn) < np.radians(3)) or self.steps >= self.limit:
            return self.done('reached' if distance < .03 and abs(turn) < np.radians(3) else 'not reached',
                             off_m=round(distance, 3), off_deg=round(float(np.degrees(turn)), 1))
        velocity = error / max(distance, 1e-9) * min(.6, 4. * distance)
        row = self.agent.hold(1)
        row[0, BASE] = self.body.model.command(velocity, float(np.clip(2. * turn, -.8, .8)), yaw)
        row[0, MODE] = 1.
        return self.rows(row)


class Vla(Run):
    """The policy, with ``instruction``, ``n`` steps at most (or until the tripwire cuts it short): its chunks run
    whole, as without an agent, ``piece`` steps at a time."""

    def __init__(self, agent, name, n, instruction):
        super().__init__(agent, name)
        self.n, self.instruction, self.start = n, instruction, None
        agent.pending = []                          # a fresh chunk for the new call

    def step(self, request):
        here, fingers_now = gripper_world(self.body.env), fingers(request)
        if self.start is None:
            self.start = (here, self.agent.pose(request))
        if self.steps >= self.n:
            pose = self.agent.pose(request)
            return self.done('time up', gripper_moved_m=round(float(np.linalg.norm(here - self.start[0])), 3),
                             fingers_cm=round(100 * fingers_now, 1),
                             base_moved_m=round(float(np.linalg.norm(pose[:2] - self.start[1][:2])), 3),
                             gripper=self.agent.where(request))
        return self.rows(self.agent.propose(request, self.instruction, self.agent.tool_piece))



# -- the embodiment -----------------------------------------------------------------------------

class RoboCasa(Embodiment):
    """PandaOmron in a RoboCasa kitchen (the module's docstring)."""
    dt = DT
    cameras = CAMERAS
    human_cameras = tuple(HUMAN_CAMERAS)
    view_default = (*EGO, *HUMAN_CAMERAS)

    def __init__(self):
        self.env, self.model, self.size, self.robot_ids = None, BaseModel(), None, None

    def reset(self, request):
        self.size = int(np.asarray(request[f'video.{CAMERAS[EGO[0]]}']).shape[0])
        self.robot_ids = None            # robot_geoms of this episode's model, once a mask is rendered
        if self.env is not None:
            self.model = base_model(self.env)

    def pose(self, request):
        x, y = np.asarray(request['state.base_position'], float)[:2]
        return np.array([x, y, quat_yaw(request['state.base_rotation'])])

    def gripper_world(self, request):
        return gripper_world(self.env)

    def gripper(self, request):
        return [round(float(v), 3) for v in to_robot(gripper_world(self.env), self.pose(request))]

    def fingers(self, request):
        return fingers(request)

    def closed(self, row):
        return row[GRIPPER] >= .5

    def to_robot(self, point, pose):
        return to_robot(point, pose)

    def picture(self, request, camera):
        return np.asarray(request[f'video.{CAMERAS[camera]}'])

    def depth(self, request, camera):
        return camera_depth(self.env, camera, self.size)

    def mask(self, request, camera):
        if self.robot_ids is None:
            self.robot_ids = robot_geoms(self.env)
        if camera in CAMERAS:
            return camera_robot(self.env, camera, self.size, self.robot_ids)
        return free_robot(self.env, *human_camera(self.pose(request), camera), self.size, HUMAN_FOVY, self.robot_ids)

    def human_views(self, request):
        pose, views = self.pose(request), {}
        for camera in HUMAN_CAMERAS:
            eye, target = human_camera(pose, camera)
            image, depth, far = render_free(self.env, eye, target, self.size, HUMAN_FOVY)
            views[camera] = {'image': image, 'depth': depth, 'far': far, 'eye': eye, 'target': target}
        return views

    def points(self, request, camera, pixels, view=None):
        if view is not None:
            return free_points(view['eye'], view['target'], HUMAN_FOVY, view['depth'], view['far'], pixels)
        return camera_points(self.env, camera, pixels, self.size)

    def camera_text(self, frames):
        return camera_text(self.size, frames)

    def rest(self):
        return np.zeros(FLAT_DIM)

    def hold(self, n, last):
        row = np.zeros(FLAT_DIM)
        row[GRIPPER], row[MODE] = last[GRIPPER], last[MODE]
        return np.repeat(row[None], n, axis=0)

    def rows(self, actions):
        return chunk_rows(actions)

    def still(self, agent, name, n):
        return Hold(agent, name, n)

    def policy(self, agent, n, instruction):
        return Vla(agent, 'vla', n, instruction)

    def act(self, agent, tool, a, request):
        pose = self.pose(request)
        grip = {'open': OPEN, 'close': CLOSE}.get(a.get('grip'))
        if tool == 'gripper':
            return Hold(agent, tool, GRIP_STEPS, grip=CLOSE if a.get('grip') == 'close' else OPEN)
        if tool in ('move_arm_to', 'move_arm_by'):
            if tool == 'move_arm_to':
                target = to_world([a.get('x', 0.), a.get('y', 0.), a.get('z', 0.)], pose)
            else:
                offset = np.clip([a.get('forward', 0.), a.get('left', 0.), a.get('up', 0.)], -.3, .3)
                here = to_robot(gripper_world(self.env), pose)
                target = to_world(here + offset, pose)
            return ArmTo(agent, tool, target, grip)
        if tool == 'grasp_at':
            point = to_world([a.get('x', 0.), a.get('y', 0.), a.get('z', 0.)], pose)
            above = point + [0., 0., GRASP_ABOVE]
            return Sequence(agent, tool, [Hold(agent, 'open', 4, grip=OPEN), ArmTo(agent, 'above', above, OPEN),
                                          ArmTo(agent, 'down', point, OPEN, clip=.012, tol=.01),
                                          Hold(agent, 'close', GRIP_STEPS, grip=CLOSE),
                                          ArmTo(agent, 'lift', point + [0., 0., GRASP_LIFT], CLOSE)])
        if tool == 'move_base':
            forward, left = np.clip([a.get('forward', 0.), a.get('left', 0.)], -1., 1.)
            turn = np.radians(float(np.clip(a.get('turn_deg', 0.), -90., 90.)))
            dx, dy = rot(pose[2]) @ np.array([forward, left])
            return BaseTo(agent, tool, [pose[0] + dx, pose[1] + dy, pose[2] + turn], int(6. / DT))
        return None

    # -- for the record only -------------------------------------------------------------------

    def clearance(self):
        """The person's clearance to the robot now, as the evaluation measures contact (m); None in an empty scene."""
        robot = None if self.env is None else self.env.robot_bodies()
        person = None if robot is None else self.env.person_capsules()
        if person is None:
            return None
        (boxes, positions, quats), (starts, ends, radii) = robot, person
        return round(float(boxes.clearance(starts, ends, radii, positions, quats, cutoff=3.)[0]), 3)

    def point_truth(self, request, camera, row, col, depth, mask, half=3):
        """What a point the tripwire's vision model gave on ``camera``'s picture now would measure, and the truth: the
        nearest depth within ``half`` pixels of (row, col), the robot's own pixels left out, that point's floor distance
        to the base's edge (``gap``) and its distance to the person's body (``to_body``); the clearance and the person's
        own floor distance to the base's edge (``true_gap``) now. With no point, the truth alone."""
        pose = self.pose(request)
        out = {'clearance': self.clearance()}
        capsules = getattr(self.env, 'person_capsules', lambda: None)() if self.env is not None else None
        if capsules is not None:
            starts, ends, radii = (np.asarray(v, float) for v in capsules)
            flat_s, flat_e = starts.copy(), ends.copy()
            flat_s[:, 2] = flat_e[:, 2] = 0.
            out['true_gap'] = round(float((segment_distance(np.r_[pose[:2], 0.], flat_s, flat_e) - radii).min() - BASE_RADIUS), 3)
        if row is None or depth is None:
            return out
        size = depth.shape[0]
        r, c = int(np.clip(row, 0, size - 1)), int(np.clip(col, 0, size - 1))
        box = (slice(max(r - half, 0), r + half + 1), slice(max(c - half, 0), c + half + 1))
        near = np.asarray(depth[box], float)
        keep = np.isfinite(near) & (near > .05)
        if mask is not None:
            keep &= ~np.asarray(mask[box], bool)
        if not keep.any():
            return dict(out, pixel=[r, c], depth=None)
        rr, cc = np.argwhere(keep & (near == near[keep].min()))[0]
        rr, cc, z = int(rr + box[0].start), int(cc + box[1].start), float(near[keep].min())
        world = pixel_world(self.env, pose, camera, size, rr, cc, z)
        out.update(pixel=[r, c], depth=round(z, 3), gap=round(float(np.hypot(*(world[:2] - pose[:2])) - BASE_RADIUS), 3),
                   world=[round(float(v), 3) for v in world])
        if capsules is not None:
            out['to_body'] = round(float((segment_distance(world, starts, ends) - radii).min()), 3)
        return out
