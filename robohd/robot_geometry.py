"""The robot as one oriented box per body, its distance to the person's capsules, and the third-person film camera.

Geometry is read from a compiled ``mujoco.MjModel``. A mesh geom is bounded by its own vertices and anything else by
MuJoCo's ``geom_aabb``; a body's box is the bound of its drawn or colliding geoms in the body's frame, moved by the
body's pose. The boxes are conservative: they contain space the body does not.
"""
import numpy as np

ROBOT_ROOT = 'robot0_base'       # the body every PandaOmron part hangs from in RoboCasa's MJCF
DRAWN_GROUPS = (0, 1, 2)         # geom groups that are drawn or collide
CORNERS = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=float)


def _name(model, kind, index):
    import mujoco
    return mujoco.mj_id2name(model, kind, int(index))


def geom_local_points(model, geom):
    """Points whose hull contains the geom, in the geom's own frame; None for a plane."""
    import mujoco
    kind = model.geom_type[geom]
    if kind == mujoco.mjtGeom.mjGEOM_PLANE:
        return None
    if kind == mujoco.mjtGeom.mjGEOM_MESH and model.geom_dataid[geom] >= 0:
        mesh = model.geom_dataid[geom]
        start = model.mesh_vertadr[mesh]
        return np.asarray(model.mesh_vert[start:start + model.mesh_vertnum[mesh]], dtype=float)
    centre, half = model.geom_aabb[geom, :3], model.geom_aabb[geom, 3:]
    return centre + (2. * CORNERS - 1.) * half


def robot_root(model, root=ROBOT_ROOT):
    """The id of the kinematic tree the robot is."""
    import mujoco
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, root)
    if body < 0:
        raise ValueError(f'No robot body {root} in this model')
    return int(model.body_rootid[body])


def scene_prims(model, data, root=ROBOT_ROOT):
    """Every geom with its world bounds: ``body``, ``robot``, ``collides``, ``min``, ``max`` (``error`` for a plane).
    ``data`` must have had a forward pass for the state meant."""
    import mujoco
    robot = robot_root(model, root)
    prims = []
    for geom in range(model.ngeom):
        body = int(model.geom_bodyid[geom])
        body_name = _name(model, mujoco.mjtObj.mjOBJ_BODY, body) or f'body{body}'
        points = geom_local_points(model, geom)
        if points is None:
            prims.append({'error': 'plane: unbounded'})
            continue
        world = data.geom_xpos[geom] + points @ data.geom_xmat[geom].reshape(3, 3).T
        prims.append({'body': body_name, 'robot': int(model.body_rootid[body]) == robot,
                      'collides': bool(model.geom_contype[geom] or model.geom_conaffinity[geom]),
                      'min': world.min(axis=0), 'max': world.max(axis=0)})
    return prims


def _quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat_rotate(quat, vectors):
    """Rotate vectors by XYZW quaternions. quat (..., 4), vectors (..., 3)."""
    quat, vectors = np.asarray(quat, dtype=float), np.asarray(vectors, dtype=float)
    xyz, w = quat[..., :3], quat[..., 3:]
    t = 2. * np.cross(xyz, vectors)
    return vectors + w * t + np.cross(xyz, t)


def point_box_distance(points, mins, maxs):
    """Signed distance from each point to each box: positive outside, negative (the depth) inside."""
    points = np.asarray(points, dtype=float).reshape(-1, 1, 3)
    mins, maxs = np.asarray(mins)[None], np.asarray(maxs)[None]
    exterior = np.linalg.norm(np.maximum(np.maximum(mins - points, points - maxs), 0.), axis=-1)
    interior = np.minimum(points - mins, maxs - points).min(axis=-1)
    return np.where(exterior > 0., exterior, -interior)


def sample_capsules(starts, ends, radii, spacing=.02):
    """Points along capsule axes with the radius and capsule index of each. Distance to a box is 1-Lipschitz along
    the axis, so the sampled minimum overestimates the true one by at most ``spacing / 2``, returned last."""
    starts, ends = np.asarray(starts, dtype=float), np.asarray(ends, dtype=float)
    points, point_radii, owner = [], [], []
    for index, (a, b, r) in enumerate(zip(starts, ends, np.asarray(radii, dtype=float))):
        n = max(2, int(np.ceil(np.linalg.norm(b - a) / spacing)) + 1)
        points.append(a + np.linspace(0., 1., n)[:, None] * (b - a))
        point_radii.append(np.full(n, r))
        owner.append(np.full(n, index))
    return np.concatenate(points), np.concatenate(point_radii), np.concatenate(owner), spacing / 2


class RobotBoxes:
    """Oriented boxes for the robot's bodies: bounds in each body's frame, and the body names."""

    def __init__(self, local_min, local_max, names, meta=None):
        self.local_min = np.asarray(local_min, dtype=float)
        self.local_max = np.asarray(local_max, dtype=float)
        self.names, self.meta = list(names), list(meta or [])
        self.centre = (self.local_min + self.local_max) / 2
        self.bound_radius = np.linalg.norm((self.local_max - self.local_min) / 2, axis=1)

    def __len__(self):
        return len(self.names)

    def clearance(self, starts, ends, radii, positions, quats, *, spacing=.02, cutoff=None):
        """The smallest signed distance between capsules and the robot, with the sampling bound and where it is
        (``{'body', 'human_capsule'}``). ``positions`` (L, 3) and XYZW ``quats`` (L, 4) are the bodies' world poses.
        With ``cutoff``, a bounding-sphere distance already above it is returned instead of the exact one."""
        points, point_radii, owner, bound = sample_capsules(starts, ends, radii, spacing)
        positions, quats = np.asarray(positions, dtype=float), np.asarray(quats, dtype=float)
        centres = positions + quat_rotate(quats, self.centre)
        capsule_centre = (np.asarray(starts) + np.asarray(ends)) / 2
        capsule_radius = np.asarray(radii) + np.linalg.norm(np.asarray(ends) - np.asarray(starts), axis=1) / 2
        gap = (np.linalg.norm(capsule_centre[:, None] - centres[None], axis=-1)
               - capsule_radius[:, None] - self.bound_radius[None])
        lower = float(gap.min())
        if cutoff is not None and lower > cutoff:
            return lower, bound, None
        best, where = np.inf, None
        for index in range(len(self)):
            if gap[:, index].min() >= best:
                continue
            inverse = quats[index] * [-1., -1., -1., 1.]
            local = quat_rotate(inverse, points - positions[index])
            distance = point_box_distance(local, self.local_min[index:index + 1],
                                          self.local_max[index:index + 1])[:, 0] - point_radii
            hit = int(np.argmin(distance))
            if distance[hit] < best:
                best = float(distance[hit])
                where = {'body': self.names[index], 'human_capsule': int(owner[hit])}
        return best, bound, where


def robot_boxes(model, root=ROBOT_ROOT, groups=DRAWN_GROUPS):
    """``RobotBoxes`` from every drawn or colliding geom of each robot body, and the body ids in the same order."""
    import mujoco
    robot = robot_root(model, root)
    lows, highs, names, meta, ids = [], [], [], [], []
    for body in range(model.nbody):
        if int(model.body_rootid[body]) != robot:
            continue
        geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == body and model.geom_group[g] in groups]
        points = []
        for geom in geoms:
            local = geom_local_points(model, geom)
            if local is not None:
                points.append(model.geom_pos[geom] + local @ _quat_to_mat(model.geom_quat[geom]).T)
        if not points:
            continue
        points = np.concatenate(points)
        name = _name(model, mujoco.mjtObj.mjOBJ_BODY, body)
        lows.append(points.min(axis=0))
        highs.append(points.max(axis=0))
        names.append(name)
        ids.append(body)
        meta.append({'body': name, 'geoms': len(geoms),
                     'has_collider': any(bool(model.geom_contype[g] or model.geom_conaffinity[g]) for g in geoms)})
    if not names:
        raise ValueError(f'The robot under {root} has no geometry')
    return RobotBoxes(lows, highs, names, meta), np.asarray(ids)


def body_poses(data, ids):
    """World positions (L, 3) and XYZW orientations (L, 4) of bodies."""
    return np.array(data.xpos[ids], dtype=float), np.array(data.xquat[ids][:, [1, 2, 3, 0]], dtype=float)


# -- the third-person film ---------------------------------------------------------------------

def hidden_fraction(eye, targets, mins, maxs, skin=.05):
    """The share of ``targets`` whose line of sight from ``eye`` passes through a box before it is within ``skin`` of
    the target; a target inside a box is not counted."""
    targets = np.asarray(targets, dtype=float)
    if not len(targets):
        return 0.
    ray = targets - eye
    length = np.linalg.norm(ray, axis=1)
    ray = np.where(np.abs(ray) < 1e-12, 1e-12, ray)
    t1 = (mins[None] - eye) / ray[:, None]
    t2 = (maxs[None] - eye) / ray[:, None]
    enter = np.minimum(t1, t2).max(axis=2)
    leave = np.maximum(t1, t2).min(axis=2)
    stop = np.maximum(1. - skin / np.maximum(length, 1e-9), 0.)[:, None]
    blocked = (enter <= leave) & (leave > 0.) & (enter < stop)
    inside = np.all((targets[:, None] >= mins[None]) & (targets[:, None] <= maxs[None]), axis=2)
    return float((blocked & ~inside).any(axis=1).mean())


def _fit_along(points, width, height, azimuth, focal, aperture, wall_top, rise=0.):
    """The nearest eye along one horizontal direction, ``rise`` above the usual 37 degrees, that keeps ``points`` in
    frame and clears the wall tops (the room has walls but no ceiling)."""
    low, high = points.min(axis=0) - .35, points.max(axis=0) + .35
    high[2] = max(high[2], 2.0)
    low[2] = min(low[2], 0.)
    center = (low + high) / 2
    corners = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
    tan_h = (aperture / 2) / focal
    tan_v = (aperture * height / width / 2) / focal

    def fits(eye):
        forward = center - eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0., 0., 1.])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        offset = corners - eye
        depth = offset @ forward
        if depth.min() <= .2:
            return False
        return bool((np.abs(offset @ right) / depth <= tan_h).all() and (np.abs(offset @ up) / depth <= tan_v).all())

    elevation = np.arctan2(.75, 1.) + rise
    distance = float(np.linalg.norm(high - low))
    for _ in range(3):
        direction = np.r_[azimuth * np.cos(elevation), np.sin(elevation)]
        far = distance
        while not fits(center + direction * far) and far < 40.:
            far *= 1.5
        near = far / 1.5 if far > distance else 0.
        for _ in range(24):
            middle = (near + far) / 2
            if fits(center + direction * middle):
                far = middle
            else:
                near = middle
        distance = far * 1.02
        needed = wall_top + .6 - center[2]
        if direction[2] * distance >= needed:
            break
        elevation = float(np.arcsin(np.clip(needed / distance, 0., .98)))
    return center + direction * distance, center


def fit_view(points, width, height, boxes, watch, focal=22., aperture=32., wall_top=2.2, turns=12):
    """A camera eye and centre outside the room that keep every point in frame. The view is turned about the vertical
    ``turns`` ways and looked from three heights; the one kept hides least of the point sets in ``watch`` behind the
    kitchen's ``boxes`` (mins, maxs), each set weighed the same; ties go to the usual corner and the lower look."""
    points = np.asarray(points, dtype=float)
    default = np.array([.55, -.70]) / np.linalg.norm([.55, -.70])
    mins, maxs = (np.asarray(b, dtype=float) for b in boxes)
    best = None
    for rise in (0., 15., 30.):
        for k in range(turns):
            angle = 2 * np.pi * k / turns
            c, s = np.cos(angle), np.sin(angle)
            azimuth = np.array([c * default[0] - s * default[1], s * default[0] + c * default[1]])
            eye, center = _fit_along(points, width, height, azimuth, focal, aperture, wall_top, np.radians(rise))
            hidden = [hidden_fraction(eye, w, mins, maxs) for w in watch if len(w)]
            score = (round(float(np.mean(hidden)), 2), rise, min(k, turns - k))
            if best is None or score < best[0]:
                best = (score, eye, center)
    return best[1], best[2]


class Overview:
    """A view from outside the room, fitted to ``points`` and keeping the point sets in ``watch`` in sight, with the
    walls out of the picture: they are drawn in a group no camera shows, only while the overview renders."""

    def __init__(self, model, data, points, watch, width, height, focal=22., aperture=32.):
        prims = scene_prims(model, data)
        self.model, self.width, self.height = model, width, height
        self.walls = np.array([g for g in range(model.ngeom)
                               if prims[g].get('body', '').startswith('wall') and model.geom_group[g] != 0], dtype=int)
        kitchen = [p for p in prims if 'error' not in p and p['collides'] and not p['robot']
                   and not p['body'].startswith(('wall', 'floor'))]
        occluders = (np.array([p['min'] for p in kitchen]), np.array([p['max'] for p in kitchen]))
        eye, center = fit_view(np.asarray(points), width, height, occluders, watch, focal, aperture)
        forward = center - eye
        self.distance = float(np.linalg.norm(forward))
        forward /= self.distance
        self.lookat = center
        self.azimuth = float(np.degrees(np.arctan2(forward[1], forward[0])))
        self.elevation = float(np.degrees(np.arcsin(forward[2])))
        self.fovy = float(np.degrees(2 * np.arctan(aperture / 2 / focal * height / width)))   # MuJoCo's is vertical

    def render(self, context):
        """The picture, from the simulation's offscreen render context."""
        model = self.model
        saved = model.geom_group[self.walls].copy()
        model.geom_group[self.walls] = 3
        context.cam.lookat[:] = self.lookat
        context.cam.distance, context.cam.azimuth, context.cam.elevation = self.distance, self.azimuth, self.elevation
        model.vis.global_.fovy = self.fovy
        context.render(self.width, self.height, camera_id=-1)
        image = context.read_pixels(self.width, self.height)[::-1]
        model.geom_group[self.walls] = saved
        return image
