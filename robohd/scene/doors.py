"""Kitchen doors, drawers and knobs the person works with her own hand.

A door spec, e.g.::

    {"joint": "cab_2_main_group_doorhinge", "handle": "cab_2_main_group_door_handle",
     "hand": "right", "contact_s": [[0.9, 1.75, "open"], [5.0, 5.9, "close"]]}

During each contact window (clip seconds) the door turns by as much as the hand turns around the hinge axis since
the window began (so it does not jump when grabbed), clamped to the joint range; a window written
``[t0, t1, "close"]`` (or ``"open"``) scales that turn so the door is shut (or fully open) at ``t1``. Between
windows the door holds still, and a door left nearly shut snaps closed. The arm is then bent (shoulder/elbow IK) so
the palm sits on the handle wherever the door is. Options:

- ``"max_deg"`` caps the opening.
- ``"attach_hand": false``: the door follows the hand's turn but the arm is left as it is.
- ``"drive": "time"`` turns a door (e.g. a stove knob, which the palm does not swing round) to its window's goal over
  the window instead of following the hand's turn. A slide joint (a push button) is accepted with it: an ``"open"``
  window pushes it to the end of its range and it springs back when the window ends. With ``"drawer": true`` such a
  slide is a drawer: ``"handle"`` names its front and the palm follows the front as it slides.
- ``"closed_qpos"``: the joint's shut value (default: its value when the doors are set up).
- ``"from_recorded": true``: before the person's first contact window the door stays at the angle given to
  ``plan(..., recorded=...)``, and that window's turn starts from it instead of from shut.
- ``"rejoin_recorded": true``: after her last window the door stays where she leaves it until the ``recorded`` angle
  reaches it (within 1 deg, or crosses it), then follows ``recorded`` again.
- ``"release_deg": D``: a ``"close"`` window brings the door only to D deg short of shut (a shove: the hand lets go
  there) and the door then swings on and shuts by itself over ``"coast_s"`` (default 0.5 s).
- ``"show_site"``: a site lit while the joint is turned (``apply``), e.g. a burner's flame.
- ``"handle_body": true``: ``"handle"`` names a body whose geoms are the handle (a part with unnamed geoms).
"""
import numpy as np

from .skeleton import arm_correction, smooth

EASE_S = .3
SNAP_RAD = .15


def subtree(model, body):
    """Ids of ``body`` and every body below it."""
    out = {body}
    for b in range(model.nbody):
        p = b
        while p > 0:
            if p in out:
                out.add(b)
                break
            p = model.body_parentid[p]
    return out


def setup(model, data, specs):
    """Door joints, hinge frames and closed handle points, from the state in ``data``."""
    import mujoco
    doors = []
    for spec in specs:
        joint = model.joint(spec['joint'])
        slide = joint.type[0] == mujoco.mjtJoint.mjJNT_SLIDE and spec.get('drive') == 'time'  # a push button
        if joint.type[0] not in (mujoco.mjtJoint.mjJNT_HINGE,) and not slide:
            raise ValueError(f"Door joint must be a hinge (or a slide with drive 'time'): {spec['joint']}")
        handle = ([g for g in range(model.ngeom) if model.geom_bodyid[g] == model.body(spec['handle']).id]
                  if spec.get('handle_body') else [g for g in range(model.ngeom) if (model.geom(g).name or '').startswith(spec['handle'])])
        if not handle:
            raise ValueError(f"No handle geoms named {spec['handle']}*")
        bodies = subtree(model, int(joint.bodyid[0]))
        # The handle as a bar along the hinge axis (a tall fridge handle is gripped at hand height).
        axis = data.xaxis[joint.id] / np.linalg.norm(data.xaxis[joint.id])
        centre = data.geom_xpos[handle].mean(axis=0)
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
        reach = []
        for g in handle:
            local = model.geom_aabb[g, :3] + corners * model.geom_aabb[g, 3:]  # (8, 3) box corners
            world = data.geom_xpos[g] + local @ data.geom_xmat[g].reshape(3, 3).T
            reach.append((world - centre) @ axis)
        q0 = float(data.qpos[joint.qposadr[0]])
        drawer = slide and spec.get('drawer') is True  # a drawer: the handle slides with the joint
        if 'closed_qpos' in spec and drawer:
            centre = centre + axis * (float(spec['closed_qpos']) - q0)
        elif 'closed_qpos' in spec:  # the handle where it is when the door is shut, not where it starts
            centre = data.xanchor[joint.id] + rotate(axis, float(spec['closed_qpos']) - q0, centre - data.xanchor[joint.id])
        if drawer:
            reach = [np.zeros(1)]  # the palm goes to the handle's centre
        doors.append({'spec': spec, 'qpos': int(joint.qposadr[0]), 'range': model.jnt_range[joint.id].copy(),
                      'closed': float(spec.get('closed_qpos', data.qpos[joint.qposadr[0]])),  # a door that is open now: its shut value
                      'anchor': data.xanchor[joint.id].copy(), 'axis': data.xaxis[joint.id].copy(),
                      'handle': centre, 'bar': (float(min(r.min() for r in reach)), float(max(r.max() for r in reach))),
                      'geoms': np.array([g for g in range(model.ngeom) if model.geom_bodyid[g] in bodies]),
                      **({'drawer': True} if drawer else {})})
    return doors


def rotate(axis, angle, v):
    axis = axis / np.linalg.norm(axis); c, s = np.cos(angle), np.sin(angle)
    return v * c + np.cross(axis, v) * s + axis * np.dot(axis, v) * (1 - c)


def hand_angle(door, point):
    """Signed angle of ``point`` around the hinge, measured from the closed handle."""
    axis = door['axis'] / np.linalg.norm(door['axis'])
    if door.get('drawer'):  # a drawer: the hand's travel along the slide from the closed handle
        return float(np.dot(point - door['handle'], axis))
    flat = lambda v: v - axis * np.dot(v, axis)
    v0, v = flat(door['handle'] - door['anchor']), flat(point - door['anchor'])
    return float(np.arctan2(np.dot(axis, np.cross(v0, v)), np.dot(v0, v)))


def handle_point(door, angle):
    if door.get('drawer'):
        return door['handle'] + door['axis'] / np.linalg.norm(door['axis']) * angle
    return door['anchor'] + rotate(door['axis'], angle, door['handle'] - door['anchor'])


def palm(frame, names, side):
    return (frame[names.index(f'{side}_wrist'), :3, 3] + frame[names.index(f'{side}_middle1'), :3, 3]) / 2


def plan(doors, frames, names, parents, times, recorded=None):
    """Door angles (F, D), relative to closed, and frames with each palm moved onto its handle.
    ``recorded`` (F, D): the doors' own angles, followed before the first contact by doors whose
    spec says ``"from_recorded": true``."""
    frames = frames.copy()
    angles = np.zeros((len(frames), len(doors)))
    report = []
    for k, door in enumerate(doors):
        side, windows = door['spec']['hand'], door['spec']['contact_s']
        lo, hi = door['range'] - door['closed']
        if 'max_deg' in door['spec']:  # open less than the joint allows (e.g. a knee in the swing)
            cap = np.radians(door['spec']['max_deg']); lo, hi = max(lo, -cap), min(hi, cap)
        held, contact = 0., np.zeros(len(frames))
        hand = np.unwrap([hand_angle(door, palm(f, names, side)) for f in frames])
        start = None
        follow = recorded is not None and door['spec'].get('from_recorded') is True
        rejoin = recorded is not None and door['spec'].get('rejoin_recorded') is True
        last, joined, sign0 = max(w[1] for w in windows), False, None
        release = np.radians(door['spec']['release_deg']) if 'release_deg' in door['spec'] else None
        coast, left = float(door['spec'].get('coast_s', .5)), None
        for i, t in enumerate(times):
            window = next((w for w in windows if w[0] <= t <= w[1]), None)
            if follow and window is None and start is None:
                held = float(np.clip(recorded[i, k], lo, hi))  # not yet touched: where it is
            elif rejoin and window is None and t > last:
                # After her last contact the door stays where she left it until the
                # ``recorded`` angle reaches it (within 1 deg, or crosses it), then follows it.
                rec = float(np.clip(recorded[i, k], lo, hi)); sign = np.sign(rec - held)
                sign0 = sign if sign0 is None else sign0
                joined = joined or abs(rec - held) < np.radians(1.) or sign != sign0
                held = rec if joined else held
            elif window is not None:
                if start is None or start[0] is not window:
                    # Grab: remember the door and hand angles; for a closing window, the gain that
                    # brings the door shut when the hand finishes its own turn.
                    end = int(np.argmin(np.abs(times - window[1])))
                    turn = hand[end] - hand[i]
                    goal = {'close': 0., 'open': hi if abs(hi) >= abs(lo) else lo}.get(window[2] if len(window) > 2 else None)
                    if release is not None and len(window) > 2 and window[2] == 'close':
                        goal = float(np.copysign(min(release, abs(held)), held))  # let go short of shut
                    gain = (goal - held) / turn if goal is not None and abs(turn) > 1e-3 else 1.
                    start = (window, held, hand[i], gain)
                aim = {'close': 0., 'open': hi if abs(hi) >= abs(lo) else lo}.get(window[2] if len(window) > 2 else None)
                if door['spec'].get('drive') == 'time' and aim is not None:
                    # A knob or lever turned by the fingers: the angle eases from where it was to the
                    # window's goal over the window, whatever the palm does (the palm stays on it).
                    u = smooth(np.clip((t - window[0]) / max(window[1] - window[0], 1e-6), 0., 1.))
                    held = float(np.clip(start[1] + u * (aim - start[1]), lo, hi))
                else:
                    held = float(np.clip(start[1] + start[3] * (hand[i] - start[2]), lo, hi))
                left = (window, held)
            elif release is not None and left is not None and len(left[0]) > 2 and left[0][2] == 'close':
                # Let go short of shut: the door swings on and shuts over coast_s.
                held = left[1] * (1 - smooth(np.clip((t - left[0][1]) / max(coast, 1e-6), 0., 1.)))
            elif abs(held) < SNAP_RAD:
                held = 0.
            angles[i, k] = held
            # Eased attachment weight: ramps in before and out after each window.
            contact[i] = max([smooth(min((t - w[0] + EASE_S) / EASE_S, (w[1] + EASE_S - t) / EASE_S)) for w in windows] + [0.])
        # Short moving average removes jitter from the hand's own tremor without lagging the door.
        kernel = np.ones(3) / 3
        angles[:, k] = np.convolve(np.pad(angles[:, k], 1, mode='edge'), kernel, mode='valid')
        gaps = []
        attach = door['spec'].get('attach_hand', True)
        for i in range(len(frames)):
            if attach and contact[i] > 0:
                target = handle_point(door, angles[i, k])
                axis = door['axis'] / np.linalg.norm(door['axis'])
                along = np.clip(np.dot(palm(frames[i], names, side) - target, axis), *door.get('bar', (0., 0.)))
                target = target + axis * along
                # arm_correction steers the middle-finger base; offset it so the palm centre lands.
                knuckle = frames[i][names.index(f'{side}_middle1'), :3, 3]
                frames[i] = arm_correction(frames[i], names, parents, side,
                                           target + knuckle - palm(frames[i], names, side), contact[i])
                if contact[i] >= 1:
                    gaps.append(float(np.linalg.norm(palm(frames[i], names, side) - target)))
        report.append({'joint': door['spec']['joint'], 'hand': side, 'contact_s': windows, 'hand_attached': attach,
                       'max_open_deg': float(np.degrees(np.abs(angles[:, k]).max())),
                       'final_deg': float(np.degrees(angles[-1, k])),
                       'max_palm_handle_gap_m': max(gaps) if gaps else None})
    return frames, angles, report


def apply(model, data, doors, angles):
    """Set door joints (closed value + angle) and recompute kinematics. A door spec with ``"show_site"`` (e.g. a
    stove knob's burner flame) also lights that site (alpha ``site_alpha``, default .5 like the native stove flame)
    while the joint is turned at least ``site_on_deg`` (default 20) from shut."""
    import mujoco
    for door, angle in zip(doors, angles):
        data.qpos[door['qpos']] = door['closed'] + angle
        name = door['spec'].get('show_site')
        if name:
            site = model.site(name).id
            model.site_group[site] = 5
            lit = abs(float(angle)) >= np.radians(float(door['spec'].get('site_on_deg', 20.)))
            model.site_rgba[site, 3] = float(door['spec'].get('site_alpha', .5)) if lit else 0.
    mujoco.mj_forward(model, data)
