"""The reactive person's motion: motion-capture segments composed toward goals.

The person is not a fixed clip. A controller picks goals (an idle spot, a place to stand for the act, a place to
walk off to), plans a floor route around the kitchen and the robot, and composes the motion from a segment library:

- **Library.** Takes from the motion library directory (``index.json`` + per-take trajectories), each moved to start
  at the origin facing +X; sampled at any time by blending neighbouring frames on parent-relative transforms (bones
  keep their lengths).
- **Walking.** ``walk_start`` + n x ``walk_loop`` (its seamless loop window) + ``walk_stop`` are chained into one
  straight walk, n chosen so its length matches the route; the walk is then laid onto the route by arc length: the
  clip's progress along +X becomes progress along the route, its sideways sway an offset along the route normal, its
  heading an offset from the route tangent. The clip keeps its gait; the route decides where the pelvis goes. Small
  length mismatches are absorbed by stretching (``MAX_STRETCH``).
- **Turning.** Before and after a walk, the turn-in-place take whose measured turn is closest to the needed one plays
  at the person's spot; the remainder is ramped in about the pelvis.
- **Routes.** A* on a floor grid: kitchen geometry between ankle and head height and the robot (its geometry now,
  with ``ROBOT_CLEARANCE_M``) are obstacles inflated by the body radius; the route is shortened by line of sight and
  smoothed.
- **Acting.** The act (a segment of the scene's motion, placed by ``robohd.closed_loop``) starts where its first frame
  puts the pelvis (the stand pose); ``loop`` repeats part of it until ``leave``.
- **Schedule.** ``Composer``: idle (at a spot 2.2-4.5 m walk from the stand pose, kept away from where the robot
  works) -> approach -> wait -> act -> leave -> done, advanced by the caller's per-step conditions (approach, act,
  cancel, leave). She can also start acting or waiting at the stand pose. While walking she yields to the robot ahead
  (replanning every ``REPLAN_S``, at most ``MAX_YIELD_S`` before she goes past, logged); the walk-off spot is chosen
  when she leaves, farthest from the robot.

Everything is a pure function of the library, the kitchen geometry and the robot's state; the gymnasium wrapper
(``robohd.closed_loop``) supplies those and applies poses and effects.
"""
import heapq
import json
from pathlib import Path

import numpy as np

from robohd.scene.skeleton import blend, chain, heading, local_frame

BODY_RADIUS_M = .25  # half a person's shoulder width plus some arm swing; kitchen aisles are ~1 m
ROBOT_CLEARANCE_M = .3
GRID_M = .05
PLAN_MARGIN_M = .05  # routes are planned with this much extra room, then smoothed and checked at the body radius
STEP_BACK_M = (.05, .1, .15, .2, .25)  # how far a turn away from a counter may step back while turning
TIGHT_RADIUS_M, END_ZONE_M = .15, .6  # near a route's ends (a stand pose at a counter) cells clear at this radius are walkable
SNUG_RADIUS_M, SNUG_ZONE_M = .08, .3  # right at a stand pose closer than TIGHT_RADIUS_M to a counter, cells clear at this radius open
STAND_ROBOT_M = .05  # a stand pose is not inside the robot's start geometry (it moves; the person waits or yields at run time)
MAX_STRETCH = .4  # beyond this the walk is compressed or stretched visibly (logged)
BLEND_S = .25


def rot_z(yaw):
    c, s = np.cos(yaw), np.sin(yaw); m = np.eye(4); m[:2, :2] = [[c, -s], [s, c]]; return m


def place(frames, yaw, xy, pivot=None):
    """Turn frames by ``yaw`` about the vertical through ``pivot`` (xy, default origin), then shift by ``xy``."""
    pivot = np.zeros(2) if pivot is None else np.asarray(pivot, float)
    m = rot_z(yaw); m[:2, 3] = np.asarray(xy, float) + pivot - m[:2, :2] @ pivot
    return np.einsum('ij,...jk->...ik', m, frames)


def canonical(frames, names, k=0):
    """Frames moved so frame k's pelvis is at the origin (xy) facing +X."""
    p = frames[k, 0, :2, 3]; return place(place(frames, 0., -p), -heading(frames[k], names), (0., 0.))


class Library:
    def __init__(self, root):
        root = Path(root); index = json.loads((root / 'index.json').read_text())
        self.fps, self.names, self.takes = index['fps'], index['names'], index['takes']
        self.root, self.cache = root, {}
        with np.load(root / 'takes' / self.takes[0]['filename'] / 'trajectory.npz') as d: self.parents = d['parents'].copy()

    def role(self, role, k=0):
        """The k-th take of a role (cyclic): its index row and canonical (transforms, hand, phase)."""
        rows = [t for t in self.takes if t['role'] == role]
        if not rows: raise KeyError(f'No takes for role {role}')
        row = rows[k % len(rows)]
        if row['filename'] not in self.cache:
            with np.load(self.root / 'takes' / row['filename'] / 'trajectory.npz') as d:
                T, H, P = d['transforms'], d['hand'], d['phase']
            m = canonical(T, self.names); shift = m[0, 0] @ np.linalg.inv(T[0, 0])  # the same rigid move for the hand frames
            self.cache[row['filename']] = (m, np.einsum('ij,...jk->...ik', shift, H), P)
        return row, self.cache[row['filename']]

    def turns(self):
        return [(t['role'], i, t['turn_deg']) for i, t in enumerate(self.takes) if t['role'].startswith('turn_') and 'repeated' not in t['role']]


def sample(frames, t, fps, parents):
    """Pose at time t (s) between frames, blended on parent-relative transforms."""
    x = np.clip(t * fps, 0, len(frames) - 1); i = int(np.floor(x)); j = min(i + 1, len(frames) - 1)
    return frames[i] if j == i or x == i else blend(frames[i], frames[j], x - i, parents)


# --- routes -----------------------------------------------------------------------------------
class Grid:
    """Floor occupancy over the kitchen's floor extent; boxes are (lo, hi) arrays."""

    def __init__(self, floor_lo, floor_hi, obstacles, radius=BODY_RADIUS_M, cell=GRID_M):
        self.lo, self.cell = np.asarray(floor_lo[:2], float), cell
        self.shape = tuple(np.maximum(1, np.ceil((np.asarray(floor_hi[:2]) - self.lo) / cell).astype(int)))
        self.boxes, self.radius = obstacles, radius
        self.static = self._rasterize(obstacles, radius); self.blocked = self.static.copy()
        self.static_plan = self._rasterize(obstacles, radius + PLAN_MARGIN_M); self.plan = self.static_plan.copy()
        self.tight = self._rasterize(obstacles, TIGHT_RADIUS_M); self.robot_tight = np.zeros(self.shape, bool)
        self.snug = self._rasterize(obstacles, SNUG_RADIUS_M)  # right at the point: a pelvis closer to a counter than TIGHT_RADIUS_M

    def _rasterize(self, boxes, radius):
        occ = np.zeros(self.shape, bool); lo, hi = boxes
        for a, b in zip(lo, hi):
            i0, j0 = np.floor((a[:2] - radius - self.lo) / self.cell).astype(int); i1, j1 = np.ceil((b[:2] + radius - self.lo) / self.cell).astype(int)
            occ[max(0, i0):max(0, i1), max(0, j0):max(0, j1)] = True
        return occ

    def with_robot(self, robot_boxes, clearance=ROBOT_CLEARANCE_M):
        robot = self._rasterize(robot_boxes, BODY_RADIUS_M + clearance); self.robot_tight = self._rasterize(robot_boxes, TIGHT_RADIUS_M)
        self.blocked, self.plan = self.static | robot, self.static_plan | robot; return self

    def cell_of(self, xy): return tuple(np.clip(np.floor((np.asarray(xy)[:2] - self.lo) / self.cell).astype(int), 0, np.array(self.shape) - 1))
    def xy_of(self, c): return self.lo + (np.asarray(c) + .5) * self.cell
    def free(self, xy): return not self.blocked[self.cell_of(xy)]

    def route(self, start, goal):
        """Smoothed shortest free route start -> goal (the two end cells are treated as free), or None."""
        s, g = self.cell_of(start), self.cell_of(goal); occ = self._ends(self.plan, start, goal)
        steps = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
        dist, prev, heap = {s: 0.}, {}, [(0., s)]
        while heap:
            _, c = heapq.heappop(heap)
            if c == g: break
            for dx, dy in steps:
                n = (c[0] + dx, c[1] + dy)
                if not (0 <= n[0] < self.shape[0] and 0 <= n[1] < self.shape[1]) or occ[n]: continue
                if dx and dy and (occ[c[0] + dx, c[1]] or occ[c[0], c[1] + dy]): continue
                nd = dist[c] + np.hypot(dx, dy)
                if nd < dist.get(n, np.inf):
                    dist[n], prev[n] = nd, c; heapq.heappush(heap, (nd + np.hypot(g[0] - n[0], g[1] - n[1]), n))
        if g not in dist: return None
        cells = [g]
        while cells[-1] != s: cells.append(prev[cells[-1]])
        cells = cells[::-1]; keep = [cells[0]]; i = 0  # line-of-sight shortcuts
        while i < len(cells) - 1:
            j = len(cells) - 1
            while j > i + 1 and not self._sight(cells[i], cells[j], occ): j -= 1
            keep.append(cells[j]); i = j
        pts = np.array([self.xy_of(c) for c in keep]); pts[0], pts[-1] = np.asarray(start)[:2], np.asarray(goal)[:2]
        for rounds in (2, 1, 0):
            out = smooth_route(pts, rounds)
            if self.clear(out): return out
        return out

    def clear(self, pts, ends_m=.3):
        """Every point of the route (but its first and last ``ends_m``) is free at the body radius."""
        L = route_length(pts)
        return all(self.free(along(pts, s)[0]) for s in np.arange(ends_m, max(ends_m, L - ends_m), self.cell / 2))

    def reach(self, goal):
        """Walking distance (m) from every cell to ``goal`` over free cells (np.inf where unreachable)."""
        import collections
        g = self.cell_of(goal); occ = self._ends(self.plan, goal)
        dist = np.full(self.shape, np.inf); dist[g] = 0.; q = collections.deque([g])
        while q:  # 4-connected breadth-first flood: cheap and enough to rank spots
            c = q.popleft(); d = dist[c] + self.cell
            for n in ((c[0] + 1, c[1]), (c[0] - 1, c[1]), (c[0], c[1] + 1), (c[0], c[1] - 1)):
                if 0 <= n[0] < self.shape[0] and 0 <= n[1] < self.shape[1] and not occ[n] and dist[n] > d:
                    dist[n] = d; q.append(n)
        return dist

    def _ends(self, occ, *points):
        """``occ`` with the cells within END_ZONE_M of each point that clear the kitchen and the robot at
        TIGHT_RADIUS_M opened, so a route can leave or reach a pose standing at a counter or beside the robot."""
        occ = occ.copy(); ij = np.stack(np.meshgrid(np.arange(self.shape[0]), np.arange(self.shape[1]), indexing='ij'), -1)
        for p in points:  # a person standing close to the robot may step out of its margin, never into it
            near = np.linalg.norm(self.lo + (ij + .5) * self.cell - np.asarray(p)[:2], axis=-1) < END_ZONE_M
            occ[near & ~self.tight & ~self.robot_tight] = False; occ[self.cell_of(p)] = False
            close = np.linalg.norm(self.lo + (ij + .5) * self.cell - np.asarray(p)[:2], axis=-1) < SNUG_ZONE_M
            occ[close & ~getattr(self, 'snug', self.tight) & ~self.robot_tight] = False
        return occ

    def _sight(self, a, b, occ):
        n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) * 2 + 1
        return not any(occ[int(round(a[0] + (b[0] - a[0]) * t)), int(round(a[1] + (b[1] - a[1]) * t))] for t in np.linspace(0, 1, n))


def smooth_route(pts, rounds=2):
    """Chaikin corner cutting, end points kept."""
    for _ in range(rounds):
        if len(pts) < 3: break
        q = [pts[0]]
        for a, b in zip(pts[:-1], pts[1:]): q += [.75 * a + .25 * b, .25 * a + .75 * b]
        q.append(pts[-1]); pts = np.array(q)
    return pts


def route_length(pts): return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def along(pts, s):
    """Point, unit tangent and normal at arc length s (clamped) along a polyline."""
    seg = np.diff(pts, axis=0); L = np.linalg.norm(seg, axis=1); cum = np.r_[0, np.cumsum(L)]
    s = float(np.clip(s, 0, cum[-1])); k = int(np.clip(np.searchsorted(cum, s, side='right') - 1, 0, len(L) - 1))
    t = seg[k] / max(L[k], 1e-9); p = pts[k] + t * (s - cum[k])
    return p, t, np.array([-t[1], t[0]])


def route_heading(pts, s, window=.3):
    """Tangent heading at s, averaged over a short window (smooth turning at corners)."""
    a, _, _ = along(pts, s - window); b, _, _ = along(pts, s + window); d = b - a
    return float(np.arctan2(d[1], d[0]))


# --- motion composition -----------------------------------------------------------------------
PACE = .8  # time scale of the library's walking (its normal pace is ~1.3 m/s, fast for a kitchen)


def walk_parts(lib, keep=3):
    """(start, loop cycle, stop) canonical frame sets, the ``keep`` best-joining take triples: each loop
    take's cycle with the start take trimmed to end on its first pose and the stop take trimmed to begin
    on its last pose (trim_start / trim_stop), ranked by the summed pose errors at the joins."""
    if getattr(lib, '_walk_parts', None) is not None: return lib._walk_parts
    n = lambda role: sum(t['role'] == role for t in lib.takes)
    out = []
    for j in range(n('walk_loop')):
        row, (L, _, _) = lib.role('walk_loop', j); lw = row['loop']; cyc = L[lw['start']:lw['end']]
        F = _features(L[[lw['start'], lw['end']]], lib.names)
        for i in range(n('walk_start')):
            _, (S, _, _) = lib.role('walk_start', i); a, b = trim_start(S, lib.names, lib.fps, F[0])
            es = float(np.linalg.norm(_features(S[b:b + 1], lib.names) - F[0]))
            for k in range(n('walk_stop')):
                _, (P, _, _) = lib.role('walk_stop', k); c, e = trim_stop(P, lib.names, lib.fps, F[1])
                ep = float(np.linalg.norm(_features(P[c:c + 1], lib.names) - F[1]))
                out.append((es + ep + lw['pose_error'], S[a:b + 1], cyc, P[c:e + 1], (i, j, k)))
    out.sort(key=lambda x: x[0]); lib._walk_parts = out[:keep]
    return lib._walk_parts


def _chain(lib, parts):
    hand = lambda f: np.tile(np.eye(4), (len(f), 1, 1)); phase = lambda f: np.array(['walk_to'] * len(f))
    frames, _, _, _ = chain([(f, hand(f), phase(f)) for f in parts], 0, BLEND_S, lib.names, lib.parents, lib.fps)
    return canonical(frames, lib.names)


def straight_walk(lib, length, k=0, pace=PACE):
    """Canonical trimmed start + n loop cycles + stop (facing +X) whose progress best matches ``length``,
    slowed to ``pace``; returns (frames at the library frame rate, progress m)."""
    _, S, cyc, P, _ = walk_parts(lib)[k % len(walk_parts(lib))]
    best = None
    for n in range(0, 30):
        frames = _chain(lib, [S] + [cyc] * n + [P]); progress = frames[-1, 0, 0, 3]
        if best is None or abs(progress - length) < abs(best[1] - length): best = (frames, progress)
        if progress > length: break
    frames, progress = best
    m = int(round((len(frames) - 1) / pace)) + 1
    return np.stack([sample(frames, q * pace / lib.fps, lib.fps, lib.parents) for q in range(m)]), progress


def lay_on_route(frames, names, pts, progress):
    """Bend a canonical straight walk onto a route by arc length (see module docs). The take's sideways drift by its
    end is ramped out along it (the sway stays), so the walk ends on the route's end and not beside it."""
    L = route_length(pts); scale = L / max(progress, 1e-6); out = frames.copy()
    x_end, y_end = frames[-1, 0, 0, 3], frames[-1, 0, 1, 3]
    for f in range(len(frames)):
        x, y = frames[f, 0, 0, 3], frames[f, 0, 1, 3]; y_on = y - y_end * np.clip(x / max(x_end, 1e-6), 0, 1); p, t, n = along(pts, x * scale)
        yaw = route_heading(pts, x * scale)
        m = rot_z(yaw); m[:2, 3] = p + y_on * n - m[:2, :2] @ np.array([x, y])
        out[f] = m @ frames[f]
    return out, scale


def turn_in_place(lib, frames_from, delta, k=0):
    """A turn take placed at the current pose, plus a ramped remainder so it ends exactly ``delta`` (rad) turned; the
    take's own steps away from the spot are ramped out the same way, so she ends where she started."""
    takes = lib.turns()
    if abs(np.degrees(delta)) < 20: return None
    role, i, deg = min(takes, key=lambda t: abs(t[2] - np.degrees(delta)))
    row, (T, _, _) = lib.role(role, k)
    a, b = trim_turn(T, lib.names, lib.fps); T = canonical(T[a:b + 1], lib.names)
    turned = np.unwrap([heading(f, lib.names) for f in T]); rest = delta - (turned[-1] - turned[0])
    u = np.linspace(0, 1, len(T)); u = u * u * (3 - 2 * u)
    T = np.stack([place(T[f][None], rest * u[f], (0., 0.), pivot=T[f, 0, :2, 3])[0] for f in range(len(T))])
    drift = T[-1, 0, :2, 3] - T[0, 0, :2, 3]; T = np.stack([place(T[f][None], 0., -drift * u[f])[0] for f in range(len(T))])
    yaw0 = heading(frames_from, lib.names)
    return place(T, yaw0, frames_from[0, :2, 3])


# --- the episode controller -------------------------------------------------------------------
def act_segment(person, from_s, to_s, fps, lib):
    """Frames ``from_s``..``to_s`` (clip seconds) of the scene's person, resampled to the library's frame rate, in
    the motion's own world coordinates."""
    T = person['transforms']; src = person['fps']
    a, b = max(0, int(round(from_s * src))), min(len(T) - 1, int(round(to_s * src)))
    seg = T[a:b + 1]; n = int(round((len(seg) - 1) / src * lib.fps)) + 1
    return np.stack([sample(seg, k / lib.fps, src, lib.parents) for k in range(n)])


class Composer:
    """One episode's person: goals, routes and composed motion (see module docs).

    ``plan(grid, candidates, robot_boxes, accept)`` picks the first (``shuffle``: a random) act placement (frames in world
    coordinates, a candidate's first frame is the stand pose) that ``accept``s and whose stand pose
    keeps STAND_ROBOT_M from the robot, plus an idle spot and a walk-off spot reachable from it; or
    returns None. ``step(approach, act, cancel, leave, robot_boxes)`` advances one control step and
    returns the pose (J x 4 x 4) to show: idle until ``approach``, walk to the stand pose and wait until
    ``act`` (``cancel`` there walks off without acting), play the act (repeating its ``loop`` window
    until ``leave``), walk off. ``act_frame`` is the act frame being shown (library frame rate) while
    ``state == 'act'``; ``events`` logs the episode.
    """
    IDLE_AVOID_M = 1.0
    YIELD_AHEAD_M, REPLAN_S, MAX_YIELD_S, IDLE_RANGE_M, IDLE_MIN_M, LEAVE_RANGE_M = 1.0, 1.0, 5.0, (2.2, 4.5), 1.0, (1.5, 5.0)  # idle spots: walking distance, beyond the shortest natural walk (~1.8 m)

    def __init__(self, lib, loop=None, control_hz=20, rng=None, leave_xy=None, clearance=None):
        """``clearance(frames)``: her body's smallest clearance (m, < 0 overlaps) to the kitchen over ``frames``; a turn
        that leaves a counter and steps into it steps back while turning (``_step_back``). Held props are not checked."""
        self.lib, self.loop_window, self.dt, self.fixed_leave, self.clearance = lib, loop, 1. / control_hz, leave_xy, clearance
        self.rng = rng if rng is not None else np.random.default_rng(0)

    # planning -----------------------------------------------------------------------------
    def plan(self, grid, candidates, robot_boxes, accept, need_idle=True, avoid_xy=None, robot_at_stand=True, shuffle=False):
        """``need_idle`` False (she starts at her place): no idle spot is needed at the start; the leave spot is chosen
        when she leaves. ``avoid_xy``: where the robot will work (task objects, fixtures): idle spots keep IDLE_AVOID_M
        from them when the room allows. ``robot_at_stand`` False (she walks over later, after the robot has moved): the
        robot's start pose neither blocks her stand pose nor the walk to it (she yields to it at run time)."""
        self.grid, start_grid = grid, Grid.__new__(Grid)
        start_grid.__dict__.update(grid.__dict__)
        if robot_at_stand: start_grid.with_robot(robot_boxes)
        robot_zone = grid._rasterize(robot_boxes, STAND_ROBOT_M)  # standing clearance: the body capsules (accept) and the robot
        fits, why = [], {'robot_at_stand': 0, 'rejected': 0}
        for info, frames in candidates:
            if robot_at_stand and robot_zone[grid.cell_of(frames[0, 0, :2, 3])]: why['robot_at_stand'] += 1
            elif not accept(frames): why['rejected'] += 1
            else: fits.append((info, frames))
        if not fits: return None, {'reason': 'no act placement fits', 'candidates': len(candidates), **why, **getattr(accept, 'why', {})}
        if shuffle: fits = [fits[i] for i in self.rng.permutation(len(fits))]  # any fitting placement, not the first in order
        for info, frames in fits:
            stand = frames[0, 0, :2, 3]; walk = start_grid.reach(stand)
            cells = np.argwhere(np.isfinite(walk) & ~start_grid.blocked)
            pts = start_grid.lo + (cells + .5) * start_grid.cell; far = walk[tuple(cells.T)]
            within = (far > self.IDLE_RANGE_M[0]) & (far < self.IDLE_RANGE_M[1])
            if not within.any() and (far >= self.IDLE_MIN_M).any():  # a cramped spot: the farthest reachable floor, at least IDLE_MIN_M away
                within = far >= np.sort(far[far >= self.IDLE_MIN_M])[-min(20, int((far >= self.IDLE_MIN_M).sum()))]
                info = {**info, 'idle_fallback': True}
            pts = pts[within]
            if avoid_xy is not None and len(avoid_xy) and len(pts):
                clear = np.min(np.linalg.norm(pts[:, None] - np.asarray(avoid_xy)[None], axis=-1), 1) >= self.IDLE_AVOID_M
                if clear.any(): pts = pts[clear]; info = {**info, 'idle_avoids_task': True}
            self.rng.shuffle(pts)
            if not len(pts) and not need_idle: pts = stand[None]; info = {**info, 'idle_unneeded': True}
            if len(pts):
                self.idle_xy, self.leave_xy, self.frames_act = pts[0], pts[min(1, len(pts) - 1)], frames
                return True, {**info, 'stand': stand.round(3).tolist(), 'idle': pts[0].round(3).tolist(),
                              'leave': self.leave_xy.round(3).tolist(), 'fitting': len(fits)}
        return None, {'reason': 'no reachable idle spot', 'fitting': len(fits)}

    # motion pieces ------------------------------------------------------------------------
    def _idle_at(self, xy, yaw, k=0):
        row, (T, _, _) = self.lib.role('idle_hub', k); lw = row.get('loop') or {'start': 0, 'end': len(T) - 1}
        return place(T[lw['start']:lw['end']], yaw, xy), True  # (frames, loops)

    def _go(self, goal, face_yaw, robot_boxes):
        """Turn toward the route, walk it, turn to ``face_yaw``: frames, or None if no route."""
        here, pts = self.pose, None
        for clearance in (ROBOT_CLEARANCE_M, .1, None):  # squeeze past a robot beside the person; last resort: ignore it (logged)
            grid = Grid.__new__(Grid); grid.__dict__.update(self.grid.__dict__)
            if clearance is not None: grid.with_robot(robot_boxes, clearance)
            pts = grid.route(here[0, :2, 3], goal)
            if pts is not None:
                if clearance is None: self.events['route_ignored_robot'] = self.events.get('route_ignored_robot', 0) + 1
                self.route_ignores_robot = clearance is None  # no yielding on it: the only way out goes past the robot
                break
        if pts is None or route_length(pts) < .3: return None if pts is None else self._turn_only(face_yaw)
        pieces, pose = [], here
        t = self._step_back(turn_in_place(self.lib, pose, wrap(route_heading(pts, 0.) - heading(pose, self.lib.names)), int(self.rng.integers(3))))
        if t is not None: pieces.append(t); pose = t[-1]
        walk, progress = straight_walk(self.lib, route_length(pts), int(self.rng.integers(3)))
        walk, scale = lay_on_route(walk, self.lib.names, np.vstack([pose[0, :2, 3], pts[1:]]), progress)
        if abs(scale - 1) > MAX_STRETCH: self.events['stretch_exceeded'] = round(float(scale), 3)
        pieces.append(walk); pose = walk[-1]
        t = turn_in_place(self.lib, pose, wrap(face_yaw - heading(pose, self.lib.names)), int(self.rng.integers(3)))
        if t is not None: pieces.append(t)
        self.route = pts
        return pieces

    def _step_back(self, t):
        """A turn whose steps go into the kitchen (she turns away from a counter she stood snug at), moved while
        turning by the shortest of STEP_BACK_M in 8 directions that clears it (the clearest of those); else as it is."""
        if t is None or self.clearance is None or self.clearance(t) >= 0: return t
        u = np.linspace(0, 1, len(t)); u = u * u * (3 - 2 * u)
        for dist in STEP_BACK_M:
            best = None
            for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
                s = t.copy(); s[:, :, :2, 3] += (u[:, None] * dist * np.array([np.cos(a), np.sin(a)]))[:, None]
                g = self.clearance(s)
                if g >= 0 and (best is None or g > best[0]): best = (g, s)
            if best is not None: self.events['stepped_back_m'] = dist; return best[1]
        self.events['turn_tight'] = self.events.get('turn_tight', 0) + 1
        return t

    def _turn_only(self, face_yaw):
        t = turn_in_place(self.lib, self.pose, wrap(face_yaw - heading(self.pose, self.lib.names)))
        return [t] if t is not None else []

    def _queue(self, pieces, loop=False):
        """Replace the current motion with ``pieces`` (blended in from the shown pose)."""
        self.pieces, self.piece, self.t, self.loop = list(pieces), 0, 0., loop
        self.blend_from, self.blend_t = self.pose.copy(), 0.

    def _advance(self):
        fps = self.lib.fps; self.t += self.dt
        while self.piece < len(self.pieces) and self.t * fps >= len(self.pieces[self.piece]) - 1:
            if self.loop and self.piece == len(self.pieces) - 1: self.t -= (len(self.pieces[self.piece]) - 1) / fps; break
            self.t -= (len(self.pieces[self.piece]) - 1) / fps; self.piece += 1
        if self.piece >= len(self.pieces): return False
        pose = sample(self.pieces[self.piece], self.t, fps, self.lib.parents)
        if self.blend_from is not None:
            self.blend_t += self.dt; w = min(1., self.blend_t / BLEND_S); w = w * w * (3 - 2 * w)
            pose = blend(self.blend_from, pose, w, self.lib.parents)
            if w >= 1: self.blend_from = None
        self.pose = pose
        return True

    # episode ------------------------------------------------------------------------------
    @property
    def stand_yaw(self): return heading(self.frames_act[0], self.lib.names)

    @property
    def act_frame(self): return self.t * self.lib.fps if self.state == 'act' else None

    def start(self, acting=False, waiting=False):
        """Idle at the idle spot, (``acting``) already doing the act at its place from the first frame, or (``waiting``)
        standing at her place from the first frame, waiting for ``act``."""
        self.events = {'approach_step': None, 'arrive_step': None, 'act_start_step': None, 'act_end_step': None, 'cancel_step': None,
                       'loops': 0, 'yield_steps': 0, 'replans': 0, 'walk_off_step': None}
        self.n, self.route, self.yield_t, self.yield_for, self.route_ignores_robot, self.loop_left = 0, None, 0., None, False, False
        if acting:
            self.pose = self.frames_act[0]; self.state = 'act'; self.events.update(approach_step=0, arrive_step=0, act_start_step=1)
            self._queue([self.frames_act]); self.blend_from = None; self.act_t0 = 0
            return self.pose
        if waiting:
            frames, _ = self._idle_at(self.frames_act[0, 0, :2, 3], self.stand_yaw, int(self.rng.integers(3)))
            self.pose = frames[0]; self.state = 'wait'; self.events.update(approach_step=0, arrive_step=0)
            self._queue([frames], loop=True); self.blend_from = None
            return self.pose
        yaw = float(np.arctan2(*(self.frames_act[0, 0, :2, 3] - self.idle_xy)[::-1]))
        frames, _ = self._idle_at(self.idle_xy, yaw, int(self.rng.integers(3)))
        self.pose = frames[0]; self.state = 'idle'
        self._queue([frames], loop=True); self.blend_from = None
        return self.pose

    def _blocked_ahead(self, robot_boxes):
        if self.route is None or self.state not in ('approach', 'leave') or getattr(self, 'route_ignores_robot', False): return False
        robot = self.grid._rasterize(robot_boxes, BODY_RADIUS_M + ROBOT_CLEARANCE_M * .5)  # the robot only: the route already avoids the kitchen
        here = self.pose[0, :2, 3]; d = np.linalg.norm(self.route - here, axis=1); s0 = route_length(np.vstack([self.route[:int(np.argmin(d)) + 1]]))
        end = route_length(self.route) - END_ZONE_M  # a route's first and last stretch leave or reach a pose beside the robot
        return any(robot[self.grid.cell_of(along(self.route, s)[0])] for s in np.arange(max(s0 + .2, END_ZONE_M), min(s0 + self.YIELD_AHEAD_M, end), GRID_M))

    def _stand_idle(self, yaw=None):
        frames, _ = self._idle_at(self.pose[0, :2, 3], heading(self.pose, self.lib.names) if yaw is None else yaw); self._queue([frames], loop=True)

    def step(self, approach, act, cancel, leave, robot_boxes):
        self.n += 1; e = self.events
        if self.state == 'idle' and approach:
            pieces = self._go(self.frames_act[0, 0, :2, 3], self.stand_yaw, robot_boxes)
            if pieces is not None: self.state = 'approach'; e['approach_step'] = self.n; self._queue(pieces)
        if self.state in ('approach', 'yield', 'wait') and cancel and e['act_start_step'] is None:  # only before the act
            e['cancel_step'] = self.n; self._leave(robot_boxes)
        if self.state in ('approach', 'leave') and self._blocked_ahead(robot_boxes):
            if self.state != getattr(self, 'yield_for', None): self.yield_t = 0.  # a new walk: its own patience
            self.resume = self.yield_for = self.state; self.state, self.wait_t = 'yield', 0.; self._stand_idle()
        if self.state == 'yield':
            e['yield_steps'] += 1; self.wait_t += self.dt; self.yield_t += self.dt
            if self.wait_t >= self.REPLAN_S:
                self.wait_t = 0.
                if self.resume == 'leave': self._pick_leave(robot_boxes)  # the robot may have parked in the way: re-choose
                goal = self.frames_act[0, 0, :2, 3] if self.resume == 'approach' else self.leave_xy
                face = self.stand_yaw if self.resume == 'approach' else heading(self.pose, self.lib.names)
                pieces = self._go(goal, face, robot_boxes)
                if pieces is not None:
                    self.state = self.resume; e['replans'] += 1; self._queue(pieces)
                    if self.yield_t >= self.MAX_YIELD_S: e['yield_gave_up'] = e.get('yield_gave_up', 0) + 1; self.route_ignores_robot = True  # stop waiting: go past (logged)
                    elif self._blocked_ahead(robot_boxes): self.state = 'yield'; self._stand_idle()
        if self.state == 'wait' and act:
            self.state = 'act'; e['act_start_step'] = self.n; self._queue([self.frames_act]); self.act_t0 = self.n
        if self.state == 'act' and self.loop_window is not None and leave and self.loop_window[0] <= self.t * self.lib.fps < self.loop_window[1]:
            self.loop_left = True  # latched: a ``leave`` that turns false again does not send her back into the loop
            self.t = self.loop_window[1] / self.lib.fps; self.blend_from, self.blend_t = self.pose.copy(), 0.  # leave now: on to the act's ending
        if self.state == 'act' and self.loop_window is not None and not leave and not self.loop_left and self.t * self.lib.fps >= self.loop_window[1]:
            self.t = self.loop_window[0] / self.lib.fps; e['loops'] += 1  # repeat the activity until ``leave``
            self.blend_from, self.blend_t = self.pose.copy(), 0.
        alive = self._advance()
        if self.state == 'approach' and not alive:
            self.state = 'wait'; e['arrive_step'] = self.n; self._stand_idle(self.stand_yaw); self._advance()
        if self.state == 'act' and not alive:
            e['act_end_step'] = self.n; self._leave(robot_boxes); alive = True  # the walk-off starts next step
        if self.state == 'leave' and not alive:
            self.state = 'done'; self._stand_idle(); self._advance()
        return self.pose

    def make_way(self, robot_boxes):
        """The robot is upon her: an act stops here and she walks off (logged)."""
        if self.state != 'act': return
        self.events['made_way_step'] = self.events['act_end_step'] = self.n; self._leave(robot_boxes)

    def retarget_act(self, frames):
        """Replace the act being played (e.g. with its palm moved onto a door handle) from the current frame on."""
        self.frames_act = frames
        if self.state == 'act': self.pieces = [frames]

    def _pick_leave(self, robot_boxes):
        """The walk-off spot, chosen when she leaves: a fixed ``leave_xy`` if given, else the floor reachable now (the
        robot where it is) between LEAVE_RANGE_M of walking that is farthest from the robot."""
        if self.fixed_leave is not None: self.leave_xy = np.asarray(self.fixed_leave, float); return
        grid = Grid.__new__(Grid); grid.__dict__.update(self.grid.__dict__); grid.with_robot(robot_boxes, .1)
        walk = grid.reach(self.pose[0, :2, 3]); cells = np.argwhere(np.isfinite(walk) & ~grid.plan)  # PLAN_MARGIN_M from walls: her shoulders as she stops
        if not len(cells): cells = np.argwhere(np.isfinite(walk) & ~grid.blocked)
        if not len(cells): return
        pts = grid.lo + (cells + .5) * grid.cell; far = walk[tuple(cells.T)]
        keep = (far >= self.LEAVE_RANGE_M[0]) & (far <= self.LEAVE_RANGE_M[1])
        if keep.any(): pts = pts[keep]
        robot = (robot_boxes[0] + robot_boxes[1]).mean(0)[:2] / 2 if len(robot_boxes[0]) else self.pose[0, :2, 3]
        self.leave_xy = pts[int(np.argmax(np.linalg.norm(pts - robot, axis=1)))]

    def _leave(self, robot_boxes):
        self.events['walk_off_step'] = self.n; self._pick_leave(robot_boxes)
        away = float(np.arctan2(*(self.leave_xy - self.pose[0, :2, 3])[::-1]))
        pieces = self._go(self.leave_xy, away, robot_boxes); self.events['leave_xy'] = np.round(self.leave_xy, 2).tolist()
        if pieces is None: self.state = 'done'; self._stand_idle()
        else: self.state = 'leave'; self._queue(pieces)


def wrap(a): return float((a + np.pi) % (2 * np.pi) - np.pi)


# --- walk transitions -------------------------------------------------------------------------
def _speed(T, fps, k=9):
    v = np.r_[0, np.linalg.norm(np.diff(T[:, 0, :2, 3], axis=0), axis=1) * fps]
    return np.convolve(v, np.ones(k) / k, 'same')


def _features(T, names):
    return np.stack([local_frame(T, names, k).ravel() for k in range(len(T))])


def trim_start(T, names, fps, join, rest=.05, steady=.85, search_s=1.):
    """The start-walking transition of a take: from just before it moves to the frame (once at
    ``steady`` of its cruising speed) whose pose best matches ``join`` (a loop's first pose)."""
    v = _speed(T, fps); cruise = np.median(v[len(v) // 2:])
    moving = np.flatnonzero(v > rest); a = max(0, (moving[0] if len(moving) else 0) - int(.2 * fps))
    fast = np.flatnonzero((np.arange(len(v)) > a) & (v >= steady * cruise)); t = fast[0] if len(fast) else len(T) - 1
    window = np.arange(t, min(len(T), t + int(search_s * fps)))
    b = int(window[np.argmin(np.linalg.norm(_features(T[window], names) - join, axis=1))])
    return a, b


def trim_stop(T, names, fps, join, rest=.05, steady=.9, search_s=1., hold_s=.4):
    """The stop transition of a take: from the frame (before it slows below ``steady`` of its cruising
    speed) whose pose best matches ``join`` (a loop's last pose) to ``hold_s`` after it stands still."""
    v = _speed(T, fps); cruise = np.median(v[:len(v) // 2])
    still = np.flatnonzero((np.arange(len(v)) > len(v) // 3) & (v < rest)); e = min(len(T) - 1, (still[0] if len(still) else len(T) - 1) + int(hold_s * fps))
    slow = np.flatnonzero((np.arange(len(v)) < e) & (v >= steady * cruise)); t = slow[-1] if len(slow) else 0
    window = np.arange(max(0, t - int(search_s * fps)), t + 1)
    a = int(window[np.argmin(np.linalg.norm(_features(T[window], names) - join, axis=1))])
    return a, e


def trim_turn(T, names, fps, rate_deg_s=15., pad_s=(.2, .35)):
    """The turning part of a turn-in-place take: from ``pad_s[0]`` before its heading starts changing to
    ``pad_s[1]`` after it settles."""
    yaw = np.degrees(np.unwrap([heading(f, names) for f in T])); rate = np.abs(np.gradient(yaw) * fps)
    rate = np.convolve(rate, np.ones(5) / 5, 'same'); moving = np.flatnonzero(rate > rate_deg_s)
    if not len(moving): return 0, len(T) - 1
    return max(0, moving[0] - int(pad_s[0] * fps)), min(len(T) - 1, moving[-1] + int(pad_s[1] * fps))
