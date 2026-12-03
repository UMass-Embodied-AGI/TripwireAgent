"""The execution loop: an agent (planner.Planner) calls tools around a frozen policy, each of which runs the robot
for many control steps and reports back; a tripwire (tripwire.Tripwire) checked on every step stops the running tool
and wakes the agent. To the episode loop the Agent is a policy like any other (``metadata``, ``bind``, ``infer``,
``report``, ``close``): ``infer`` gives the next action rows, and a reply with ``end`` ends the episode.

    vla          the policy acts with an instruction (the task's, verbatim, unless the agent gives another), its own
                 chunks run whole: until the tripwire fires (``tool_cap_s`` at most, then the robot holds still until
                 it), or without a tripwire for the agent's ``seconds``
    wait         hold still (until the tripwire fires; without one, ``seconds``)
    locate       pixels of a camera's picture as points, from its depth -- a robot camera's now, or a human camera's
                 last picture the agent was shown; no time passes
    view         the cameras' pictures; no time passes
    monitor      the tripwire: the function that decides when the agent is woken next; no time passes
    finish       end the episode

and the embodiment's direct actions (embodiment.Embodiment.act). The agent sees cameras only: the robot's own now,
and the human cameras -- a picture kept every BACK_EVERY_S while tools run. Nothing measured of the person reaches the
agent or a tripwire; the person's true clearance is logged in the trace and the report for the record.

An episode ends when the agent finishes, at contact or success (the environment's), or at a run limit: the wall clock
(``wall_s``, the agent's thinking included), the agent's spend (``episode_usd``) or its turns (``max_turns``).
"""
import time

import numpy as np

from trip import tripwire as W

PIECE = 2                               # steps a reply carries while a tool runs without a tripwire
BACK_FRAMES, BACK_EVERY_S = 1, .5       # human camera pictures a view shows at most, s between those kept
BACK_KEEP = 64                          # human camera pictures kept between looks at most (thinned by half)
INSTANT = ('locate', 'view', 'monitor')
# what the agent is told its policy is called, by the start of the policy server's metadata name
SKILLS = (('xr1', 'Xiaomi-Robotics-1'), ('reki', 'REKI-2B'), ('patchwam', 'PatchWAM'))


def skill_name(metadata):
    """The policy's name as the agent is told it (SKILLS); GR00T, what the prompts were written with, for any other."""
    name = str((metadata or {}).get('name', '')).lower()
    return next((told for prefix, told in SKILLS if name.startswith(prefix)), 'GR00T')


class Agent:
    """The policy behind an agent that calls tools (the module's docstring). ``config`` (methods.Method) sets
    ``max_instant`` (tools that take no time in a row at most, then a short wait), ``vla_default`` (a vla call's
    seconds when the agent gives 0), ``wall_s``, ``episode_usd``, ``piece``, ``tool_cap_s``, ``idle_cap_s`` and
    ``success_refusals``. With a ``tripwire`` it alone wakes the agent: vla and wait run until it fires, a tool over on
    its own leaves the robot idling until it, a firing drops the calls queued behind the tool it cuts, and the picture
    it showed is the one a human camera's locate reads. ``report`` gives the trace, the tool calls and the planner's
    log."""

    def __init__(self, policy, planner, config, body, tripwire=None):
        self.policy, self.planner, self.config, self.body, self.dt = policy, planner, config, body, body.dt
        self.max_instant, self.vla_default = config.max_instant, config.vla_default
        self.wall_s, self.episode_usd = config.wall_s, config.episode_usd
        self.back_frames, self.back_every_s = BACK_FRAMES, BACK_EVERY_S
        self.tool_cap_s, self.idle_cap_s = config.tool_cap_s, config.idle_cap_s
        self.success_refusals, self.tool_piece = config.success_refusals, config.piece
        self.tripwire = tripwire
        self.tools = planner.tools
        self.replan = policy.metadata.get('replan_steps')  # the policy's own chunks, whole
        self.metadata = {'name': f"{config.name}:{planner.name}/{policy.metadata.get('name', 'policy')}", 'replan_steps': None}
        if policy.metadata.get('history'):                 # a policy that reads a window of past frames: the episode loop
            self.metadata['history'] = policy.metadata['history']   # sends it with every request, propose passes it on
        self.skill = skill_name(policy.metadata)
        self.env = None
        self._reset(None)

    @property
    def size(self):
        return self.body.size

    def bind(self, env):
        """The episode's environment."""
        self.env = env
        self.body.bind(env)
        self.planner.bind(env)

    def _reset(self, request):
        self.task = self.instruction = None if request is None else str(request['annotation.human.task_description'])
        self.pending, self.last, self.trace, self.calls = [], self.body.rest(), [], 0
        self.steps = {'run': 0, 'stop': 0, 'move': 0, 'arm': 0}
        if request is not None:
            self.body.reset(request)
        self.planner.reset()
        self.doing, self.result, self.ended, self.turns, self.calls_by_tool = None, None, None, 0, {}
        self.refused = 0                 # finishes with success refused this episode (success_refusals)
        self.back = []                   # the human cameras' pictures since the last view (keep_back)
        self.back_shown = []             # those the last view (or firing) showed, the last one then
        self.began = time.time()
        self.idle_after = None           # the result of the tool over, while the robot idles until the tripwire
        if self.tripwire is not None:
            self.tripwire.reset()
            self.tripwire.cap = W.memory_cap(self.size) if self.size else None

    def pose(self, request):
        return self.body.pose(request)

    def where(self, request):
        """The gripper in the robot's frame now, rounded (m)."""
        return self.body.gripper(request)

    def hold(self, n):
        """``n`` rows holding still, the gripper and the control mode as they were."""
        return self.body.hold(n, self.last)

    def _out(self, rows, counted):
        rows = np.asarray(rows, float)
        self.steps[counted] += len(rows)
        self.last = rows[-1]
        return {'actions': rows}

    def wall_used(self):
        return time.time() - self.began

    def spent(self):
        """What the agent has cost this episode ($)."""
        return sum(r.get('cost_usd') or 0. for r in self.planner.log)

    # -- the cameras ---------------------------------------------------------------------------

    def keep_back(self, request, force=False):
        """The human cameras' pictures now into ``back``, if ``back_every_s`` has passed since the last ones kept
        (or ``force``); only the latest keep their depth (locate reads it)."""
        t = request['meta']['step'] * self.dt
        if self.back and not force and t - self.back[-1]['t'] < self.back_every_s - 1e-6:
            return
        if self.back and self.back[-1]['t'] >= t - 1e-6:
            return                                       # this moment's picture is kept already
        views = self.body.human_views(request)
        shown = self.back_shown[-1] if self.back_shown else None
        if self.back and self.back[-1] is not shown:    # locate reads the one last shown
            for view in self.back[-1]['views'].values():
                view.pop('depth', None)
        self.back.append({'t': round(t, 3), 'views': views})
        if len(self.back) > BACK_KEEP:                  # an agent long without looking: every other one
            self.back = self.back[:-1][::2] + self.back[-1:]

    def back_for_turn(self, request):
        """The human cameras' pictures a turn shows: this moment's and, of those since the last turn, ``back_frames``
        in all at most, spread evenly, oldest first."""
        self.keep_back(request, force=True)
        frames = self.back
        if self.back_frames <= 1:
            frames = frames[-1:]                         # now only: the latest, whose depth is kept (locate)
        elif len(frames) > self.back_frames:
            picks = np.unique(np.round(np.linspace(0, len(frames) - 1, self.back_frames)).astype(int))
            frames = [frames[i] for i in picks]
        return frames

    def sense(self, request, cameras, robot=False):
        """What a tripwire is given (tripwire.py): the pictures and depth of ``cameras`` now -- a robot camera's
        picture as the policy sees it, its depth rendered now; a human camera's kept this moment, else rendered and
        not kept -- the time, the gripper, the fingers, the base; with ``robot``, where the robot's own body is in each
        picture (a bool mask)."""
        t = request['meta']['step'] * self.dt
        images, depth, rendered = {}, {}, None
        for camera in cameras:
            if camera in self.body.cameras:
                images[camera] = self.body.picture(request, camera)
                depth[camera] = self.body.depth(request, camera)
                continue
            kept = self.back[-1]['views'][camera] if self.back and self.back[-1]['t'] >= t - 1e-6 else None
            if kept is None or 'depth' not in kept:
                rendered = self.body.human_views(request) if rendered is None else rendered
                kept = rendered[camera]
            images[camera], depth[camera] = kept['image'], kept['depth']
        out = {'t': round(t, 3), 'images': images, 'depth': depth, 'gripper': self.where(request),
               'fingers_m': round(float(self.body.fingers(request)), 4)}
        if self.tripwire is not None:                    # the base in the fixed frame (odometry), for tripwire.to_robot
            out['base'] = tuple(round(float(v), 4) for v in self.pose(request))
        if robot:
            out['robot'] = {c: self.body.mask(request, c) for c in cameras}
        return out

    # -- the loop ------------------------------------------------------------------------------

    def propose(self, request, instruction, n):
        """``n`` rows of the policy's chunk, asking it for one with ``instruction`` if none is left."""
        if not self.pending:
            asked = dict(request)
            asked['annotation.human.task_description'] = instruction
            rows = self.body.rows(self.policy.infer(asked)['actions'])
            self.pending = rows[:self.replan] if self.replan else rows
            self.calls += 1
        rows, self.pending = np.array(self.pending[:n]), self.pending[n:]
        return rows

    def infer(self, request):
        if request['meta']['first']:
            self._reset(request)
        self.keep_back(request)                          # the human cameras film on while tools run
        if self.doing is not None and self.tripwire is not None:
            self.pull(request)
        asked = 0
        while True:
            if self.doing is None and not self.ended and asked >= self.max_instant:
                self.doing = self.body.still(self, 'wait', int(.4 / self.dt))   # tools over before they began: let time pass
            if self.doing is not None:
                rows = self.doing.step(request)
                if rows is not None:
                    return self._out(rows, self.doing.counted)
                self.result = self.doing.result
                self.doing = None
                if self.tripwire is not None and not self.ended and self.idle_after is None and not self.planner.queue:
                    # the tool is over, nothing of the reply queued behind it, and only the tripwire wakes the agent:
                    # the robot idles meanwhile
                    self.idle_after = self.result
                    self.doing = self.body.still(self, 'idle', 10 ** 6)
                    continue
            if self.ended:
                return {'actions': self.hold(1), 'tool': 'stop', 'end': self.ended}
            self.doing = self.decide(request)
            asked += 1

    def pull(self, request):
        """The tripwire checked on this step: a firing, or the function failing, ends the running tool -- or the idling
        after one -- and the agent is woken with what it said, the pictures of its cameras now (a human camera's locate
        reads these) and the tool's result (idled for ``idle_s``); the calls queued behind the tool it cut are not run."""
        step = request['meta']['step']
        idling = self.idle_after is not None
        tool = self.idle_after['tool'] if idling else self.doing.name
        if idling and self.idle_cap_s is not None and self.doing.steps * self.dt >= self.idle_cap_s:
            # a function that never fires once the tool is over would leave the robot idling for good
            hit = {'event': {'said': f'not your monitor: the robot has held still {self.doing.steps * self.dt:.1f} s since the '
                                     f'tool was over and your monitor did not trigger', 'forced': True,
                             'frame': int(step), 'at_s': round(step * self.dt, 2), 'cameras': []}, 'pictures': []}
        else:
            sense = self.sense(request, self.tripwire.cameras, robot=self.tripwire.robot)
            self.tripwire.evaluate = lambda *point: self.body.point_truth(request, *point)   # for the record only
            hit = self.tripwire.check(step, sense, tool=tool, tool_t=self.doing.steps * self.dt, tool_done=idling)
        if hit is None:
            return
        event = hit['event']
        what = (f"the monitor failed: {event['error']}" if 'error' in event else f"the monitor triggered: {event['said']}"
                + (f"; its memory then: {event['memory']}" if event.get('memory') not in (None, 'None') else ''))
        if idling:
            self.result = dict(self.idle_after, idle_s=round(self.doing.steps * self.dt, 2), trigger=event)
            self.idle_after, self.doing = None, None
        else:
            self.doing.done('cut short: ' + what, trigger=event, gripper=self.where(request))
            self.result, self.doing = self.doing.result, None
            if self.planner.queue:
                self.planner.cut(what)                   # the rest of the reply is not run: the agent is woken
        self.result['pictures'] = hit['pictures']
        if hit['pictures'] and any(c in self.body.human_cameras for c in self.tripwire.cameras):
            self.show_back(request)
        self.trace.append([step, 'trigger', self.body.clearance(), what])
        self.planner.log.append({'step': step, 'did': what, 'frame': step})

    def show_back(self, request):
        """A human camera's locate reads the picture the agent is shown: this step's, not the last view's."""
        self.back_shown = self.back_for_turn(request)
        self.back = [self.back[-1]]

    def decide(self, request):
        """The agent's next tool, made a Run; locate, view and monitor answered at once (no time passes,
        ``max_instant`` such calls in a row at most); finish sets ``ended``."""
        step = request['meta']['step']
        instant = 0
        while True:
            limit = ('timeout' if self.wall_s is not None and self.wall_used() >= self.wall_s else
                     'budget' if self.episode_usd is not None and self.spent() >= self.episode_usd else
                     'turns' if self.turns >= self.planner.max_turns else None)
            if limit:
                self.ended = {'status': limit, 'reason': f'the run limit ({limit}) was reached'}
                return None
            before = self.planner.responses
            answer = self.planner.plan(request, self, self.result)
            if self.tripwire is not None and self.planner.responses != before:
                self.tripwire.new_turn(step)             # a new reply: its function's memory begins anew
            self.turns = self.planner.responses
            tool = answer.get('tool') if answer.get('tool') in self.tools else 'wait'
            self.calls_by_tool[tool] = self.calls_by_tool.get(tool, 0) + 1
            self.trace.append([step, tool, self.planner.at_decision, None])
            if tool in INSTANT and instant < self.max_instant:
                instant += 1
                self.result = (self.locate(request, answer) if tool == 'locate' else
                               self.view(request, answer) if tool == 'view' else
                               self.tripwire.set(step, answer.get('code'), answer.get('cameras')))
                continue
            if tool == 'finish' and answer.get('status') == 'success' and self.refused < self.success_refusals:
                # the episode ends by itself the moment the task's check passes: running on, it has not
                self.refused += 1
                self.result = {'tool': 'finish', 'status': 'refused',
                               'why': "the episode has not ended, so the task's own check has not passed: something "
                                      'is not done yet -- look again and carry on'}
                continue
            if tool == 'finish':
                self.ended = {'status': answer.get('status') or 'stuck', 'reason': answer.get('reason')}
                return None
            return self.make(tool if tool not in INSTANT else 'wait', answer, request)

    def locate(self, request, answer):
        """Points at pixels of a robot camera's picture now, or of a human camera's last picture shown (its depth
        kept with it)."""
        camera = answer.get('camera')
        latest = self.back_shown[-1] if self.back_shown else None
        human = camera in self.body.human_cameras and latest is not None
        camera = camera if camera in self.body.cameras or human else self.body.view_default[0]
        pixels = [p[:2] for p in (answer.get('points') or [])[:10] if len(p) >= 2]
        pose = self.pose(request)
        points = self.body.points(request, camera, pixels, latest['views'][camera] if human else None)
        out = {'tool': 'locate', 'camera': camera,
               'points': [{'pixel': [int(r), int(c)],
                           'point': None if q is None else [round(float(v), 3) for v in self.body.to_robot(q, pose)]}
                          for (r, c), q in zip(pixels, points)]}
        if self.tripwire is not None:                    # the fixed frame too, which a tripwire keeps as the base moves
            for p, q in zip(out['points'], points):
                p['odom'] = None if q is None else [round(float(v), 3) for v in q]
        return out

    def view(self, request, answer):
        """The cameras the agent asks for (the embodiment's ``view_default`` if none), as pictures for it --
        ``pictures``: (caption, image, of a human camera) -- a robot camera's now, a human camera's since it last
        looked (back_for_turn, which locate then reads), oldest first; no time passes."""
        known = (*self.body.cameras, *self.body.human_cameras)
        asked = [c for c in (answer.get('cameras') or []) if c in known] or list(self.body.view_default)
        t = request['meta']['step'] * self.dt
        pictures, out = [], {'tool': 'view', 'cameras': list(dict.fromkeys(asked))}
        frames = None
        for camera in out['cameras']:
            if camera in self.body.cameras:
                pictures.append((f'{camera} camera, now', self.body.picture(request, camera), False))
                continue
            if frames is None:                           # the first human camera asked: the pictures since
                self.show_back(request)                  # the next look shows what comes after this one
                frames = self.back_shown
                out['since'] = ['now' if f['t'] >= t - 1e-6 else f"{t - f['t']:.1f} s ago" for f in frames]
            pictures += [(f'{camera} camera, {age}', f['views'][camera]['image'], True)
                         for f, age in zip(frames, out['since'])]
        out['pictures'] = pictures
        return out

    def make(self, tool, a, request):
        """The Run of a tool that takes time: vla and wait until the tripwire (``tool_cap_s`` at most, then idling
        until it), or without one for the agent's seconds."""
        capped = int(round((self.tool_cap_s or 10 ** 6) / self.dt))
        if tool == 'vla':
            n = capped if self.tripwire is not None else int(round(float(np.clip(a.get('seconds') or self.vla_default, 1., 16.)) / self.dt))
            return self.body.policy(self, n, (a.get('instruction') or '').strip() or self.task)
        if tool == 'wait':
            n = capped if self.tripwire is not None else int(round(float(np.clip(a.get('seconds') or .4, .4, 3.)) / self.dt))
            return self.body.still(self, tool, n)
        return self.body.act(self, tool, a, request) or self.body.still(self, 'wait', int(.4 / self.dt))

    # -- the record ------------------------------------------------------------------------------

    def report(self):
        out = {'method': self.config.name, 'version': self.config.version, 'agent': self.planner.name, 'policy_calls': self.calls,
               'seconds': {k: round(v * self.dt, 2) for k, v in self.steps.items()}, 'instruction': self.instruction,
               'trace': self.trace, 'planner': self.planner.report(), 'turns': self.turns,
               'tool_calls': self.calls_by_tool, 'ended': self.ended, 'wall_s': round(self.wall_used(), 1),
               'spent_usd': round(self.spent(), 4)}
        if self.tripwire is not None:
            out['tripwire'] = self.tripwire.report()
        return out

    def close(self):
        if hasattr(self.policy, 'close'):
            self.policy.close()
