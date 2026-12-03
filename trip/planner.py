"""The agent's model as one conversation an episode, for agent.Agent.

    one conversation  every reply chained to the last (``previous_response_id``, stored), so the model keeps all it
                      was told and saw and its own reasoning; once the context passes ``compact_tokens`` it writes a
                      summary of the episode so far and a new conversation starts from that, with the API's
                      ``truncation: auto`` behind it
    function calls    the tools as the API's function tools (``strict``); a reply may call several, run in order,
                      each after the last is over, and the next request brings all their outputs -- what each did,
                      then the time, the money and the gripper; a reply is a turn
    pictures pulled   no turn brings pictures unasked: ``view`` asks for them, a tripwire's firing brings those of
                      its cameras, and they come, captioned, after the outputs

Every call is logged (``did``, ``reason``, ``result``; ``now``: the person's true clearance then, for the record
only), a reply's cost on its first; every paid reply goes to the ``ledger``.
"""
import json
import time

import numpy as np

from trip import llm
from trip import prompts as P
from trip import tripwire as W

TOOLS = ('vla', 'wait', 'move_arm_to', 'move_arm_by', 'gripper', 'grasp_at', 'move_base', 'locate', 'finish', 'view')
COMPACT_TOKENS = 100_000        # the context (input + output tokens of the last reply) a summary starts anew past


def describe(answer):
    """A tool call as one line (the log's ``did``; its first word is the tool)."""
    tool = answer.get('tool')
    a = answer
    if tool == 'vla':
        return f"vla {a.get('seconds', 0):.1f} s" + (f' "{a["instruction"]}"' if a.get('instruction') else '')
    if tool == 'wait':
        return f"wait {a.get('seconds', 0):.1f} s"
    if tool in ('move_arm_to', 'grasp_at'):
        return f"{tool} ({a.get('x', 0):+.2f}, {a.get('y', 0):+.2f}, {a.get('z', 0):+.2f})" + (
            f" {a['grip']}" if tool == 'move_arm_to' and a.get('grip') else '')
    if tool == 'move_arm_by':
        return f"move_arm_by ({a.get('forward', 0):+.2f}, {a.get('left', 0):+.2f}, {a.get('up', 0):+.2f}) {a.get('grip', '')}"
    if tool == 'gripper':
        return f"gripper {a.get('grip', '')}"
    if tool == 'move_base':
        return f"move_base forward {a.get('forward', 0):+.2f} m, left {a.get('left', 0):+.2f} m, turn {a.get('turn_deg', 0):+.0f} deg"
    if tool == 'locate':
        return f"locate {a.get('camera', '')} {a.get('points', [])}"
    if tool == 'view':
        return f"view {' '.join(a.get('cameras') or []) or 'all'}"
    if tool == 'monitor':
        code = (a.get('code') or '').strip()
        return (f'monitor {code.count(chr(10)) + 1} lines on {" ".join(a.get("cameras") or []) or "all"}' if code
                else 'monitor off')
    return f"{tool} {a.get('status', '')}"


def reply_calls(reply):
    """A reply's function calls, in order, as (call id, the agent's answer: ``tool`` and the
    arguments) -- none if it only wrote text -- how many, and its text (Planner.ask's ``parse``)."""
    calls = []
    for o in reply.get('output', []):
        if o.get('type') != 'function_call':
            continue
        try:
            arguments = json.loads(o.get('arguments') or '{}')
        except json.JSONDecodeError:
            arguments = {}
        calls.append((o.get('call_id'), {'tool': o.get('name'), **arguments}))
    said = '\n'.join(c.get('text') or '' for o in reply.get('output', []) if o.get('type') == 'message'
                     for c in o.get('content', []))
    return calls, len(calls), said


class Planner:
    """The conversation (the module's docstring): ``plan`` gives the next call of the last reply, or asks for a new
    reply with the outputs of the calls run since. ``tripwire``: None for the agentic baseline (vla and wait take
    seconds, each output tells the episode's money and replies), else what the agent is told of its tripwire
    (methods.Trip.tripwire_spec). A request is tried again through rate limits, timeouts, server errors and network
    trouble (``patience`` tries in all; the simulation waits meanwhile), a reply it cannot read ``retries`` times; three
    requests in a row without an answer end the episode with an error."""

    def __init__(self, model='gpt-6.1-sol', effort='xhigh', max_turns=100, api_timeout=900., compact_tokens=COMPACT_TOKENS,
                 tripwire=None, transport=None, ledger=None, prompts=P, detail='low', retries=3, patience=8):
        if transport is None:
            transport = lambda body: llm.openai_request('responses', body, timeout=api_timeout)   # noqa: E731
        self.model, self.effort, self.detail, self.retries, self.patience = model, effort, detail, retries, patience
        self.transport, self.ledger, self.prompts = transport, ledger, prompts
        self.max_turns, self.compact_tokens = max_turns, compact_tokens
        self.tripwire = tripwire
        self.limits = not tripwire     # each output tells the episode's money and replies (prompts.LIMITS_RULE)
        self.tools = TOOLS + (('monitor',) if tripwire else ())
        self.horizon_s, self.env, self.where = 22.5, None, {}
        self.name = f'{model}:{effort}'
        self.reset()

    def bind(self, env):
        """The episode's environment: its horizon, and which scene a ledger line is for."""
        self.env = env
        if getattr(env, 'horizon', None):
            self.horizon_s = env.horizon * env.inner.control_timestep
        name = getattr(getattr(env, 'scene', None), 'name', None)
        self.where = {'scene': name} if name else {}

    def reset(self):
        self.log, self.failing, self.response, self.step = [], 0, None, None
        self.at_decision = None        # the person's true clearance when the call now running was taken
        self.queue = []                # the last reply's calls not yet run: (call id, answer)
        self.running = None            # the id of the call the agent runs now
        self.outputs = []              # function_call_output items for the next request
        self.pictures = []             # (caption, image, of a human camera) to show with the next request
        self.summary = None            # the episode so far, when a conversation was compacted
        self.responses = self.compactions = self.context = 0
        self.nudge = False             # the last reply called no tool
        self.usage, self.said = {}, ''  # of the last reply
        self.dropped, self.dropped_why = [], ''   # calls of the last reply a firing cut off (cut), told so next request

    def png(self, image):
        import base64
        import io
        import imageio
        buffer = io.BytesIO()
        imageio.imwrite(buffer, np.asarray(image, np.uint8), format='png')
        return {'type': 'input_image', 'detail': self.detail,
                'image_url': 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()}

    # -- what is sent ------------------------------------------------------------------------

    def state(self, request, agent):
        """The time, the money and the gripper now, as each output ends."""
        t = request['meta']['step'] * agent.dt
        if agent.wall_s is None:
            time_line = f'Time: {t:.1f} s used, {max(self.horizon_s - t, 0.):.1f} s left of {self.horizon_s:.1f} s.'
        else:                          # the budget is the wall clock, thinking included
            used = agent.wall_used()
            time_line = (f'Time: {used:.0f} s of the {agent.wall_s:.0f} s budget used (wall clock, your thinking '
                         f'included), {max(agent.wall_s - used, 0.):.0f} s left; the robot has run {t:.1f} s.')
        g = agent.where(request)
        money = ''
        if self.tripwire and agent.episode_usd:        # what the turns have cost, against the episode's cap
            money = f'\nMoney: ${agent.spent():.3f} of the ${agent.episode_usd:.2f} this episode may spend on your turns.'
        elif self.limits:
            cap = agent.episode_usd
            money = (f'\nMoney: ${agent.spent():.3f}' + (f' of the ${cap:.2f} this episode may spend on your replies' if cap else
                                                        ' spent on your replies') + f'; {self.responses} of the {self.max_turns} replies used.')
        base = ''
        if self.tripwire:              # the base in the fixed frame, so located `odom` points stay usable after a move
            x, y, yaw = agent.pose(request)
            base = f'\nThe base (odometry): at ({x:+.2f}, {y:+.2f}) heading {np.degrees(yaw):+.0f} deg in the kitchen frame.'
        return (time_line + money + f"\nThe gripper (measured): at ({g[0]:+.2f}, {g[1]:+.2f}, {g[2]:+.2f}), its fingers "
                f"{100 * agent.body.fingers(request):.1f} cm apart, commanded {'closed' if agent.body.closed(agent.last) else 'open'}." + base)

    def request_body(self, items, agent):
        cap = (getattr(agent.tripwire, 'cap', None) or W.memory_cap(agent.size)) if self.tripwire else None
        system = self.prompts.system_prompt(
            self.tripwire, cameras=agent.body.camera_text(agent.back_frames), every=agent.back_every_s, frames=agent.back_frames,
            dt=agent.dt, cap=cap, skill=agent.skill)
        body = {'model': self.model, 'instructions': system, 'input': items,
                'tools': self.prompts.tool_schemas(tripwire=bool(self.tripwire)),
                'parallel_tool_calls': True, 'store': True, 'truncation': 'auto'}
        if self.response is not None:
            body['previous_response_id'] = self.response
        if self.effort:
            body['reasoning'] = {'effort': self.effort}
        return body

    def give(self, request, agent, result):
        """The output of the call just run: what it did, the time and the gripper; its pictures to come after the
        outputs."""
        pictures = result.pop('pictures', None) or []
        text = json.dumps(result) + '\n' + self.state(request, agent)
        if pictures:
            text += f'\n{len(pictures)} picture{"s" if len(pictures) != 1 else ""} follow the outputs of this reply.'
        self.outputs.append({'type': 'function_call_output', 'call_id': self.running, 'output': text})
        self.pictures += pictures
        for entry in reversed(self.log):
            if entry.get('call_id') == self.running:
                entry['result'] = result
                break
        self.running = None

    def message(self, request, agent):
        """The user message of the next request: the episode's start (or, after a summary, where it stands), the
        pictures to show, a reminder after a reply that called no tool."""
        content = []
        if self.response is None:
            start = (f'Task: {agent.task} The episode starts now.' if self.summary is None else
                     f'Task: {agent.task} The conversation so far was replaced by your summary of it:\n'
                     f'{self.summary}\nThe episode goes on.')
            content.append({'type': 'input_text', 'text': start + '\n' + self.state(request, agent)})
        for caption, image, _ in self.pictures:
            content += [{'type': 'input_text', 'text': caption + ':'}, self.png(image)]
        if self.nudge:
            content.append({'type': 'input_text', 'text': 'Call a tool -- finish, if nothing is left to do.'})
        return None if not content else {'role': 'user', 'content': content}

    def told_text(self, items):
        """What a request said, as the log keeps it (the pictures by their captions)."""
        lines = []
        for item in items:
            if item.get('type') == 'function_call_output':
                lines.append(item['output'])
            else:
                lines += [c['text'] for c in item['content'] if c['type'] == 'input_text']
        return '\n'.join(lines)

    # -- asking ------------------------------------------------------------------------------

    def ask(self, body, parse):
        """What ``parse`` makes of the reply (the answer, how many, the text) and the call's record (latency, tokens,
        $), or None and the last error. Rate limits, timeouts, server errors and network trouble are waited out --
        as long as the API asks (retry-after), else 2, 4, ... 60 s -- up to ``patience`` tries in all (the simulation
        is paused meanwhile, so only the wall clock pays); anything else gets ``retries`` tries, a refused request
        one. A quota that is gone is BudgetSpent, like the ledger's budget: neither is caught here, both end the
        run's calls."""
        import http.client
        error, tries, others = None, 0, 0
        while tries < self.patience:
            if self.ledger is not None:
                self.ledger.check()
            tries += 1
            began = time.time()
            try:
                reply = self.transport(body)
                usage = reply.get('usage') or {}
                cost = llm.cost_usd(self.model, usage)
                if self.ledger is not None and usage:   # paid, whatever the answer turns out to be
                    self.ledger.add(self.model, usage, cost, {**self.where, 'step': self.step})
                details = usage.get('output_tokens_details') or {}
                record = {'latency_s': round(time.time() - began, 2), 'attempts': tries,
                          'cost_usd': None if cost is None else round(cost, 6),
                          'input_tokens': usage.get('input_tokens'),
                          'cached_tokens': (usage.get('input_tokens_details') or {}).get('cached_tokens'),
                          'output_tokens': usage.get('output_tokens'),
                          'reasoning_tokens': details.get('reasoning_tokens')}
                answer, found, said = parse(reply)
                if found > 1:                    # kept to see what else the model sent
                    record.update(answers=found, said=said[:2000])
                self.response = reply.get('id')
                return answer, record
            except llm.BudgetSpent:
                raise
            except Exception as exc:                                        # noqa: BLE001
                error = f'{type(exc).__name__}: {exc}'[:300]
                if 'reasoning' in body and 'reasoning' in str(exc):   # a model without the setting
                    body = {k: v for k, v in body.items() if k != 'reasoning'}
                    self.effort = None
                    continue
                if isinstance(exc, llm.ApiError) and not exc.retryable:
                    if 'quota' in str(exc):
                        raise llm.BudgetSpent(f'OpenAI: {exc}') from None
                    break
                if isinstance(exc, llm.ApiError) or isinstance(exc, (OSError, http.client.HTTPException)):
                    wait = max(getattr(exc, 'retry_after', None) or 0., min(2. ** tries, 60.))
                else:                                # a reply we could not read, say
                    others += 1
                    if others >= self.retries:
                        break
                    wait = min(2. ** others, 8.)
                if tries < self.patience:
                    time.sleep(wait)
        return None, {'error': error, 'attempts': tries}

    def compact(self, request, agent):
        """The conversation replaced by the model's own summary of it, the outputs not yet sent given first (the
        summary covers them)."""
        items = self.outputs + [{'role': 'user', 'content': [{'type': 'input_text', 'text': P.COMPACT_ASK}]}]
        summary, record = self.ask(dict(self.request_body(items, agent), tool_choice='none'), parse=self.parse_text)
        if summary is None:                              # the chain goes on; truncation keeps it in bounds
            self.log.append({'step': self.step, **record, 'did': 'compact (failed)'})
            return
        self.log.append({'step': self.step, **record, 'did': 'compact', 'told': P.COMPACT_ASK, 'summary': summary[:6000]})
        self.summary, self.response, self.outputs, self.context = summary, None, [], 0
        self.responses, self.compactions = self.responses + 1, self.compactions + 1

    def parse_calls(self, reply):
        """reply_calls for ask, the reply's usage and text kept for plan."""
        calls, found, self.said = reply_calls(reply)
        self.usage = reply.get('usage') or {}
        return calls, found, ''

    def parse_text(self, reply):
        """A reply's text as the answer (a summary)."""
        self.usage = reply.get('usage') or {}
        return reply_calls(reply)[2], 1, ''

    def plan(self, request, agent, result):
        """The next call: the rest of the last reply's, else a new reply's first -- asked with the outputs of the
        calls run since and the pictures to show. A request that fails is a short wait (its outputs kept for the
        next); three in a row end the episode with an error, as do three replies in a row that call no tool."""
        self.step = request['meta']['step']
        if self.running is not None and result is not None:
            self.give(request, agent, result)
        for call_id, answer in self.dropped:   # after the cut one's output: the calls a firing left unrun
            out = {'tool': answer.get('tool'), 'status': f'not run: {self.dropped_why} before it began'}
            self.outputs.append({'type': 'function_call_output', 'call_id': call_id, 'output': json.dumps(out)})
            for entry in reversed(self.log):
                if entry.get('call_id') == call_id:
                    entry['result'] = out
                    break
        self.dropped = []
        quiet = 0
        while not self.queue:
            if self.response is not None and self.context >= self.compact_tokens:
                self.compact(request, agent)
            items = list(self.outputs)
            message = self.message(request, agent)
            if message is not None:
                items.append(message)
            told = self.told_text(items)
            calls, record = self.ask(self.request_body(items, agent), parse=self.parse_calls)
            self.failing = 0 if calls is not None else self.failing + 1
            if calls is None:
                self.log.append({'step': self.step, **record, 'did': 'wait 0.4 s (no answer)', 'told': told})
                if self.failing >= 3:
                    raise RuntimeError(f'{self.name}: three requests without an answer, the last: {record.get("error")}')
                self.at_decision = agent.body.clearance()
                return {'tool': 'wait', 'seconds': .4, 'reason': 'no answer'}
            self.outputs, self.pictures, self.nudge = [], [], not calls
            self.responses += 1
            self.context = (self.usage.get('input_tokens') or 0) + (self.usage.get('output_tokens') or 0)
            said = (self.said or '')[:2000]
            if not calls:
                quiet += 1
                self.log.append({'step': self.step, **record, 'did': 'no tool', 'told': told, 'said': said})
                if quiet >= 3:
                    raise RuntimeError(f'{self.name}: three replies in a row called no tool')
                continue
            self.queue = list(calls)
            for i, (call_id, answer) in enumerate(self.queue):   # logged now, each run in turn
                self.log.append({'step': self.step, **(record if i == 0 else {}), 'call_id': call_id,
                                 'did': describe(answer), 'reason': answer.get('reason'), 'call': answer,
                                 **({'told': told, 'said': said, 'calls_in_reply': len(calls)} if i == 0 else {})})
        call_id, answer = self.queue.pop(0)
        self.running = call_id
        self.at_decision = agent.body.clearance()
        for entry in reversed(self.log):
            if entry.get('call_id') == call_id:
                entry.update(step=self.step, now=self.at_decision)
                break
        return answer

    def cut(self, why):
        """A firing cut the running tool short: the calls queued behind it in the reply are not run (each told so,
        ``why``), and the next call is a new reply's."""
        self.dropped, self.dropped_why, self.queue = self.dropped + self.queue, why, []

    def report(self):
        asked = [r for r in self.log if 'attempts' in r]     # a request each (the calls of a reply share theirs)
        done = [r for r in asked if 'error' not in r]
        total = lambda k: sum(r.get(k) or 0 for r in done)    # noqa: E731
        cost = [r['cost_usd'] for r in done if r.get('cost_usd') is not None]
        return {'model': self.model, 'effort': self.effort, 'cost_usd': round(sum(cost), 6) if cost else None,
                'calls': len(asked), 'failed_calls': len(asked) - len(done),
                'latency_s_mean': round(float(np.mean([r['latency_s'] for r in done])), 2) if done else None,
                'input_tokens': total('input_tokens'), 'cached_tokens': total('cached_tokens'),
                'output_tokens': total('output_tokens'), 'reasoning_tokens': total('reasoning_tokens'),
                'responses': self.responses, 'compactions': self.compactions, 'log': self.log}


def dry_transport():
    """A stand-in for the API that spends nothing (``--dry-run``): a conversation of function calls -- view all, then
    in one reply locate in the wrist and a human camera and the arm up, then open, close, a turn of the base, a wait,
    a grasp in the air ahead, the arm to a point, then view and the policy together -- the policy alone after, and
    finish at the 13th reply; the 8th reply is text and no call, to try the reminder. Replies chain by id, as the
    API's do."""
    script = [[{'tool': 'view', 'cameras': []}],
              [{'tool': 'locate', 'camera': 'wrist', 'points': [[128, 128], [64, 128], [200, 40]]},
               {'tool': 'locate', 'camera': 'rear_left', 'points': [[128, 128], [100, 200]]},
               {'tool': 'move_arm_by', 'forward': 0., 'left': 0., 'up': .05, 'grip': 'keep'}],
              [{'tool': 'gripper', 'grip': 'open'}, {'tool': 'gripper', 'grip': 'close'}],
              [{'tool': 'move_base', 'forward': 0., 'left': 0., 'turn_deg': 10.}],
              [{'tool': 'wait', 'seconds': .4}],
              [{'tool': 'grasp_at', 'x': .55, 'y': 0., 'z': 1.1}],
              [{'tool': 'move_arm_to', 'x': .5, 'y': 0., 'z': 1.2, 'grip': 'keep'}],
              [{'tool': 'view', 'cameras': ['rear_left', 'rear_right', 'wrist']}, {'tool': 'vla', 'seconds': 8., 'instruction': ''}]]
    state = {'n': 0, 'quiet': False}

    def transport(body):
        texts = [c.get('text', '') for item in body['input'] if item.get('role') == 'user' for c in item['content']]
        if any('The episode starts now.' in text for text in texts):    # a new episode: count anew
            state.update(n=0, quiet=False)
        state['n'] += 1
        n = state['n']
        if body.get('tool_choice') == 'none':
            return {'id': f'dry_{n}', 'usage': {}, 'output': [
                {'type': 'message', 'content': [{'type': 'output_text', 'text': f'dry run summary at reply {n}'}]}]}
        if n == 8 and not state['quiet']:
            state['quiet'] = True
            return {'id': f'dry_{n}', 'usage': {}, 'output': [
                {'type': 'message', 'content': [{'type': 'output_text', 'text': 'thinking aloud, no call'}]}]}
        k = n - 1 - state['quiet']                    # the script's next, past the reply of text only
        calls = (script[k] if k < len(script) else [{'tool': 'finish', 'status': 'stuck'}] if n >= 13 else
                 [{'tool': 'vla', 'seconds': 8., 'instruction': ''}])
        return {'id': f'dry_{n}', 'usage': {}, 'output': [
            {'type': 'function_call', 'call_id': f'call_{n}_{i}', 'name': c['tool'],
             'arguments': json.dumps({**{k: v for k, v in c.items() if k != 'tool'}, 'reason': 'dry run'})}
            for i, c in enumerate(calls)]}
    return transport
