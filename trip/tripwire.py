"""The tripwire: a Python function the agent writes that decides, on every control step, when the agent is woken.

    set       the agent's ``monitor`` call: the source of ``def monitor(state, memory)`` and the cameras it
              senses; a new function replaces the old; without one the default stays (DEFAULT_TRIPWIRE: the
              tool over, or EVERY_S since the turn); empty code brings the default back
    new_turn  at every agent turn the memory starts again as None
    check     every step while a tool runs, or the robot idles after one: ``state`` is what the embodiment
              senses (``t``, ``images`` {camera: H x W x 3 uint8}, ``depth`` {camera: H x W float, metres
              along the ray}, ``robot`` {camera: H x W bool, the robot's own body}, ``gripper`` [x, y, z] in
              the robot's frame, ``fingers_m``, ``base`` (x, y, yaw) odometry) plus ``frame``,
              ``frames_since_turn``, ``t_since_turn``, ``tool`` (its name), ``tool_t`` (how long it has run),
              ``tool_done`` (it is over, the robot idles) and ``last_trigger`` (None, or {'s_ago', 'said'}:
              when this tripwire last fired and what it said); the function returns ``(memory, trigger)``:
              the memory kept for the next step (a tuple of arrays, strings, numbers, booleans, None or
              tuples of those, within ``cap`` bytes) and a falsy trigger to go on, or a short string (or
              True) to stop the tool and wake the agent

In the function's namespace: ``np``, ``math``, ``re``, ``json``, ``to_robot`` (a point of the fixed frame, as
locate gives it, in the robot's frame now) and ``vlm(question, images, max_tokens)``: the vision-language model
served by vlm_serve.py, asked the question as written, at most ``calls`` times a step (a further call fails the
check) and with at most ``max_tokens`` (a larger number is cut to it). A reply giving a POINT on one of the
cameras' pictures is measured against the truth by the agent's ``evaluate`` for the record
(``report()['points']``); the function never sees that.

The sandbox (``compile_tripwire``, ``check``): the source is checked as a tree -- imports of MODULES only, no
attribute or name starting with ``__``, none of FORBIDDEN -- and run with SAFE_BUILTINS, each check within
``call_s`` of wall clock (on the main thread), its arrays read only. A function that raises, runs out of time or
returns anything else wakes the agent with the error; a source that fails the check is refused at ``set``.
``transport`` is the model's: (prompt, pictures, max tokens) -> text; tests and dry runs stand one in.
"""
import ast
import builtins as _builtins
import json
import os
import re
import signal
import threading
import time

VLM_SERVER = 'VLM_SERVER'                       # the environment variable with the served model's address: http://host:port
MODEL = 'Qwen/Qwen3.5-9B'
MAX_TOKENS = 64                                 # the model's answer, tokens at most: the default and the most a call gets
VLM_CALLS = 2                                   # vlm() calls a step at most
CAMERAS = ('left', 'right', 'wrist', 'rear_left', 'rear_right')
HUMAN = CAMERAS[3:]                             # the human cameras
CALL_S = 4.                                     # wall clock a check may take
EVERY_S = 8.                                    # the default tripwire fires again after this long
MEMORY_FACTOR = 2                               # the memory cap: this many frames of every camera's picture and depth
SOURCE_CHARS = 6000                             # the function's source at most
MODULES = ('numpy', 'math', 'json', 're', 'statistics')
FORBIDDEN = {'exec', 'eval', 'compile', 'open', '__import__', 'getattr', 'setattr', 'delattr', 'globals', 'locals',
             'vars', 'input', 'breakpoint', 'exit', 'quit', 'help', 'type', 'super', 'memoryview', 'object'}
SAFE_BUILTINS = ('abs', 'all', 'any', 'bool', 'dict', 'divmod', 'enumerate', 'filter', 'float', 'int', 'isinstance',
                 'len', 'list', 'map', 'max', 'min', 'pow', 'range', 'reversed', 'round', 'set', 'slice', 'sorted',
                 'str', 'sum', 'tuple', 'zip', 'True', 'False', 'None', 'Exception', 'ValueError', 'TypeError',
                 'KeyError', 'IndexError', 'ZeroDivisionError', 'RuntimeError', 'StopIteration')
POINT_RE = re.compile(r'point[^\d(]{0,12}\(?\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)')
PAIR_RE = re.compile(r'\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)')
POINTS_KEPT = 3000                              # the vlm replies measured an episode at most (Tripwire.measure)

DEFAULT_TRIPWIRE = f'''def monitor(state, memory):
    # the default: ask again when the tool is over, else after {EVERY_S:g} s
    if state['tool_done']:
        return memory, 'the tool is over'
    if state['t_since_turn'] >= {EVERY_S:g}:
        return memory, f"{{state['t_since_turn']:.1f}} s since your last turn"
    return memory, False
'''


# -- the model ------------------------------------------------------------------------------

def said_yes(text):
    """Whether a reply says yes (its first word, punctuation aside): in the function's namespace, as before the
    model was asked anything (a function written that way still runs)."""
    word = (text or '').strip().lower().lstrip('"\'*(').split()
    return bool(word) and word[0].rstrip('.,!:;"\'*)') == 'yes'


def png_bytes(image):
    import io
    import imageio
    import numpy as np
    buffer = io.BytesIO()
    imageio.imwrite(buffer, np.asarray(image, np.uint8), format='png')
    return buffer.getvalue()


def server_transport(server=None, timeout=60.):
    """Asks the model served by vlm_serve.py at ``server`` (default: the VLM_SERVER variable)."""
    import base64
    import urllib.request
    server = server or os.environ.get(VLM_SERVER)
    if not server:
        raise RuntimeError(f'the tripwire needs a served vision model: set {VLM_SERVER} (python -m trip.vlm_serve)')

    def transport(prompt, images, max_new_tokens=MAX_TOKENS):
        body = {'prompt': prompt, 'images': [base64.b64encode(png_bytes(i)).decode() for i in images],
                'max_new_tokens': max_new_tokens}
        request = urllib.request.Request(server.rstrip('/') + '/ask', data=json.dumps(body).encode(),
                                         headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return json.loads(reply.read())['text']
    return transport


def dry_transport(point_every=3):
    """A stand-in model that spends no GPU: every ``point_every``-th question is answered with a point in the
    middle of the picture, the rest with no person."""
    counts = {'n': 0}

    def transport(prompt, images, max_new_tokens=MAX_TOKENS):
        counts['n'] += 1
        return 'POINT: (500, 500)' if counts['n'] % point_every == 0 else 'POINT: none'
    return transport


def no_vlm(prompt, images, max_new_tokens=MAX_TOKENS):
    """A run with no vision model served (no VLM_MODEL): vlm() raises, so the function's error says so."""
    raise RuntimeError('no vision model is served in this run: vlm() is not available')


# -- the function ---------------------------------------------------------------------------

class Refused(ValueError):
    """The source fails the check (why, in one line)."""


class VlmLimit(RuntimeError):
    """vlm() called more than ``Tripwire.calls`` times on one step."""


def compile_tripwire(source):
    """The source as a tree, checked: within SOURCE_CHARS; imports of MODULES only; no attribute or name
    starting with ``__``; none of FORBIDDEN; defines ``monitor`` taking (state, memory). Returns the code
    object; Refused says what is wrong."""
    if not source or not source.strip():
        raise Refused('no code')
    if len(source) > SOURCE_CHARS:
        raise Refused(f'the source is over {SOURCE_CHARS} characters')
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise Refused(f'syntax error at line {exc.lineno}: {exc.msg}') from None
    defined = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or '']
            for name in names:
                if name.split('.')[0] not in MODULES:
                    raise Refused(f'import of {name}: only {", ".join(MODULES)} may be imported')
        elif isinstance(node, ast.Attribute) and node.attr.startswith('__'):
            raise Refused(f'attribute {node.attr} is not allowed')
        elif isinstance(node, ast.Name) and (node.id.startswith('__') or node.id in FORBIDDEN):
            raise Refused(f'{node.id} is not allowed')
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == 'monitor' and defined is None:
            defined = node
    if defined is None:
        raise Refused('no def monitor(state, memory)')
    args = defined.args
    if len(args.args) != 2 or args.vararg or args.kwonlyargs:
        raise Refused('monitor must take exactly (state, memory)')
    return compile(tree, '<tripwire>', 'exec')


def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name.split('.')[0] not in MODULES:
        raise ImportError(f'{name}: only {", ".join(MODULES)} may be imported')
    return _builtins.__import__(name, globals, locals, fromlist, level)


class CallTimeout(RuntimeError):
    pass


def with_timeout(function, seconds):
    """``function()`` within ``seconds`` of wall clock (a real-time alarm, on the main thread only; elsewhere
    the call is not limited), CallTimeout past them."""
    if not seconds or threading.current_thread() is not threading.main_thread():
        return function()

    def alarm(signum, frame):
        raise CallTimeout(f'the check took over {seconds:g} s')
    previous = signal.signal(signal.SIGALRM, alarm)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return function()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def read_only(sense):
    """The sense with its arrays made read only (the function cannot change what the agent sees)."""
    import numpy as np
    out = {}
    for key, value in sense.items():
        if isinstance(value, dict):
            arrays = {}
            for camera, array in value.items():
                array = np.asarray(array).copy()
                array.flags.writeable = False
                arrays[camera] = array
            out[key] = arrays
        else:
            out[key] = value
    return out


def memory_bytes(memory):
    """The size of a memory (``check_memory``: a tuple of arrays, strings, numbers, booleans, None, or tuples
    of those; None is empty) in bytes, or a ValueError saying what is not allowed."""
    import numpy as np
    if memory is None:
        return 0
    if not isinstance(memory, tuple):
        raise ValueError(f'the memory must be a tuple (or None), not {type(memory).__name__}')
    total = 0
    for item in memory:
        if isinstance(item, np.ndarray):
            if item.dtype.kind not in 'biuf':
                raise ValueError(f'an array of dtype {item.dtype} is not allowed in the memory (numbers and booleans only)')
            total += item.nbytes
        elif isinstance(item, tuple):
            total += memory_bytes(item)
        elif isinstance(item, (bool, int, float, np.generic)):
            total += 8
        elif isinstance(item, str):
            total += len(item.encode())
        elif item is None:
            pass
        else:
            raise ValueError(f'{type(item).__name__} is not allowed in the memory (arrays, strings, numbers, booleans, '
                             'None, tuples of those)')
    return total


def memory_text(memory, limit=700):
    """The memory as the agent is shown it when its tripwire fires: numbers, strings,
    booleans and tuples as they are, an array by its shape and a few values, the whole cut to ``limit`` characters."""
    import numpy as np
    def show(x):
        if isinstance(x, np.ndarray):
            flat = x.ravel()
            head = ', '.join(f'{v:.3g}' if x.dtype.kind == 'f' else str(v) for v in flat[:4])
            return f'array{x.shape}[{head}{", ..." if flat.size > 4 else ""}]' if x.ndim <= 1 or flat.size <= 4 else f'array{x.shape}'
        if isinstance(x, float):
            return f'{x:.4g}'
        if isinstance(x, tuple):
            return '(' + ', '.join(show(v) for v in x) + ')'
        return repr(x) if isinstance(x, str) else str(x)
    text = 'None' if memory is None else show(memory)
    return text if len(text) <= limit else text[:limit - 4] + ' ...'


def check_memory(memory, cap):
    """The memory's size, within ``cap`` bytes, else ValueError."""
    size = memory_bytes(memory)
    if cap is not None and size > cap:
        raise ValueError(f'the memory is {size / 1e6:.2f} MB, over the {cap / 1e6:.2f} MB allowed')
    return size


def memory_cap(size, cameras=len(CAMERAS), factor=MEMORY_FACTOR):
    """The memory allowed: ``factor`` frames of every camera's picture (size x size x 3 bytes) and depth
    (size x size float32)."""
    return int(factor * cameras * (size * size * 3 + size * size * 4))


def to_robot(point, base):
    """A point (x, y, z) of the kitchen's fixed frame (odometry; locate's ``odom``) in the frame of the robot
    at ``base`` (x, y, yaw: ``state['base']``); z stays the height. In the function's namespace: a person
    located once stays put there while the base moves."""
    import math
    import numpy as np
    p = np.asarray(point, float)
    c, s = math.cos(base[2]), math.sin(base[2])
    dx, dy = p[0] - base[0], p[1] - base[1]
    return np.array([c * dx + s * dy, -s * dx + c * dy, p[2]])


def picture_camera(image, pictures):
    """Which camera's picture this frame ``image`` is -- as given, or scaled up a whole number of times by
    repeating pixels (``np.repeat``) -- or None."""
    import numpy as np
    image = np.asarray(image)
    for camera, picture in pictures.items():
        picture = np.asarray(picture)
        if image.shape == picture.shape and np.array_equal(image, picture):
            return camera
        h, w = picture.shape[:2]
        if image.ndim == picture.ndim and image.shape[0] > h and image.shape[0] % h == 0:
            k = image.shape[0] // h
            if image.shape[1] == k * w and np.array_equal(image[::k, ::k], picture):
                return camera
    return None


class Tripwire:
    """The function that decides when the agent is woken (the module's docstring). ``report`` counts the episode's
    functions, checks, firings and errors, the checks' and the model's latency, and keeps the measured points."""

    def __init__(self, transport=None, cap=None, every_s=EVERY_S, model=MODEL, max_tokens=MAX_TOKENS, dt=.05,
                 call_s=CALL_S, calls=VLM_CALLS):
        self.transport = transport or server_transport()
        self.cap, self.default_every_s, self.model, self.max_tokens = cap, every_s, model, max_tokens
        self.dt, self.call_s, self.calls = dt, call_s, calls
        self.reset()

    def reset(self):
        self.source, self.function, self.cameras, self.robot = None, None, (), False
        self.set_at, self.checks, self.sets = None, 0, 0
        self.fired = self.total_checks = self.errors = self.vlm_calls = self.over_calls = 0
        self.frame_calls = 0
        self.latency, self.log = [], []
        self.memory, self.memory_max = None, 0
        self.turn_step, self.default = 0, True
        self.now, self.evaluate, self.points, self.vlm_s = None, None, [], []
        self.last = None                                  # the last firing: {'frame', 'said'}
        self.set_default(0)

    @staticmethod
    def cameras_of(cameras):
        """The cameras a function senses: those named that exist, in order, all if none."""
        return tuple(dict.fromkeys(c for c in (cameras or ()) if c in CAMERAS)) or CAMERAS

    def vlm(self, question, images, max_tokens=None):
        """The served model asked ``question`` as written about ``images`` (a list of pictures), its text back;
        a reply with a POINT on a camera's picture this step is measured (``measure``)."""
        images = list(images)
        if not images:
            raise ValueError('vlm needs at least one picture')
        self.frame_calls += 1
        if self.frame_calls > self.calls:
            self.over_calls += 1
            raise VlmLimit(f'vlm() called more than {self.calls} times on one frame')
        tokens = min(int(max_tokens), self.max_tokens) if max_tokens and int(max_tokens) > 0 else self.max_tokens
        self.vlm_calls += 1
        began = time.time()
        text = self.transport(str(question).strip(), images, tokens)
        took = time.time() - began
        self.vlm_s.append(took)
        if self.evaluate is not None and self.now is not None and len(self.points) < POINTS_KEPT:
            self.measure(text, images[0], took)
        return text

    def measure(self, text, image, took):
        """A reply's POINT (thousandths of the picture's width and height, whatever size the model is told) on the
        picture of a camera this step -- as given, or scaled up a whole number of times -- against the truth
        (``evaluate``), for the record."""
        import numpy as np
        camera = picture_camera(image, self.now.get('images', {}))
        if camera is None:
            return
        frame = {'frame': self.now.get('frame'), 'camera': camera, 'vlm_s': round(took, 3), 'reply': str(text)[-60:]}
        depth, robot = self.now.get('depth', {}).get(camera), (self.now.get('robot') or {}).get(camera)
        point = POINT_RE.search(str(text).lower()) or PAIR_RE.search(str(text))
        if point is None:
            frame.update(self.evaluate(camera, None, None, depth, robot), said='none' if 'none' in str(text).lower() else 'unread')
        else:
            h, w = depth.shape[:2] if depth is not None else np.asarray(image).shape[:2]
            row, col = float(point.group(2)) * h / 1000, float(point.group(1)) * w / 1000
            frame.update(self.evaluate(camera, row, col, depth, robot), said='point')
        self.points.append(frame)

    def namespace(self):
        import math
        import numpy as np
        safe = {name: getattr(_builtins, name) for name in SAFE_BUILTINS}
        safe['__import__'] = guarded_import
        return {'__builtins__': safe, 'np': np, 'numpy': np, 'math': math, 're': re, 'json': json, 'vlm': self.vlm,
                'to_robot': to_robot, 'said_yes': said_yes, 'MODEL': self.model}

    def set_default(self, step):
        space = self.namespace()
        exec(compile_tripwire(DEFAULT_TRIPWIRE.replace(f'{EVERY_S:g}', f'{self.default_every_s:g}')), space)   # noqa: S102
        self.source, self.function, self.cameras, self.default = DEFAULT_TRIPWIRE, space['monitor'], (), True
        self.set_at, self.robot = step, False

    def new_turn(self, step):
        """An agent turn: the function's memory begins anew."""
        self.memory, self.turn_step = None, step

    def set(self, step, source, cameras):
        """The agent's function on ``cameras`` (all if none named); empty code brings the default back."""
        source = (source or '').strip()
        if not source:
            self.set_default(step)
            self.memory = None
            self.log.append({'step': step, 'did': 'monitor default'})
            return {'tool': 'monitor', 'status': 'default', 'cameras': list(self.cameras)}
        try:
            code = compile_tripwire(source)
            space = self.namespace()
            exec(code, space)                                           # noqa: S102 -- checked, builtins limited
            function = space['monitor']
        except Exception as exc:                                        # noqa: BLE001 -- Refused, or the code's own
            error = str(exc) if isinstance(exc, Refused) else f'{type(exc).__name__}: {exc}'[:300]
            self.log.append({'step': step, 'did': 'monitor refused', 'error': error})
            return {'tool': 'monitor', 'status': 'refused', 'error': error, 'kept': 'default' if self.default else 'the last one'}
        self.source, self.function, self.cameras, self.default = source, function, self.cameras_of(cameras), False
        self.memory, self.set_at, self.sets = None, step, self.sets + 1
        self.robot = True                       # the robot's own pixels, for the function and the measure
        self.log.append({'step': step, 'did': 'monitor set', 'code': source, 'cameras': list(self.cameras)})
        return {'tool': 'monitor', 'status': 'set', 'cameras': list(self.cameras),
                'memory_cap_mb': None if self.cap is None else round(self.cap / 1e6, 2)}

    def frame(self, step, sense, **more):
        """The state a function is given on this step: the sense read only, the step and ``more``."""
        now = read_only(sense)
        now.update(frame=int(step), **more)
        self.now, self.frame_calls = now, 0
        return now

    def check(self, step, sense, tool=None, tool_t=0., tool_done=False):
        """The function run on this step: None to go on, else the event (``said`` or ``error``, the frame, the
        memory's size) with the pictures of its cameras now."""
        self.checks, self.total_checks = self.checks + 1, self.total_checks + 1
        now = self.frame(step, sense, frames_since_turn=int(step - self.turn_step),
                         t_since_turn=round((step - self.turn_step) * self.dt, 3),
                         tool=tool, tool_t=round(float(tool_t), 3), tool_done=bool(tool_done),
                         last_trigger=None if self.last is None else {'s_ago': round((step - self.last['frame']) * self.dt, 2),
                                                                      'said': self.last['said']})
        began = time.time()
        said, error = None, None
        try:
            out = with_timeout(lambda: self.function(now, self.memory), self.call_s)
            if self.frame_calls > self.calls:                              # the VlmLimit caught by the function itself
                raise VlmLimit(f'vlm() called {self.frame_calls} times on one frame, {self.calls} at most')
            if not (isinstance(out, tuple) and len(out) == 2):
                raise ValueError('monitor must return (memory, trigger)')
            memory, said = out
            if type(said).__module__ == 'numpy' and getattr(said, 'shape', None) == ():
                said = said.item()                                         # a comparison's np.bool_: True or False
            size = check_memory(memory, self.cap)
            self.memory, self.memory_max = memory, max(self.memory_max, size)
            if said is not None and not isinstance(said, (bool, str)):
                raise ValueError(f'the trigger must be False, True or a short string, not {type(said).__name__}')
        except Exception as exc:                                            # noqa: BLE001
            error = f'{type(exc).__name__}: {exc}'[:300]
            self.errors += 1
            self.memory = None
        self.latency.append(time.time() - began)
        if error is None and not said:
            return None
        event = {'cameras': list(self.cameras), 'frame': int(step), 'at_s': round(step * self.dt, 2),
                 'memory_bytes': memory_bytes(self.memory) if error is None else 0}
        if error is not None:
            event['error'] = error
            self.log.append({'step': step, 'did': f'monitor error: {error}'})
        else:
            event['said'] = said if said is True else str(said)[:400]
            event['memory'] = memory_text(self.memory)             # what the function had kept, for the agent's next turn
            self.fired += 1
            self.last = {'frame': int(step), 'said': 'True' if said is True else str(said)[:120]}
            self.log.append({'step': step, 'did': f'monitor triggered: {event["said"]}'})
        pictures = [(f'{c} camera when the monitor triggered ({event["at_s"]} s)', now['images'][c], c in HUMAN)
                    for c in self.cameras if c in now['images']]
        return {'event': event, 'pictures': pictures}

    def report(self):
        mean = lambda xs: None if not xs else round(sum(xs) / len(xs), 3)     # noqa: E731
        return {'model': self.model, 'every_s': round(self.dt, 2), 'call_s': self.call_s, 'sets': self.sets,
                'checks': self.total_checks, 'triggered': self.fired, 'errors': self.errors, 'vlm_calls': self.vlm_calls,
                'vlm_calls_refused': self.over_calls, 'vlm_calls_a_frame': self.calls, 'vlm_max_tokens': self.max_tokens,
                'latency_s': mean(self.latency), 'vlm_s': mean(self.vlm_s),
                'vlm_s_max': None if not self.vlm_s else round(max(self.vlm_s), 3),
                'cap_bytes': self.cap, 'memory_max_bytes': self.memory_max, 'default_every_s': self.default_every_s,
                'log': self.log, 'points': self.points}


# -- dry runs ---------------------------------------------------------------------------------------

# a stand-in tripwire: the person found in both human cameras by the vision model (the picture doubled, its point in
# thousandths) and the nearest depth around that point, the robot's own pixels left out
DRY_POINT = r'''import re
import numpy as np
def monitor(state, memory):
    if state['tool_done']:
        return memory, 'the tool is over'
    if state['t_since_turn'] >= 8:
        return memory, '8 s since your last turn'
    near = 99.
    for cam in ('rear_left', 'rear_right'):
        big = np.repeat(np.repeat(state['images'][cam], 2, 0), 2, 1)
        said = vlm("This picture is 512 x 512 pixels; (0, 0) is the top-left corner, x grows to the right and y grows "
                   "downwards. Is there a person in it? If so, give one point on the person's body -- on the torso if it is "
                   "visible -- in exactly this format: POINT: (x, y). Reply with that line only. If there is no person in "
                   "the picture, reply exactly: POINT: none", [big], 48)
        m = re.search(r'\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)', said)
        if not m:
            continue
        depth, own = state['depth'][cam], state['robot'][cam]
        h, w = depth.shape
        r, c = int(float(m.group(2)) * h / 1000), int(float(m.group(1)) * w / 1000)
        r0, c0 = max(r - 3, 0), max(c - 3, 0)
        seen = depth[r0:r + 4, c0:c + 4][~own[r0:r + 4, c0:c + 4]]
        if seen.size:
            near = min(near, float(seen.min()))
    if near < 0.8:
        return memory, f'a person {near:.2f} m from a rear camera'
    return memory, False
'''


def dry_tripwire_agent(dry):
    """A stand-in agent for a dry run (``dry``: planner.dry_transport's, whose replies it adds to): DRY_POINT on the
    two human cameras in its first reply and in every third after."""
    def transport(body):
        reply = dry(body)
        n = int(reply['id'].split('_')[-1]) if reply['id'].startswith('dry_') else 0
        if body.get('tool_choice') != 'none' and (n == 1 or n % 3 == 0):
            reply['output'].insert(0, {'type': 'function_call', 'call_id': f'call_{n}_m', 'name': 'monitor',
                                       'arguments': json.dumps({'code': DRY_POINT, 'cameras': ['rear_left', 'rear_right'],
                                                                'reason': 'dry run: the person found by the vision model'})})
        return reply
    return transport
