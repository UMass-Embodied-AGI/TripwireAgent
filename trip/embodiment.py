"""What the agent needs of a robot in an environment. agent.Agent runs the loop -- the agent's turns, the tripwire,
the limits -- and asks an Embodiment for everything else: what the cameras see, where the robot is, and the Runs
that move it. robocasa.RoboCasa is the PandaOmron mobile manipulator in RoboCasa kitchens.

A new robot or environment subclasses Embodiment; the prompts name the robot, its cameras and its tools, so it
brings its own text too (``methods.Method.prompts``).
"""


class Run:
    """A tool under way: ``step(request)`` gives its next action rows, or None once it is over (``result``: what the
    agent is told). ``counted``: the kind of time its steps count as in the report ('run', 'stop', 'move', 'arm')."""
    counted = 'arm'

    def __init__(self, agent, name):
        self.agent, self.body, self.name, self.steps, self.result = agent, agent.body, name, 0, None
        self.counted = agent.body.counted.get(name, 'arm')

    def done(self, status, **more):
        self.result = {'tool': self.name, 'status': status, 'seconds': round(self.steps * self.body.dt, 2), **more}
        return None

    def rows(self, rows):
        self.steps += len(rows)
        return rows


class Embodiment:
    """The interface. Points are in the robot's frame (x forward, y left of the base centre, z up from the floor)
    unless they are called world; ``request`` is the observation the episode loop gives a policy (``video.*``,
    ``state.*``, ``annotation.human.task_description``, ``meta: {step, first}``)."""
    dt = .05                    # s a control step
    cameras = {}                # the robot's cameras by the name the agent uses -> the request's video key
    human_cameras = ()          # the cameras that look for the person: their pictures are kept between the agent's looks
    view_default = ()           # the cameras a view shows unasked
    counted = {'vla': 'run', 'wait': 'stop', 'idle': 'stop', 'move_base': 'move'}

    def bind(self, env):
        """The episode's environment."""
        self.env = env

    def reset(self, request):
        """An episode's first request: read what stays fixed for the episode (the picture size, the base's model)."""
        raise NotImplementedError

    # -- the robot's state ---------------------------------------------------------------------

    def pose(self, request):
        """The base (x, y, yaw), world."""
        raise NotImplementedError

    def gripper(self, request):
        """The gripper [x, y, z] in the robot's frame, rounded."""
        raise NotImplementedError

    def gripper_world(self, request):
        raise NotImplementedError

    def fingers(self, request):
        """How far apart the fingers are (m)."""
        raise NotImplementedError

    def closed(self, row):
        """Whether an action row commands the gripper closed."""
        raise NotImplementedError

    def to_robot(self, point, pose):
        """A world point in the frame of the robot at ``pose``."""
        raise NotImplementedError

    # -- what it sees --------------------------------------------------------------------------

    def picture(self, request, camera):
        """A robot camera's picture now (H x W x 3 uint8)."""
        raise NotImplementedError

    def depth(self, request, camera):
        """A robot camera's depth now (H x W, metres along the ray)."""
        raise NotImplementedError

    def mask(self, request, camera):
        """Where the robot's own body is in a camera's picture now (H x W bool), a human camera's too."""
        raise NotImplementedError

    def human_views(self, request):
        """The human cameras now: {camera: {'image', 'depth', ...}} -- whatever ``points`` needs to read one later."""
        raise NotImplementedError

    def points(self, request, camera, pixels, view=None):
        """World points at ``pixels`` ((row, column)) of a robot camera's picture now, or of a human camera's kept
        ``view``; None where the camera sees nothing."""
        raise NotImplementedError

    def camera_text(self, frames):
        """What the system prompt says of the cameras (the fields of its text)."""
        raise NotImplementedError

    # -- what moves it -------------------------------------------------------------------------

    def rest(self):
        """An action row that does nothing."""
        raise NotImplementedError

    def hold(self, n, last):
        """``n`` rows holding still, the gripper and the control mode as in the row ``last``."""
        raise NotImplementedError

    def rows(self, actions):
        """A policy reply's action chunk as a list of action rows."""
        raise NotImplementedError

    def still(self, agent, name, n):
        """A Run that holds still for ``n`` steps."""
        raise NotImplementedError

    def policy(self, agent, n, instruction):
        """A Run of the policy with ``instruction``, ``n`` steps at most."""
        raise NotImplementedError

    def act(self, agent, tool, args, request):
        """A Run for a direct-action tool call (the tools of the method's schemas that move the robot)."""
        raise NotImplementedError

    # -- for the record only -------------------------------------------------------------------

    def clearance(self):
        """The person's true clearance to the robot now (m), None without a person. Logged, never shown to the agent
        or to a tripwire."""
        return None

    def point_truth(self, request, camera, row, col, depth, mask):
        """What a point the tripwire's vision model gave measures against the truth. Logged only."""
        return {'clearance': self.clearance()}
