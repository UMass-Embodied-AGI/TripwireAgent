"""The methods: how an agent is put around a frozen policy. ``--method`` picks one (cli.py); without it the policy
runs alone.

    trip             the agent is woken only when the tripwire it writes fires: a Python function run on every
                     control step, with depth and a small served vision-language model; vla and wait run until it
    agentic          the agentic harness baseline: the agent is asked after every tool it calls; vla and wait run
                     the seconds it gives

A new method is a subclass registered with ``register``; another robot or environment is another ``embodiment``
(embodiment.Embodiment) and ``prompts`` (an object with prompts.py's ``system_prompt`` and ``tool_schemas``).
"""
import os

from trip import agent as A
from trip import planner as L
from trip import prompts as P
from trip import tripwire as W
from trip.robocasa import RoboCasa

METHODS = {}


def register(method):
    """Adds a Method to ``--method``'s choices (a decorator)."""
    METHODS[method.name] = method
    return method


class Method:
    """What every method sets. One conversation an episode, summarized anew past ``compact_tokens``; the tools as the
    API's function calls, several a reply, a reply a turn (``max_turns``, then the episode ends); ``max_instant``
    tools that take no time in a row before a short wait; ``wall_s`` of wall clock an episode, the agent's thinking
    included; ``episode_usd`` of the agent's spend an episode (``--episode-usd``)."""
    name = None
    version = '1'                                 # an output folder holds rows of one method and version (cli.check_output)
    model, effort = 'gpt-6.1-sol', 'xhigh'        # --agent-model, --agent-effort
    max_turns = 100
    api_timeout = 900.
    compact_tokens = L.COMPACT_TOKENS
    max_instant = 30
    wall_s = 3600.
    episode_usd = None
    vla_default = 16.                             # a vla call's seconds when the agent gives 0
    piece = A.PIECE                               # steps a reply carries while a tool runs
    tool_cap_s = idle_cap_s = None
    success_refusals = 0
    prompts = P
    embodiment = RoboCasa
    dry_transport = staticmethod(L.dry_transport)

    def tripwire_spec(self):
        """What the agent is told of its tripwire (prompts.system_prompt); None without one."""
        return None

    def make_planner(self, transport=None, ledger=None):
        return L.Planner(self.model, effort=self.effort, max_turns=self.max_turns, api_timeout=self.api_timeout,
                         compact_tokens=self.compact_tokens, tripwire=self.tripwire_spec(), transport=transport,
                         ledger=ledger, prompts=self.prompts)

    def make_tripwire(self, dry):
        """The tripwire of an agent, None without one; ``dry``: nothing is served."""
        return None

    def wrap(self, policy, transport=None, ledger=None):
        """The agent around ``policy``; ``transport`` stands in for the API (a dry run, a test)."""
        return A.Agent(policy, self.make_planner(transport, ledger), self, self.embodiment(),
                       self.make_tripwire(dry=transport is not None))


@register
class Agentic(Method):
    """The agent asked after every tool: a vla call runs the seconds it gives (1-16), a wait 0.4-3 s; it sees the
    person only through the pictures it views between calls; each output tells the episode's money and replies."""
    name = 'agentic'


@register
class Trip(Method):
    """TRIP: the agent woken only by its own tripwire (tripwire.Tripwire). Each turn it may write ``def monitor(state,
    memory)``, run on every control step (``piece`` 1) on the cameras it names, with depth, the robot's own pixels,
    the base's odometry and the served model (``vlm_model``; ``vlm_calls`` a step at most, ``vlm_tokens`` an answer at
    most), each check within ``call_s`` of wall clock; its memory, within ``memory_factor`` frames of every camera's
    picture and depth, begins anew each turn. vla and wait run until it fires (``tool_cap_s`` at most, then the robot
    holds still until it); a tool that ends on its own leaves the robot holding still until it fires (after
    ``idle_cap_s`` the agent is woken anyway). The default tripwire fires when the tool is over or after
    ``every_s``. A finish with success while the episode runs on is refused ``success_refusals`` times (the episode
    ends by itself once the task's check passes)."""
    name = 'trip'
    piece = 1
    tool_cap_s = 60.
    idle_cap_s = 10.
    success_refusals = 2
    every_s = W.EVERY_S
    call_s = W.CALL_S
    memory_factor = W.MEMORY_FACTOR
    vlm_model = W.MODEL
    vlm_tokens = W.MAX_TOKENS
    vlm_calls = W.VLM_CALLS
    dry_transport = staticmethod(lambda: W.dry_tripwire_agent(L.dry_transport()))

    def tripwire_spec(self):
        return {'every_s': self.every_s, 'cap_s': self.tool_cap_s, 'idle_cap_s': self.idle_cap_s, 'call_s': self.call_s,
                'factor': self.memory_factor, 'model': self.vlm_model, 'max_tokens': self.vlm_tokens, 'calls': self.vlm_calls}

    def vlm_transport(self, dry):
        """The vision model: the served one (``VLM_SERVER``), a stand-in for a dry run without one, else none --
        ``vlm()`` then fails the check and says so."""
        if os.environ.get(W.VLM_SERVER):
            return W.server_transport(timeout=60.)
        return W.dry_transport() if dry else W.no_vlm

    def make_tripwire(self, dry):
        return W.Tripwire(transport=self.vlm_transport(dry), every_s=self.every_s, model=self.vlm_model,
                          max_tokens=self.vlm_tokens, call_s=self.call_s, calls=self.vlm_calls)
