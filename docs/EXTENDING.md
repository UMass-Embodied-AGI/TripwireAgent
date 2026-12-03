# Extending the harness

The code has three parts, and each can be extended separately:

- **`trip/`**: the harness. The agent loop, the tripwire sandbox, the conversation with the model and the methods.
  It knows the robot only through an *embodiment*.
- **`policies/`**: policy servers. Any model that maps an observation to an action chunk.
- **`robohd/`**: the benchmark. The scenes, the reactive person and the evaluation loop.

## How an episode runs

`robohd.evaluate` steps the environment and asks a *policy* for action chunks: `policy.infer(request) ->
{'actions': ...}`. With `--method`, `trip.cli.wrap_policy` puts an agent (`trip.agent.Agent`) in front of the policy
server. The agent behaves as a policy to the loop, so the loop is the same with and without it.

Inside `Agent.infer`:

1. **Tools.** The current tool (a `Run`) gives the next action rows. A `vla` run forwards the request to the wrapped
   policy, the other tools compute their own actions.
2. **Tripwire.** For `trip`, the agent's tripwire (`trip.tripwire.Tripwire`) runs on every control step. It is a
   Python function `monitor(state, memory)` that the agent wrote. It runs in a sandbox that allows numpy, math, json,
   re and statistics and limits each check to 4 s. Each check sees the named cameras with depth, the robot's own
   pixels and the base odometry, and may make at most two calls to the served VLM, 64 tokens each. Its memory holds
   at most two frames of every camera.
3. **Agent turn.** When the tripwire fires, or the tool ends, the agent gets a turn
   (`trip.planner.Planner`, one OpenAI Responses API conversation). The simulation pauses during the turn. The agent
   sees the tool results, pictures it asks for, the robot's state and the money spent, and answers with tool calls:
   `vla`, `wait`, `move_arm_to`, `move_arm_by`, `gripper`, `grasp_at`, `move_base`, `locate`, `view`,
   `monitor` (the tripwire) and `finish`
4. **Limits.** The episode ends at `finish`, after 100 turns, at the spend cap, or after an hour of wall-clock time.

`agentic` is the same loop without a tripwire. The agent gets a turn after every tool, and `vla`/`wait` run for the
seconds it gives.

## A new method

A method is a small class in `trip/methods.py`. Register it, and `--method` accepts it:

```python
from trip import methods

@methods.register
class TripSlowTripwire(methods.Trip):
    """TRIP with a tripwire that may take 8 s per check."""
    name = 'trip-slow'
    call_s = 8.
```

What a `Method` can set:

- **Agent:** `model`, `effort`, `max_turns`, `episode_usd`, `wall_s`.
- **Tools:** the tool caps (`tool_cap_s`, `idle_cap_s`).
- **Tripwire:** its limits (`every_s`, `call_s`, `memory_factor`, `vlm_calls`, `vlm_tokens`).
- **Text:** the prompt module (`prompts`).
- **Robot:** the embodiment class (`embodiment`).
- **Building blocks:** what the agent is told of its tripwire (`tripwire_spec`), and the tripwire itself
  (`make_tripwire`).

Register the method before `robohd.evaluate` parses its arguments, for example in a small script that imports your
module and then calls `robohd.evaluate.main()`.

## Another agent model

The agent talks to the OpenAI Responses API through `trip/llm.py`, using only the standard library. To use another
OpenAI model, add its price per million tokens to `llm.PRICES` in dollars (input, cached input, output, cache writes). The ledger
and the spend caps need the price. Then pass `--agent-model <name>`.

An endpoint that speaks the same API can be reached by setting `OPENAI_BASE_URL`.

## Another policy

A policy is a websocket server (`policies/serve.py`):

1. Write an adapter with `metadata` and `infer(obs) -> {'actions': chunk}`.
2. Register it in `ADAPTERS`.

The environment sends RoboCasa's observation unchanged, so the image size, the state layout and the action order
are the adapter's concern. The metadata may say:

- how many actions of each chunk to execute (`replan_steps`);
- a window of past frames it needs (`history`);
- a `name`.

The agent's prompt calls the policy by name. Names that start with `xr1`, `reki` or `patchwam` are presented as
Xiaomi-Robotics-1, REKI-2B or PatchWAM; any other name as GR00T. This mapping is `SKILLS` in `trip/agent.py`; add
a name there to give the agent a different one.

## Another robot or environment

The harness reads the robot only through `trip.embodiment.Embodiment`. `trip/robocasa.py` implements it for the
PandaOmron in RoboCasa. A new robot or simulator implements the same interface:

| Group | Methods |
| --- | --- |
| State | `reset`, `pose` (base x, y, yaw), `gripper`, `gripper_world`, `fingers`, `closed`, `to_robot` |
| Sensing | `picture`, `depth`, `mask` (the robot's own pixels), `human_views` (the cameras that look for people), `points` (pixels to 3-D), `camera_text` |
| Acting | `rest`, `hold`, `rows` (a chunk to action rows), `still`, `policy` (a `vla` run), `act` (the direct tools) |
| Logging only | `clearance`, `point_truth` |

It also needs its own prompt text: an object with `system_prompt(...)` and `tool_schemas(...)` like
`trip/prompts.py`, which names the robot, its cameras and its tools. Set both on a method:

```python
@methods.register
class TripMyRobot(methods.Trip):
    name = 'trip-myrobot'
    embodiment = MyRobot          # an Embodiment subclass
    prompts = my_robot_prompts    # system_prompt(...), tool_schemas(...), TEMPLATE
```

The environment the agent is bound to (`Agent.bind(env)`) must give what the embodiment reads. The RoboCasa
embodiment reads:

- `env.inner`: the robosuite environment, with its `sim`, `robots` and `control_timestep`;
- `env.horizon`;
- `env.person_capsules()` and `env.robot_bodies()`, for logging the true clearance only. The agent never sees these.

## Another benchmark scene

A RoboHD scene is a JSON file in `robohd/scenes/` plus the donor file of the same name in `robohd/donors/`, which
names the RoboCasa365 task and episode it starts from. [BENCHMARK.md](BENCHMARK.md) describes the fields. The person's
motion is built from BONES-SEED by `robohd.motion.build` ([DATA.md](DATA.md)).
