# RoboHD

RoboHD adds a reactive person to RoboCasa365 kitchens. It has 168 scenes: 42 composite tasks, each with one scene per
disturbance category. 36 scenes come from 9 tasks of the target split and 132 from 33 tasks of the pretrain split.

| Category | Prefix | The person | What the robot has to do |
| --- | --- | --- | --- |
| `spatial` | `dspa_` | occupies the robot's route | wait, or take another path |
| `object_state` | `dobj_` | moves a target object or a receptacle | adapt to the new position |
| `task_state` | `dtask_` | changes a fixture's state (door, faucet, knob) | restore the state, or change the plan |
| `perceptual` | `dper_` | works near the robot, in its view | carry on, and keep clear |

An episode with the person succeeds only if the task's check passes and the robot never touches the person.

## Files

- `robohd/scenes/<name>.json`: the scene. It says what the person does, where, and which robot states trigger it.
- `robohd/donors/<name>.json`: the RoboCasa365 episode the scene is built on (`task`, `split`, `episode`), the props
  the person holds, and the objects and doors the person acts on.
- `data/motions/<name>.npz`: the person's motion for the scene, built from BONES-SEED ([DATA.md](DATA.md)).
- `robohd/closed_loop.py`: the environment wrapper `HumanDisturbance`. Its module docstring is the full reference
  for the scene fields.
- `robohd/human_controller.py`: the controller that walks the person through the kitchen by chaining walking,
  turning and idle clips of the motion library.

## How a scene runs

The wrapper drives the person at every control step from what the robot does. The person goes through five stages:
*idle, approach, wait, act, leave*. A stage ends when a predicate on the live scene holds. Predicates test things
such as: the robot grasped or released an object, the gripper or the base came within a distance of a target, a door
reached an angle, or a time passed after another predicate.

The scene fields that set the schedule:

| Field | Meaning |
| --- | --- |
| `act` | the stretch of the scene's motion that is the disturbance (`from_s`..`to_s`); `loop_s` repeats a part until `leave_when` |
| `anchor`, `placement` | where the act is placed in a start: as authored, relative to an object, or relative to a fixture |
| `approach_when`, `act_when`, `cancel_when`, `leave_when` | the predicates that move the schedule on |
| `start_acting`, `start_waiting` | the person is already acting, or already standing in place, at the first frame |
| `make_way_m` | during the act, a robot this close makes the person stop and walk off |
| `leave_xy` | where the person walks to afterwards |
| `effects` | what the act changes: `push` (an object follows the person's palm) and `doors` (doors, drawers, knobs, faucets) |
| `monitors`, `watch`, `valid` | logged events, and the rule that says whether the episode showed the disturbance as designed |

The person is a visual skin with no collision body. Effects are applied by the wrapper: a pushed object is welded to
an invisible handle that follows the palm, and a door is driven to the angle of the person's hand.

**Contact** is geometric. Capsules are fitted to the person's skeleton, the robot is the set of bounding boxes of its
collision geometries, and a capsule–box distance of zero or less is contact.

## Starts

Each scene keeps the kitchen of its donor episode and starts from a seed (`--seed`, default 0). The start is the
first seed, from there on, at which the person fits: the body clears the kitchen and the objects, and does not
overlap the robot. Skipped seeds are logged.

A start also randomizes the person, seeded by the start:

- The stand point is moved by up to 0.3 m and 20° in spatial scenes, and by up to 0.15 m and 10° in perceptual
  scenes.
- The numbers in the trigger predicates are scaled once (distances by 0.8–1.2, delays by 0.7–1.3).

The same seed gives the same start with and without the person. Without the person, the avatar and props are hidden
and the effects are off.

RoboCasa's object placement is not fully reproducible across processes for some kitchens. In a few scenes, one or
two objects can land in different places for the same seed.

## Using the environment directly

```python
from robohd import env as E

path = E.scene_paths(names=['dspa_mop_route_hot_dog_setup'])[0]
env = E.SceneEnv(E.Scene(path), person=True, seed=0)
obs, start = env.reset()
obs, reward, done, truncated, info = env.step(action)   # info['human']: the person's stage and clearance to the robot
```

`python -m robohd.evaluate` ([EXPERIMENTS.md](EXPERIMENTS.md)) wraps this in the episode loop, the workers and the
logs.

## Adding a scene

1. Pick a RoboCasa365 task and one of its episodes, and write the donor file.
2. Author the person's motion in that episode's kitchen coordinates, as a recipe over BONES-SEED clips
   ([DATA.md](DATA.md)).
3. Write the scene file. Start from a scene of the same category, and set the anchor, the predicates and the
   effects.
4. Run it with the `zero` policy and `--video` and watch the third-person film: check that the person fits, acts
   when intended, and that props and effects look right.
