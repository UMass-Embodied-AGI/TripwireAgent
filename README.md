# Tripwire: Robot Agents that Program Their Own Interrupts under Human Disturbance

[Paper](https://arxiv.org/abs/2611.27182) | [Project page](https://umass-embodied-agi.github.io/TripwireAgent/)

Code for **TRIP**, a harness that puts an agent around a frozen robot policy and wakes the agent only when a
*tripwire* fires, and for **RoboHD**, a benchmark of robot manipulation under human disturbance built on RoboCasa365.

- **TRIP** (`trip/`). An agent (an OpenAI model) directs a robot policy through tool calls. On each turn it may
  write a tripwire: a Python function that runs on every control step on the robot's cameras, with depth and a small
  vision-language model. The policy runs until the tripwire fires, so the agent is asked only when something
  needs a decision, and a person who walks up interrupts a policy call that is still running.
- **RoboHD** (`robohd/`). 168 scenes in RoboCasa365 kitchens with a reactive person who blocks the robot's route,
  moves a task object, changes a fixture's state, or works beside the robot. An episode succeeds only if the task is
  done and the robot never touches the person.
- **Policies** (`policies/`). Servers for GR00T N1.5, REKI-2B, Xiaomi-Robotics-1 and PatchWAM behind one protocol.

## Quick start

```bash
bash scripts/setup.sh core xr1       # RoboCasa365, assets, dataset episodes, the avatar, the VLM, one policy
# put BONES-SEED under data/bones_seed (docs/DATA.md), then:
bash scripts/setup.sh motions verify

# a smoke test without any model or API key
bash scripts/run.sh zero --scenes dspa_mop_route_hot_dog_setup --max-steps 200 --video --output runs/check

# a policy alone, then behind TRIP, on all 168 scenes
bash scripts/run.sh xr1 --output runs/xr1 --workers 16
export OPENAI_API_KEY=...
bash scripts/run.sh xr1 --method trip --budget-usd 70 --output runs/xr1_trip --workers 16
```

## Documentation

| | |
| --- | --- |
| [docs/INSTALL.md](docs/INSTALL.md) | requirements, what `scripts/setup.sh` installs, the API key |
| [docs/DATA.md](docs/DATA.md) | the data RoboHD needs, and how the person's motions are built from your BONES-SEED download |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | running an evaluation, the protocol, the commands for the paper's main table |
| [docs/BENCHMARK.md](docs/BENCHMARK.md) | RoboHD's scenes, the reactive person, starts, the contact check |
| [docs/EXTENDING.md](docs/EXTENDING.md) | how the harness works, and adding a method, an agent model, a policy, a robot or a scene |
| [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md) | the licences of the code, models and data this repository uses |

## Layout

```
trip/        the harness: agent loop, tripwire sandbox, conversation, methods, the RoboCasa embodiment, the VLM server
robohd/      the benchmark: scenes, the reactive person, the environment, the evaluation and its summary
policies/    the policy servers
scripts/     setup.sh, run.sh, and scripts/paper/main_table.sh with the commands for the main table
tests/       unit tests (bash scripts/setup.sh tests)
```

## Licences and data

The code and the scene definitions of this repository are released under the [MIT licence](LICENSE). Everything
else is downloaded from its own source under its own licence: the RoboCasa365 assets and episodes, the policy and
VLM weights, the person's avatar and the BONES-SEED motion capture clips. BONES-SEED may not be redistributed, so
the person's motions are rebuilt on your machine from your own download.
See [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md).

The person's motions in RoboHD use Motion Data by [Bones Studio](https://bones.studio/). Use of the underlying
dataset is subject to the [BONES-SEED Dataset License Agreement](https://bones.studio/info/seed-license).
