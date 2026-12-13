# RoboAide

RoboAide is a benchmark for language models that drive a robot to help a person who needs assistance. A model receives a
caregiver's note, the robot's own low-level tools and the robot's own cameras, and has to carry out the task in a simulated home
with physical, passive people in it.

![The RoboAide home from above, by day](docs/images/home_top_day.jpg)

- **Scenes.** Six rooms of one apartment, each a benchmark scene with its own tasks. The rooms also build together as one model
  (the home): 1,804 published objects, working devices (beds, wheelchair, walker, kettle, taps, shower, crib, drawers,
  doors, switches, lights, ...) and soft goods.
- **People.** An old person (the s01 care_room resident), a mother, a child and a baby, modelled as articulated bodies. They are never driven
  by a model; tasks check hand-overs, reach and contact forces on them.
- **Robots.** Hello Robot Stretch 3, PAL TIAGo++, Rainbow Robotics RB-Y1 and Unitree G1, each with the interface of the real robot.
  There are no skill-level tools: a model commands joints, base velocities and grippers.
- **Physics and images.** MuJoCo 4 for physics. The robot's camera images are rendered with Blender Cycles.
- **Harness.** The model runs in its own command-line tool (Claude Code or Codex), and the robot's tools reach it as one MCP
  server. Every episode is recorded so that it can be replayed, resumed after an interruption and graded again.

## Scenes

| Id | Name | Room | Tasks |
|---|---|---|---|
| s01 | care_room | Care room (a single room in a care home) | 12 |
| s02 | kitchen_dining | Kitchen and dining room | 1 |
| s03 | living_foyer | Living room, foyer, balcony and entry porch | 4 |
| s04 | care_bathroom | Accessible bathroom | 1 |
| s05 | child_room | Child's room | 1 |
| s06 | nursery | Nursery | 1 |

The ids are stable; `benchmark/scenes.yaml` gives each scene's name, adapter and task folder. Each task lives in
`benchmark/<scene>/tasks/<task>/` (the note, the opening state and the grader); [docs/tasks.md](docs/tasks.md) describes the
format. s01 care_room's twelve tasks, for example:

| Task | What the note asks for |
|---|---|
| `asleep-tv-ac-ceiling` | He fell asleep with the TV, the air conditioner and the ceiling light on: settle the room for the night |
| `fetch-cup-right-hand` | Open the lidded cup, set it at his right hand, then pour water from the vacuum flask |
| `walk-to-window-folded-walker` | Clear his way, unfold and latch the walker, park it in front of him |
| `wheelchair-out-the-door` | Push him in his wheelchair out of the room |

The other scenes' tasks: `clear-breakfast` (s02 kitchen_dining); `bring-laundry-inside-when-it-rains`, `hang-wet-garment`,
`pack-for-going-out` and `tap-left-running` (s03 living_foyer); `prepare-shower` (s04 care_bathroom); `desk-lamp-homework` (s05 child_room); `clear-sleeping-crib` (s06 nursery).

The home builds all six rooms, the shell (walls, doors, windows, façade) and the garden as one model, for whole-home views
and checks; see [docs/home-mode.md](docs/home-mode.md).

## Install

Linux and Python 3.13. Images need an NVIDIA GPU.

```
python3.13 -m venv .venv && . .venv/bin/activate
pip install -r requirements-lock.txt                  # the exact versions the benchmark is verified with
pip install -e ".[render,dev]"                        # render: camera images (Blender's bpy module); dev: pytest, ruff
python roboaide/harness/run_code/env.py build         # the sandbox a model's own code runs in (needs uv; about 6 GB)
python -m roboaide.harness fetch                      # robot models and the asset pack; checks everything
```

`fetch` downloads the four robot models (MuJoCo Menagerie) and the G1 walking controller (NVIDIA GR00T Whole-Body Control)
unchanged from their own repositories, then the asset pack (objects, textures, the people), 4.5 GB in five shards (5.4 GB unpacked) from
Hugging Face (`https://huggingface.co/datasets/fanchangxuan/roboaide-assets`). Every file is checked against its sha256. To install the
assets from shards you already have, use `python -m roboaide.harness fetch --assets-from <folder with the shards>`.
[docs/assets.md](docs/assets.md) describes the pack.

## Quick start

```
python -m roboaide.harness validate --deep benchmark/s01/tasks     # every task builds and its grader evaluates
python -m roboaide.harness run batch.example.yaml --dry-run         # check a batch and the model tools
python -m roboaide.harness run batch.example.yaml                   # run it, or continue it
python -m benchmark.home.build --mode home --json build.json        # build the whole home and report per room
```

`batch.example.yaml` is a commented example: the scene, the tasks, the robots, the models and the machine. One episode is one
task, one robot and one model. It ends when the model calls `done`, or when its budget runs out (24 hours per episode, counted
in simulated time plus the model's own time).

CPU cores: by default a batch uses min(32, usable cores - headroom), headroom = max(2, 10 %), where usable means this process's CPU
affinity capped by the cgroup quota; `--cores N` or `ROBOAIDE_CORES=N` overrides it, never above the usable cores.

## Evaluation

An episode is graded when the model calls `done` or its budget runs out. The grader reads the simulation's state directly
(positions, joint angles, device states, liquid amounts, contact history), never the images or what the model says:

- **success**: every stage condition of the task holds at the end (and conditions that must hold all along did);
- **milestones**: partial credit from 0 to 1;
- **rules**: the robot's force on a person stays under the limit for that part of the body, nobody ends up on the floor, and
  the task's own safety rules hold. A violation fails the episode.

`python -m roboaide.harness replay <episode>` reruns an episode from its log and checks the grade; `resume` continues an
interrupted one. [docs/tasks.md](docs/tasks.md) describes grading, [docs/running.md](docs/running.md) what is written per episode.

## Robots

| Robot | Base | Arms and hands |
|---|---|---|
| Hello Robot Stretch 3 (`stretch3`) | two wheels and a caster | lift 0-1.1 m, telescoping arm, 3-joint wrist, one compliant gripper |
| PAL TIAGo++ (`tiago_dual`) | four mecanum wheels | lifting torso, two 7-joint arms, parallel grippers |
| Rainbow Robotics RB-Y1 (`rby1a`) | two wheels | 6-joint torso, two 7-joint arms, parallel grippers |
| Unitree G1 (`g1`) | two legs (NVIDIA GR00T walking controller) | 29 joints, two 7-joint arms, three-finger Dex3-1 hands |

Each robot's interface, cameras and reach are in [docs/robots.md](docs/robots.md).

## Tests

```
pytest -n 16                  # everything except the render and stress tests
pytest -m quick -n 16         # the quick tier while developing (about 1.5 minutes)
pytest -m render              # camera images through Blender (needs the GPU)
```

[docs/testing.md](docs/testing.md) lists what is tested; [docs/physics.md](docs/physics.md) gives the physics settings and what
the simulation does not do well and the lessons behind the collision sets.

## Citation

```bibtex
@software{roboaide,
  author  = {Fan, Changxuan},
  title   = {{RoboAide}: a benchmark for language models that drive a robot to help a person who needs assistance},
  version = {0.3.0},
  year    = {2026}
}
```

## Licence

The code is under the MIT License (`LICENSE`). The benchmark data is mixed: most of it is under CC BY 4.0 or CC0 1.0, but some
assets are under CC BY-NC 4.0 (non-commercial). The asset pack's manifest gives the licence of every file. `NOTICE` lists all
third-party material and says which parts are non-commercial. The optional `render` extra installs Blender's `bpy`
module, which is under the GNU GPL 3.0; it is not part of this repository.

Questions and bug reports go to the GitHub issues; see `.github/CONTRIBUTING.md`.
