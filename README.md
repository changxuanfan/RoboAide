# RoboAide

RoboAide is a benchmark for language models that drive a robot to help a person who needs assistance. A model is given a caregiver's note, the
robot's own low-level tools and the robot's own cameras, and has to carry out the task in a simulated room with a physical,
passive resident in it. The first scene, S01, is a single care room with 12 tasks and four robots.

- Physics: MuJoCo 4, one furnished room with about 1,000 movable bodies, working devices (bed, wheelchair, walker, oxygen
  concentrator, kettle, thermometer, call system, doors, curtains, ...) and a resident modelled as an articulated body
  that is never driven by a model.
- Images: the robot's own cameras, rendered with Blender Cycles.
- Robots: Hello Robot Stretch 3, PAL TIAGo++, Rainbow Robotics RB-Y1 and Unitree G1, each with the interface of the real robot.
  There are no skill-level tools; a model commands joints, base velocities and grippers. See [docs/robots.md](docs/robots.md).
- Harness: the model runs in its own command-line tool (Claude Code or Codex). The robot's tools reach it as one MCP server.
  Every episode is recorded so that it can be replayed, resumed after an interruption and graded again.

## Tasks

| Task | What the note asks for | Resident |
|---|---|---|
| `asleep-tv-ac-ceiling` | He fell asleep with the TV, the air conditioner and the ceiling light on: settle the room for the night | lying, asleep |
| `breakfast-table-cabinet` | Bring the breakfast tray from the low cabinet to him on the overbed table | half reclined |
| `call-button-blocked` | The call button fell to the floor and the overbed table is in the way | lying |
| `fetch-cup-right-hand` | Open the lidded cup, set it at his right hand, then pour water from the vacuum flask | half reclined |
| `find-glasses-empty-case` | Find his glasses; the case in the drawer is empty | in the armchair |
| `forehead-temperature-fever` | Take his forehead temperature, report it, call the nurse and bring water | half reclined |
| `morning-curtain-bed-glasses` | Curtains half open, head of the bed up, glasses within reach | lying |
| `night-oxygen-heater` | Check the oxygen concentrator and move the fan heater away | half reclined |
| `spilled-tea-kettle` | Mop up the spilled tea, boil water and make a fresh mug | in the armchair |
| `tidy-bedside-replace-tissues` | Tidy the bedside table and put out a new box of tissues | half reclined |
| `walk-to-window-folded-walker` | Clear his way, unfold and latch the walker, park it in front of him | on the edge of the bed |
| `wheelchair-out-the-door` | Push him in his wheelchair out of the room | in the wheelchair |

An episode ends when the model calls `done`; it is graded then. S01 is a public development set: the task files, including the
graders, are in `benchmark/s01/tasks/`. [docs/tasks.md](docs/tasks.md) describes their format and lists the devices in the room.

## Install

Linux, Python 3.13, and for images an NVIDIA GPU.

```
python3.13 -m venv .venv && .venv/bin/pip install -e ".[render]"
.venv/bin/python roboaide/harness/run_code/env.py build      # the environment a model's own code runs in (needs uv; about 6 GB)
.venv/bin/python -m roboaide.harness fetch                   # robot models from their sources; checks all of the above
```

Python 3.12 and 3.14 also work for everything except the image renderer: Blender's Python module (`bpy`) is published for 3.13
only, so on another version put it in a second environment (`python3.13 -m venv .venv-bpy && .venv-bpy/bin/pip install bpy==5.3.0 numpy`),
which is then used for rendering.

`fetch` downloads the four robot models (MuJoCo Menagerie) and the G1 walking controller (NVIDIA GR00T Whole-Body Control)
unchanged from their own repositories and verifies every file. The asset pack (objects, textures, the resident) is a separate
download; [docs/assets.md](docs/assets.md) says where to get it and what it contains. A model may write and run Python during an
episode (`run_code`); that code runs in a sandbox with its own read-only environment, built once per machine under `/var/tmp` from
the lock file in `roboaide/harness/run_code/`.

## Run

```
.venv/bin/python -m roboaide.harness validate --deep benchmark/s01/tasks        # every task builds and its grader evaluates
.venv/bin/python -m roboaide.harness run batch.yaml --dry-run                   # check a batch and the model tools
.venv/bin/python -m roboaide.harness run batch.yaml                             # run it, or continue it
```

`batch.yaml` is a commented example. [docs/running.md](docs/running.md) covers the budget (24 hours per episode, counted in
simulated time plus the model's own time), what is written to disk, and how an interrupted run goes on.

## Tests

```
.venv/bin/python tests/run.py --s01          # every test and every task built: about 20 minutes on 24 cores, about 3 hours on one
.venv/bin/python tests/run.py render         # one camera image through Blender (needs the GPU)
```

[docs/testing.md](docs/testing.md) lists what is tested and how the environment was examined before release;
[docs/physics.md](docs/physics.md) gives the physics settings, what the step function adds to the engine, and what the simulation
does not do well.

## Licence

The code is under the MIT License (`LICENSE`); the benchmark data (tasks, scene data and the assets made for this project) is
under CC BY 4.0 (`NOTICE`). Third-party material is listed in `NOTICE`; robot models and controller weights keep the licences of their sources
(`roboaide/robots/sources.json`).
