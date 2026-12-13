# Testing

Three levels. The first two are in this repository; the third is how the environment was examined before release, with tools that
are not part of it. Its results are stated here so that a reader can judge the environment and repeat what matters.

## 1. The test suite

```
pip install -e ".[dev]"
pytest -n 16                      # everything but the render and stress tests, 16 at a time (about 10 minutes)
pytest -m quick -n 16             # while developing: every short test and a typical case of each heavy family (about 1.5 minutes)
pytest -m "unit or system"        # nothing that builds a whole scene
pytest tests/unit/harness         # one folder
pytest -m render                  # the render tests (Blender's bpy module and a GPU)
```

No test needs a model. Most test files are scripts that print PASS and FAIL lines; pytest runs each one as its own process
(`tests/conftest.py`), once per argument list where a script covers one task, robot or part at a time, and reports the FAIL lines
when it fails. Under `-n`, tests that share a folder or a port (the harness tests, the system tests, one robot's tests) stay in
one process. Every test writes only under the system's temporary folder. Known failures are listed in `tests/conftest.py` with
their reason and reported as xfail. The quick tier is the tests under 20 s plus a sample of the heavier ones (`HEAVY` and
`QUICK_SAMPLE` in `tests/conftest.py`), about 4% of the CPU time of the default run; run the default run before a release.

| Folder | Marker | What it checks |
|---|---|---|
| `tests/system` | `system` | the engine imports nothing from the scene, nothing private reaches the model, the public tree holds only what it may (English, no machine paths), the asset pack is complete and every object named by its catalogue row, a clean checkout reads only the repository and the assets |
| `tests/unit/harness` | `unit` | task files and grader, budget and clock, run records, replay, exact resume, isolation, the model-tool route with a stand-in for Claude Code and Codex, hostile tool calls, batches, the connection check before a batch (toy scene, `tests/scenes/toy`) |
| `tests/unit/behaviors` | `unit` | every kind of device (latches, switches, brakes, liquid, heat, power, displays); what a device's write wakes among sleeping bodies; every binding of s01 care_room in the whole room |
| `tests/unit/physics` | `unit` | gyroscopic correction, the monitor, a wheelchair pushed through the room, the room at rest as in an episode in each of the resident's five postures |
| `tests/unit/resident` | `unit` | body mass and proportions, joint ranges, passive dynamics, collision shapes against the skin; nothing sunk in or moving at any task's opening |
| `tests/unit/robots` | `unit` | each robot's model, payload, gripper force, interface against its specification; every camera; every command of every robot in the whole room, hostile arguments, kill and resume |
| `tests/unit/render` | `render` | camera images through Blender, the render options, the shard cache (needs a GPU; not in the default run) |
| `tests/scenes/<scene>` | `scene` | one scene of the benchmark (`benchmark/scenes.yaml`): its devices and openings; for s01 care_room each task built with every predicate evaluated once, and each task's hand-written traces through its grader |
| `tests/stress` | `stress` | the brute-force drop tests below (long; not in the default run) |

`python -m roboaide.harness validate --deep benchmark/s01/tasks` builds each task and evaluates every predicate;
`synthetic benchmark/s01/tasks` runs each task's hand-written traces through its grader.

Two brute-force tests look for what would end or spoil an episode: a numerical failure, an engine warning, a speed above 30 m/s,
a thing going through what it lands on, a thing left sunk into another. They are not part of the default run; run them after a
change to the physics, to an object or to the furniture (`python tests/stress/objects.py -j N`, `python tests/stress/room.py -j N`).
Both exit non-zero on a finding.

| Test | What | Time (24 cores) |
|---|---|---|
| `tests/stress/objects.py` | every kind of movable object alone, with the room's settings and step function: at rest, dropped from 0.5, 1 and 1.5 m in up to four orientations, dropped from 0.5 m corner and edge first onto a free 12 mm board (a measurement of how deep it sinks), on a copy of itself, pressed with 20 N, hit by 1 kg at 0.5 m/s, squeezed between two finger pads and lifted | 4 minutes |
| `tests/stress/room.py` | in the room as an episode builds it, drawers pulled open: every kind of movable object that nothing ties to another released, tilted, 0.5, 1 and 1.5 m above every support a ray from above reaches (table tops, shelves, drawer bottoms, seats, footplates). Up to 1 m nothing may pass or stay inside a support; what does from 1.5 m is listed | 12 minutes |

## 2. Checks worth repeating after a change to the physics

- **Determinism.** The same scripted episode in separate processes, and with 1 and 4 threads, gives the same state hash after
  every call. A resumed episode is bit-identical to the uninterrupted one (four robots, all 12 tasks).
- **Openings at rest.** Each task's opening and each of the resident's five postures, left alone for 10 s after the start: nothing
  moves more than 5 mm or tilts more than 20 degrees.
- **All tasks with all robots.** All 48 combinations start, give a camera image, move the base and finish.

## 3. How the environment was examined

What was measured, on the whole room unless stated, and the result at release. Thresholds are this project's choices: the
literature on simulators (comparisons of engines, analyses of contact models) says which quantities matter - energy, penetration,
behaviour as the step shrinks, stacking and grasp stability - but gives no pass marks.

| Examination | Scale | Result |
|---|---|---|
| Each kind of object alone, brute force (`tests/stress/objects.py`) | 256 kinds, 4,193 cases | no numerical failure, no engine warning, top speed 9.9 m/s, at most 0.7 J gained in a step; 184 of 188 kinds held when squeezed and lifted (the other four are shapes two flat pads do not hold); the wheelchair's cushion stays with a corner in the free 12 mm board (see [physics](physics.md)) |
| Each kind of object dropped on each support of the room (`tests/stress/room.py`) | 173 kinds, 20 supports, 8,961 drops from 0.5, 1 and 1.5 m | nothing passes or stays inside a support from 0.5 or 1 m; from 1.5 m a spool of thread does in two places ([physics.md](physics.md)). Before it, six kinds passed supports from 1 m or less: four were taken out of the room (seed shells, an emery board, a shirt button, a bar of chocolate), and the desk's drawer bottoms and the tops of the bedside table and the shoe bench were made thicker underneath |
| Each kind of object alone: dropped, pushed, stacked, hit by a fast ball, thrown at a thin shelf | 326 kinds, about 6,500 cases | 246 kinds without a finding; the rest listed by severity, see [physics.md](physics.md) |
| Every movable joint over its full travel; every device operated as its real counterpart; furniture moved with its load | 428 joints, 230 devices | operating forces within the real ranges; findings in physics.md |
| Grasping every movable object with the four robots' hands, free-floating | 4 hands | every object a task moves is held by at least one hand |
| Hands striking, pressing and sweeping objects | 4 hands, speeds to 1.5 m/s | no divergence; pass-through of thin parts listed |
| The resident as a passive body: things dropped on him, hands pressing and pinching, collapse, support by bed and seats | 5 postures | no divergence; joint ranges hold |
| The room tilted 10 degrees in four directions | 5 postures, 20 runs | no divergence, no engine warning; largest energy gained in one step 1.2 J |
| A 60 kg box driven through the room at random with 200 N for two minutes | 10 runs | no divergence, no engine warning, nothing through walls or floor; largest energy gained in one step 0.7 J |
| Every limited joint (doors, drawers, lids, levers, buttons) slammed against both stops three times: at most 60 N or 10 N·m, at most 50 g on the part, no drive above 1.5 m/s or 20 rad/s | 601 joints | 597 without a finding; one numerical failure (the desk door closing faster than 14 rad/s); two light lids wedge past their stop for some seconds; see physics.md |
| An episode killed while the robot holds a cup, and resumed | stand-in robot, whole room, 2 kill points | state hash after every call and the grade equal to the uninterrupted episode |
| Hostile tool arguments (wrong types, NaN, infinity, huge values, unknown commands) | 4 robots, about 6,500 calls | every call refused or answered; none ends the simulation |
| Reach: each place a task must reach, by each robot | 12 tasks | every task has at least one robot that reaches all of its places; the forehead-thermometer task only one (its dock is on a shelf 1.70 m high) |
| The room left alone, set up as in an episode | 3 postures in bed, 2 minutes | after 20 s one of 413 kinematic trees is awake; the resident and his pillow do not move |

**Sleeping matters for long episodes.** An episode lets resting things fall asleep, including furniture that is only held in place
by a position hold (the bed, the overbed table). With that, a room left alone is still. With the bed kept awake (as some
examination tools do), everything in contact with it creeps: an egg on a tray 0.2 mm per minute, the half-reclined resident's head
0.7 mm per minute. The same creep happens in an episode for as long as a robot is touching that group.
