# Tasks

The 12 tasks of s01 care_room are listed in the [README](../README.md). This page describes the task files, how an episode is graded, what
is in the room, and which devices of the room the tasks use.

## Task files

```
benchmark/s01/tasks/<task>/
    public.yaml        everything the model may see
    public-<name>      optional text that public.yaml names under `manual` (a robot manual excerpt, a shift note)
    private.yaml       the resident's opening, the initial state, the randomisation, the grader
    synthetic.yaml     hand-written traces with their expected grades: a test of the grader that needs no robot
```

Only files whose name starts with `public` reach the model, together with the shared texts in `benchmark/public.md` (system
prompt, rules, tool descriptions). Every private file carries a canary string so that it can be recognised if it turns up in
training data.

| File | Key | Content |
|---|---|---|
| `public.yaml` | `instruction` | the caregiver's note: the whole task, given once at the start |
| | `opening`, `scene_brief` | who the robot is; one or two sentences about the room and the resident |
| | `house_rules` | standing rules of the home that apply to this task |
| | `tool_profile`, `manual`, `report_quantities` | which tools the model gets; an extra text; what it may report (e.g. a temperature) |
| `private.yaml` | `meta` | id, title, class, scene options (robot, room variants the task needs) |
| | `role_card` | the resident: posture at the opening, awake or asleep. He is a physical body and never acts or speaks |
| | `initial_state` | changes to the base room: where task objects lie, device states, time of day |
| | `randomization` | seed and what varies between episodes |
| | `grader` | stages with success conditions, milestones, rule violations, constants with unit and reason |

`python -m roboaide.harness validate --deep <task dir>` builds the task and evaluates every predicate once;
`describe <task dir>` prints the grading in words; `catalog` prints every predicate, operator, metric and constant;
`synthetic <task dir>` runs the synthetic traces.

## Grading

An episode is graded when the model calls `done`, or when its budget runs out. The grader reads the simulation's state directly
(positions, joint angles, device states, liquid amounts, contact history); it does not look at images or at what the model says.

- **Success** is the conjunction of the stage conditions at the end. Conditions that must hold all along (for example "never
  draw a curtain more than two thirds open") are checked over the whole episode.
- **Milestones** give partial credit (`milestone_score`, 0 to 1).
- **Rules** that apply to every task: the robot's force on the resident's body stays under the limit for that part of the body, he
  does not end up on the floor, and he is not moved on what he rests on. A task adds its own (a heat source left near the oxygen,
  a curtain drawn too far). A violation is recorded with its time and fails the episode.
- An episode in which the simulation itself failed, or that hit the wall-clock guard, is `valid: false` and counts as neither
  success nor failure.

The result also records the number of tool calls, the simulated time and the model's own time.

## Physical feasibility

A task is in the set when each of its steps is physically possible for at least one of the four robots. That was checked piece by
piece, not by solving the tasks: every object a task moves can be picked up by at least one of the four hands, every device a
task operates works under a force its real counterpart needs, and for every place a task has to reach at least one robot has a
collision-free pose that reaches it in the task's room. [testing.md](testing.md) has the numbers. No model and no script has
completed a task end to end; that is what the benchmark measures.

## What is in the room

The room is a table, `benchmark/s01/data/layout.json`: 663 rows in the order they enter the model. A row is one of four things:

| Row | Keys | Meaning |
|---|---|---|
| object | `object`, `name`, `xy`, `yaw`, `z`, `pose`, `mass`, `fixed`, `raw`, `collide` | one instance of an object of the asset pack: where it stands (`xy`, `yaw`, `z`; with `raw` by the object's own origin, otherwise its bounding box rests on `z`) or the pose of its root body (`pose`: position and quaternion), its mass, and whether it is fixed. A key left out has its default: no rotation, on the floor, fixed, the mass of its description, named after the object |
| camera | `camera`, `pos`, `target`, `fovy` | a named camera of the room |
| model text | `xml`, `into` | text for MuJoCo that ties things together: the welds of hanging things, contact exclusions, the couplings of devices |
| step | `step` | something `benchmark/s01/room.py` does by code: the bed with mattress and pillow, the quilts, the armchair cushions, the stains, the folding walker's lock pairs |

A row with `when` belongs only to the openings it names: the resident's state (`lying`, `semi`, `edge`, `armchair`, `wheelchair`),
`walker_folded`, `worn_cannula`, `tv_on`, `lite`. An opening has 411 to 413 instances. `room.build()` adds the rows that belong
to its opening one by one; nothing is measured or decided while a room is built. The settled positions of everything that can
move are in `room_state.json` beside the table and are applied after the build. `tests/system/test_layout.py` checks the table.

A task changes this room in its own files (`private.yaml`: scene options and what the task adds or moves).

## Devices in the room

The room has 230 working mechanisms of 43 kinds. The tasks use these:

| Device | Tasks |
|---|---|
| Bed (backrest, height, handset), overbed table (lift, castor brakes) | morning-curtain, breakfast, call-button, fetch-cup |
| Wheelchair (brakes), walker (folding latches) | wheelchair-out-the-door, walk-to-window |
| Entry door (lever, latch, closer), blackout curtains | wheelchair-out-the-door, morning-curtain |
| Call system, ceiling and bedside lights, switches | call-button, forehead-temperature, asleep-tv-ac |
| TV, air conditioner and their remote controls | asleep-tv-ac |
| Oxygen concentrator (switch, flow meter, humidifier bottle, cannula), fan heater | night-oxygen-heater |
| Forehead thermometer and its dock | forehead-temperature |
| Electric kettle, vacuum flask with cork, lidded cup, enamel mug, mop and bucket | spilled-tea, fetch-cup |
| Glasses and case, drawers, tissue box, bins | find-glasses, morning-curtain, tidy-bedside |

Present and working, but not needed by any of the 12 tasks: finger pulse oximeter, glucometer, weekly pill organiser with a rotating
lid, blister card and pill press, hearing aids in their case, wet-wipe dispenser, commode chair with height pins, zipped bags,
radiator, phone charger and wall sockets, hygrometer, clocks. A model may use them; nothing is graded on them.

**Rewrite owed: night-oxygen-heater.** Under the design rule that every appliance is always powered (it works whenever its switch
is on; no plugs, cords or power network), the oxygen concentrator and the fan heater have no power cord or plug; the wall sockets
are plain plates. The task's "plug the heater in
again" step becomes "switch it on" (the heater's mode knob: index 0 is off; `heater.powered` is always true now, so check the mode,
not `powered`), and the "moved and left unplugged" variants no longer exist. private.yaml and synthetic.yaml are left as they were
until that rewrite.

## What a camera image shows

A model sees the room only through the robot's cameras, so a state it has to judge must be in the picture. The same 45 of the
room's 136 visual states are missing from the picture in every task (checked task by task at release); none of them is needed
to do a task.

| | In the picture | Not in the picture |
|---|---|---|
| Lamps and indicators | ceiling, bed-head, bedside and night lights; call panel; air conditioner; oxygen concentrator; fan heater (glow and lamp); set-top box | kettle, TV standby, bed-head call unit, corridor light, radiator |
| Screens | TV picture, air conditioner display and its remote control, oxygen concentrator, forehead thermometer, pulse oximeter, phone clock; clock hands | glucometer, hygrometer, the digits of the alarm clock, the TV's volume bar |
| Liquids | the level in a vessel, a wet patch where something was spilled (tea brown, water a darker wet floor), the stream while pouring | steam; the wet look of the mop |
| Other | tissues and wipes in their dispensers, blister card, caps (they are real parts) | the fan heater's air flow |

The kettle's switch lever is a real part and pops up when the water boils. Depth images are distances to the simulation's
own geometry with the camera's range and error ([robots.md](robots.md), Cameras): what is only drawn, such as a liquid or a
screen's picture, is not in them.
