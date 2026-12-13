# Changelog

## 0.3.0

- Sleep-safe contacts: every observation, grade and sensor reads contacts through `roboaide.physics.contacts`, which keeps the
  contacts and forces of a sleeping object from the step it fell asleep (MuJoCo drops them from its contact table). Before, an object
  that fell asleep on a table read as unsupported. A test forbids reading the engine's contact table anywhere else.
- `clear-breakfast` now runs with sleeping on, like every other task (about 9x faster per step). Its trajectories change once; the
  change ships with the next asset version.

- The physics time step is 1 ms instead of 2 ms, with the same contact parameters. Against a 0.25 ms reference, 2 ms erred
  2-13x more at impacts: peak penetration of 1-1.5 m drops onto the floor (5.7-7.0 mm against 2.3-2.6 mm), a person sitting or
  falling hard (2.3 against 0.2 mm), and light items dropped onto cloth, which bounced off it at 2 ms (rest position off by
  96-156 mm against 3-5 mm). Resting, sliding, grasping and walking agreed at both step sizes, and no step size tunnelled. A
  simulated second costs about twice the CPU time. The settled poses and trajectories change; they ship with the next asset
  version. The numbers are in `docs/physics.md`.
- Behaviours and fields run on a cadence in simulated seconds (`every_s`, 0 for every step) instead of a step count (`every`), so
  the 1 ms step does not run them twice as often: a binding row's `every` key is refused with a message naming `every_s`. The
  step counts at 2 ms are unchanged.
- MuJoCo 4.1.0 instead of 4.0.1. MuJoCo 4.1 drops the per-geom `solmix` weights, so two touching geoms combine their contact
  parameters by one global rule (`solmix="series"`, friction the larger coefficient, `fricmix="max"`).
- A sleeping body is woken whenever its pose or velocity is written and stepping goes on: an object placed or released by a
  harness tool, a behaviour that stops holding a joint, a robot placed at its start, the initial settle. Before, a body released
  at rest could stay asleep in mid-air.
- New dependency `numba>=0.68` for the per-step checks; they are compiled at first use and nothing is cached on disk.
- The resident's skin is deformed with torch instead of Warp.
- Episodes use at most `min(32, usable cores - max(2, 10 %))` CPU cores by default; `run BATCH.yaml --cores N` or the
  environment variable `ROBOAIDE_CORES` sets the number (clamped to the usable cores).
- `pytest -m quick` runs the quick tier: every test under 20 s and a typical case or two of the heavy ones, about 5 % of the
  default run's CPU time.
- At the 1 ms step, passive joints get their armature by rule and by joint role; the limit stops of light parts scale with their
  mass; light-link chains and the feeder's pellets (0.055 g) stay stable.
- Feedback gains on joints are capped by the joint's live inertia at the sample rate, so a light part does not oscillate.
- Names are looked up strictly: a geom, body, joint or opening that is not in the model is an error that suggests similar
  names, never a silent fallback (the old person's body no longer falls back to S01's openings).
- Logs, reports and errors show a scene as its id and short name from `benchmark/scenes.yaml`, such as "s03 living_foyer".
- The safety monitor, attribution and tool-layer checks run on cadences in simulated seconds, like behaviours.
- The render process is warmed up while the opening is set up; views are rendered in one pass, with one liquid mesh per material.
- One start rule for every default and named robot place; s03 living_foyer's default robot start moves to the nearest clear pose.
- The model tool finds its session files when the run folder is reached through a symbolic link.
- `clearance.resolve` is renamed `clearance.pose_option`.

- Joint roles: every hand-operated hinge and slide names its role in its object.json; the role's force band and kind (hold,
  return, fall) set its friction or return spring by a continuous rule (`materials.fit_band`, `docs/physics.md`). There are no
  name-keyed tables or role aliases any more, and a test fails on a non-generic joint without a role. Interior doors open with at
  most 22.2 N at the handle (ADA 404.2.9), wheel brakes snap over centre, knobs and caps carry the fingers' armature.
- Asset pack 0.3.0 (functional fixes, `CHANGES-0.3.0.md` in the pack): explicit roles, parts that were authored into each other at
  rest moved apart or excluded, a few joint parameters. A test fails when an asset at rest has an internal contact deeper than 1 mm
  or above 200 N.
- The S06 crib reads a catch or base pin as engaged while it is pressed back by less than half its travel (its joint range), not
  by a fixed 3 mm.
- A behaviour that sets a joint's spring or detent also sets its dry friction (`StopDetent`, `BistableRocker`), so a role's
  band friction is not added on top of the detent; the warmer and humidifier dials use the knob band's detent torque.
- S03 foyer: the beanie and the belt that lay on the entry bench sit on the shoe cabinet, so the bench has room for the tote bag
  and the umbrella of `pack-for-going-out`.
- Role rules: a joint that its own spring brings back is a return part (a clothespin jaw, a reacher trigger, a jug flap); a fall
  part's friction stays under half its largest gravity torque, so it falls back; a return spring is preloaded past its rest end by
  BAND_MARGIN x (friction + the load towards the travel) / k, so it neither stops short of its rest nor sags (it replaces the
  stapler's own spring references); a fold joint is worked with the object's other folds stowed; the trailing leaves of a folding
  door are linkage.
- Asset lints (`tests/system/test_asset_lints.py`): each multi-body asset is checked for parts authored into each other, range
  ends past the contact stop, open catches in another part's sweep, rest drift and spring return. A push-to-turn knob is swept
  pushed in, a door pulled by its closer rests at the end it is pulled to, and a limit margin counts as rest.
- The mop's strands collide (capsules), so they spread over the floor; the handbags' zip is a `Zipper` row only (the `ZipRail` row
  named a type that never existed).

## 0.2.0

- Six scenes instead of one: the care room (S01) is joined by the kitchen and dining room, the living room and foyer, the
  accessible bathroom, the child's room and the nursery, with 20 tasks in all (`benchmark/scenes.yaml`). The rooms also build
  together as one home with its shell and garden.
- More people: besides the S01 resident, a mother, a child and a baby, with published openings (poses) per scene.
- Asset pack 0.2.0: one folder per object (`object.json`, `collision.npz`, its looks), released as five checked shards
  (objects, library, prints, resident, wear) on Hugging Face. `python -m roboaide.harness fetch` downloads, checks and unpacks
  them; `assets/manifest.json` gives the SPDX licence and attribution of every file.
- Camera images are rendered from per-shard Blender libraries that are built once per machine and reused.
- Tests run under pytest (`tests/unit`, `tests/scenes`, `tests/system`, `tests/stress`).
- `NOTICE` gives the licence of every part (code MIT; data CC0-1.0, CC-BY-4.0 and some CC-BY-NC-4.0).
- A contributing guide (`.github/CONTRIBUTING.md`).

## 0.1.0

Initial release: S01, a care room with 12 tasks and four robots.
