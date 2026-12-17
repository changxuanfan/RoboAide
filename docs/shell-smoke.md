# Step the unfurnished S02 kitchen in MuJoCo

This is a CPU physics check. It reads the published [home geometry](../benchmark/home/data/home.json) and [kitchen finishes](../benchmark/s02/data/shell.json) and builds the S02 structural layer with the repository's own wall, floor and ceiling generators. Door and window openings are cut out, with no fixtures. The engine then drops a **test sphere** onto the kitchen floor. The sphere is a diagnostic, not a task object.

Run in a fresh checkout on Linux x86-64 with CPython 3.13. Installation downloads binary wheels from PyPI. The simulation itself needs no network, GPU, Blender, model account or scene archive. A viewer is not started. The lock file here is a **constraint** (`-c`), not a request to install the full runtime.

```bash
python3.13 -m venv .venv-shell
. .venv-shell/bin/activate
python -m pip install --index-url https://pypi.org/simple --only-binary=:all: -c requirements-lock.txt -r requirements-shell.txt
python -m pip check
MUJOCO_GL=disable OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -IB tools/smoke_s02.py
```

The program uses `roboaide.physics.model.build` and advances 1,000 native `mj_step` calls at 1 ms each. It checks free fall before contact, the two actual contacting shapes, penetration, support, settling, finite state, elapsed simulation time and solver warnings. The expected JSON reports `result: PASS`, the 5 × 4 × 2.7 metre shell and a sphere centre about 0.03 m above the floor. A nonzero exit is a failure. The sphere has a radius of 0.03 m and starts at 0.35 m, so first contact should occur around 0.255 s.

## What comes next

With the matching scene pack, [step the furnished kitchen](kitchen-smoke.md) to check the layout, resting poses and contacts over ten 1 ms steps. This check uses no robot or resident.

This is not a furnished kitchen, a render, a robot action, or a score. To inspect the request for the loose spoon in this same room and run its written grader examples, use the [development checks](install.md#check-the-development-grader). Do not interpret those examples as simulated trials.

A full D02-10 initialization additionally needs the exact compatible scene pack, object and resident data, G1 vendor inputs, and the full runtime. The historical 0.3.0 pack is not a substitute. The later integration check is `python -m roboaide.harness validate --deep benchmark/s02/tasks/d02-10` **only after** the corresponding [scene prerequisites](assets.md) have been met. It builds an episode and checks its predicates once; it does not perform or score a policy rollout. Do not run that command as part of this shell check.
