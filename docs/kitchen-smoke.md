# Load and step the furnished kitchen

For a short test **without** downloading the scene pack, use the [empty shell](shell-smoke.md). For the real room contents, first [prepare the matching data82 assets](assets.md) in `assets/` at the root of this checkout. The pack includes noncommercial material; retain its credits. A standalone catalog or the older scene release does not contain this room.

From the checkout root, on Linux x86-64 with Python 3.13:

```bash
python3.13 -m venv .venv-kitchen
. .venv-kitchen/bin/activate
python -m pip install --index-url https://pypi.org/simple --only-binary=:all: -c requirements-lock.txt -r requirements-kitchen.txt
python -m pip check
MUJOCO_GL=disable OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -IB tools/smoke_kitchen.py
```

The check verifies the installed pack, loads the S02 layout and collision meshes, compiles the room with RoboAide’s physics code, applies the published resting poses and advances ten 1 ms MuJoCo steps. The opening name `empty` means **no resident**, not a room without furniture. The dining table and the loose spoon are physical bodies in the compiled scene. No synthetic sphere is added.

Expect a JSON report with physical body and mesh counts, the number of starting poses used or skipped, contact counts and displacement of the spoon. These are short initialization diagnostics, not a stability test. No robot, viewer, renderer or agent is started. The script does not carry out a task or certify a score.

On the reference Linux build with MuJoCo 4.1.0, the room had 414 placed instances of 294 distinct assets, 627 bodies, 8,259 geometries, 5,175 meshes and 529 joints. The check used 461 saved entries, skipped none as stale, and observed 2,441–2,563 contacts per step and no solver warnings. Count ranges describe that run, not a required numerical result on every machine. A contact is not necessarily a collision problem: many objects are resting on other surfaces.
