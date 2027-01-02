# Load and step the furnished kitchen

For a short test **without** downloading the scene pack, use the [empty shell](shell-smoke.md). For the real room contents, first [prepare the pinned assets](assets.md) in `assets/` at the root of this checkout. The pack includes noncommercial material; retain its credits. A standalone catalog or the older scene release does not contain this room.

From the checkout root, on Linux x86-64 with Python 3.13:

```bash
python3.13 -m venv .venv-kitchen
. .venv-kitchen/bin/activate
python -m pip install --index-url https://pypi.org/simple --only-binary=:all: -c tools/requirements/lock.txt -r tools/requirements/kitchen.txt
python -m pip check
MUJOCO_GL=disable OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -IB tools/smoke_kitchen.py
```

The check verifies the installed pack, loads the S02 layout and collision meshes, compiles the room with RoboCare’s physics code, applies the published resting poses and advances ten 1 ms MuJoCo steps. The opening name `empty` means **no resident**, not a room without furniture. The dining table and the loose spoon are physical bodies in the compiled scene. No synthetic sphere is added.

Expect a JSON report with physical body and mesh counts, the number of starting poses used or skipped, contact counts and displacement of the spoon. These are short initialization diagnostics, not a stability test. No robot, viewer, renderer or agent is started. The script does not carry out a task or certify a score.

Look for `"result": "PASS"`, `"steps": 10`, `"simulated_s": 0.01` and zero warnings. With the matching scene pack, `stale_entries` should be zero. The contact count includes objects resting on other surfaces.
