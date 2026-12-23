# Turn TIAGo Dual’s head in the kitchen

Send a joint command to the simulated robot and read the joint angle back. This CPU test uses the furnished S02 kitchen, the native TIAGo Dual driver and MuJoCo. There is no resident, viewer, model call or task score.

First [build the pinned scene pack](assets.md#build-from-public-downloads) in `assets/` at the checkout root. The pack includes noncommercial material. If you already have the pack for the [kitchen check](kitchen-smoke.md), reuse it.

From the same checkout root on Linux x86-64 with CPython 3.13:

```bash
python3.13 -m venv .venv-tiago
. .venv-tiago/bin/activate
python -m pip install --index-url https://pypi.org/simple --only-binary=:all: -c requirements-lock.txt -r requirements-tiago.txt
python -m pip check
python -IB tools/fetch_tiago.py
MUJOCO_GL=disable OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -IB tools/smoke_tiago.py
```

The download is about 6.9 MB: 17 meshes, two XML files and the [PAL Robotics license](../LICENSES/pal_tiago_dual.txt) from MuJoCo Menagerie. The downloader checks each file against the [pinned commit and SHA-256 hashes](../roboaide/robots/sources.json). It does not download other robots or controller weights. Rerun it to resume missing files; it will not replace a mismatched file. For an offline check, add `--check` to the download command. The simulation itself runs offline.

Look for `"result": "PASS"` in the JSON. The test reads both grippers and the joint state, requests a head pan to 0.06 radians over 0.30 simulated seconds, then checks the measured angle, time, contacts and solver warnings. On MuJoCo 4.1.0 the joint moved from 0 to 0.060021 radians in 320 one-millisecond steps, including settling. A pass checks this one motion, not navigation or manipulation.

Next, [start S02-02 with a seated resident](tiago-task.md) to check the assigned robot and the task opening without a policy.

**Moving to a full installation?** The small download creates `third_party/mujoco_menagerie/pal_tiago_dual/`, not a Git checkout. Use a separate checkout for the [full simulator setup](running.md#before-simulating-a-room) or move this partial `third_party/mujoco_menagerie/` directory aside first. Do not move an existing full installation. The full `fetch --check` expects additional robots and a code environment; it is not the check for this example.


## See the kitchen through TIAGo’s head camera

For the fully furnished view, use a [full installation](install.md) with [Unreal](lumen.md) and run `.venv/bin/python tools/verify_views.py s02-02 out/kitchen-angles`. This renders twelve angles without a model call. Use the separate [diagnostic proxy](tiago-task.md) for a CPU-only collision preview.
