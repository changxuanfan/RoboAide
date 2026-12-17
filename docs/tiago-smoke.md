# Turn TIAGo Dual’s head in the kitchen

Send a joint command to the simulated robot and read the joint angle back. This CPU test uses the furnished S02 kitchen, the native TIAGo Dual driver and MuJoCo. There is no resident, viewer, model call or task score.

First [build the data82 scene pack](assets.md#build-from-public-downloads) in `assets/` at the checkout root. The pack includes noncommercial material. If you already have the pack for the [kitchen check](kitchen-smoke.md), reuse it.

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

Next, [start D02-01 with a seated resident](tiago-task.md) to check the assigned robot and the task opening without a policy.

**Moving to a full installation?** The small download creates `third_party/mujoco_menagerie/pal_tiago_dual/`, not a Git checkout. Use a separate checkout for the [full simulator setup](running.md#before-simulating-a-room) or move this partial `third_party/mujoco_menagerie/` directory aside first. Do not move an existing full installation. The full `fetch --check` expects additional robots and a code environment; it is not the check for this example.


## See the kitchen through TIAGo’s head camera

Optional: from the same checkout with `.venv-tiago` active, install the Blender module for Linux x86-64 (glibc 2.28 or later). Use the verified pack and robot files above, not third-party scene files. Rendering needs extra memory and temporary space for Blender’s scene and material libraries.

```bash
python -m pip install --index-url https://pypi.org/simple --only-binary=:all: -c requirements-lock.txt bpy trimesh
python -m pip check
PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES='' MUJOCO_GL=disable OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -IB tools/tiago_image.py
```

Open `out/tiago-head.jpg`. Move it aside before repeating the check. The image should show wooden cabinets, the worktop under the window and the trolley. This is a material render from the head link, not a collision preview. The camera keeps its 4:3 proportions (854 × 640 after rounding); the observation preset uses six samples, denoising and JPEG quality 85. `render_s` includes the cold start of the renderer. Check `unresolved` for visual targets the renderer could not match.

The example explicitly selects CPU Cycles for this one unoccupied kitchen. It does not change the default image backend, run a task or measure video performance.
