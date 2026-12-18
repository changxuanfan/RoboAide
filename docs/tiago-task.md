# Start D02-01 with a resident and TIAGo Dual

In this [kitchen request](../benchmark/s02/tasks/d02-01/public.yaml), the resident wants to see the net weight of a lemon. The steel bowl is on the scale and a tangerine lies nearby. This check reconstructs the opening, including the seated resident and the assigned robot. **The robot does not weigh the lemon.**

Run the [TIAGo Dual motion check](tiago-smoke.md) first. Keep that checkout, its verified data82 assets, the 20 pinned robot files and the Python 3.13 environment. This adds Anny, the CPU build of PyTorch and their dependencies. The PyTorch wheel is for CPython 3.13 on Linux x86-64 (glibc 2.28 or newer). Anny builds a local cache from its bundled geometry on first use; leave at least 1 GiB for that cache in addition to the packages. Do not point it at an untrusted cache.

```bash
. .venv-tiago/bin/activate
python -m pip install --index-url https://pypi.org/simple --only-binary=:all: -c requirements-lock.txt -r requirements-tiago-task.txt
python -m pip check
python -IB tools/fetch_tiago.py --check
export PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1 TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
export MUJOCO_GL=disable CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -IB tools/smoke_d02_01.py
```

The simulation runs offline. It loads the published task and its single start, verifies the robot and asset files, builds the same backend as the harness and checks the fitted contact shapes. After the task’s 720 settling steps, it reads both grippers and the joints through the robot tool, advances the backend ten more 1 ms steps and reads the robot again. No renderer, policy, model login or G1 walking weights are required.

Look for `"result": "PASS"`, `"force_channel": true`, `"distance_guard": true` and `"warnings": 0`. On the reference build, there were 632 fitted contact shapes, 21 reported robot joints, two grippers and 922 saved poses with no stale entries. Contact counts in this report are live MuJoCo rows for the entire room, not robot–person touches. Both service flags should still be false. This tests the opening, not visual observation, navigation, a human handoff, task success or safety throughout an episode.

## See the kitchen through the head camera

After the setup above, try two `look` calls on the public [D02-06](../benchmark/s02/tasks/d02-06/public.yaml) opening. This optional CPU example needs Linux Mesa EGL with llvmpipe and the GLVND vendor file `/usr/share/glvnd/egl_vendor.d/50_mesa.json`. It selects the software device for this process only. No display, model account or Blender installation is required.

```bash
python -IB tools/look_d02_06.py kitchen-view
```

Open `kitchen-view/before.jpg` and `after.jpg`. TIAGo turns its head by 0.05 radians between the two views. Check `diagnostic.json` for the measured angles, renderer and image size. Choose a new directory on each run. This example checks the camera and head movement only.

**These are collision shapes, not surface materials.** Plain MuJoCo can show little more than the room shell because it hides the collision group used by the furniture. The diagnostic colors those shapes by body. Do not use the colors to judge materials, water levels or reflections.

This example explicitly selects `mujoco_proxy` and software EGL for D02-06. The proxy is available in S02, S06 and HOME. For the [default material view](running.md#choose-a-camera-view) in a new online TIAGo run, install the Blender dependencies instead.

## Record a short motion

Use the [local script example](offline.md) to turn the head and save an episode. Follow the [video guide](motion-preview.md) to inspect it from a second angle. Older runs require their original source and environment.
