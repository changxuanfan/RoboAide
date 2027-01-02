# Start S02-02 with a resident and TIAGo Dual

In this [kitchen request](../benchmark/s02/tasks/s02-02/public.yaml), the resident asks for help loosening the lid on a jar of hawthorn jam. Both examples here load the standalone kitchen to keep this diagnostic small. The full benchmark loads the connected home by default. This check reconstructs the opening with the seated resident and the assigned robot. It ends before the robot handles either jar.

Run the [TIAGo Dual motion check](tiago-smoke.md) first. Keep that checkout, its verified assets, the 20 pinned robot files and the Python 3.13 environment. This adds Anny, the CPU build of PyTorch and their dependencies. The PyTorch wheel is for CPython 3.13 on Linux x86-64 (glibc 2.28 or newer). Anny builds a local cache from its bundled geometry on first use; leave at least 1 GiB for that cache in addition to the packages. Do not point it at an untrusted cache.

```bash
. .venv-tiago/bin/activate
python -m pip install --index-url https://pypi.org/simple --only-binary=:all: -c tools/requirements/lock.txt -r tools/requirements/tiago-task.txt
python -m pip check
python -IB tools/fetch_tiago.py --check
export PYTHONSAFEPATH=1 PYTHONNOUSERSITE=1 TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
export MUJOCO_GL=disable CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -IB tools/smoke_s02_02.py
```

The simulation runs offline. It verifies the request, robot and asset files, builds the assigned opening and reads the joints and both grippers. The first reading comes after 720 settling steps. The check then advances ten more 1 ms steps and reads the robot again. No renderer, model login or G1 walking weights are required.

Look for `"result": "PASS"`, `"warnings": 0`, `"settle_s": 0.72` and `"final_s": 0.73`. The check rejects a solver warning, instability or non-finite joint positions, velocities or accelerations at the settled state or after any of the ten steps. The second number in `scene.settled` counts stale saved poses and should be zero. Contact counts cover the entire room. They cannot tell you whether the robot touched the resident.

## See the kitchen through the head camera

After the setup above, try two `look` calls on the public [S02-02](../benchmark/s02/tasks/s02-02/public.yaml) opening. This optional CPU example needs Linux Mesa EGL with llvmpipe and the GLVND vendor file `/usr/share/glvnd/egl_vendor.d/50_mesa.json`. It selects the software device for this process only. No display, model account or Blender installation is required.

```bash
python -IB tools/look_s02_02.py kitchen-view
```

Open `kitchen-view/before.jpg` and `after.jpg`. TIAGo turns its head by 0.05 radians between the two views. Check `diagnostic.json` for the measured angles, renderer and image size. Choose a new directory on each run. This example checks the camera and head movement only.

**The proxy shows collision shapes.** Plain MuJoCo can show little more than the room shell because it hides the collision group used by the furniture. The diagnostic colors those shapes by body. Do not use the colors to judge materials, water levels or reflections.

This example explicitly selects `mujoco_proxy` and software EGL for S02-02. The proxy is available in S02, S06 and HOME. For the default material view install [Unreal](lumen.md).

## Record a short motion

Use the [local script example](offline.md) to turn the head and save an episode. Follow the [video guide](motion-preview.md) to inspect it from a second angle. Older runs require their original source and environment.
