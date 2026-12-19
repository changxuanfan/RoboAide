# RM and native device dispatch

The Benchmark defaults to RM in both Production and Debug. The official MuJoCo 4.1.0
installation remains available through `--engine official`. Each process loads one engine.
Keep the same engine, bindings, plugins, device extension, source and assets for the entire
batch, including restart and explicit physics audits.

## Install RM

For a new installation, follow [the full setup](../docs/install.md#install-the-full-simulator). It includes both engines. The manual steps below are for developers rebuilding the native runtime.

Start in the checkout root with the [simulator dependencies](../docs/running.md#before-simulating-a-room)
and CPython 3.13. The tested target is Linux x86-64 with AVX, Clang 20, libc++ 20, CMake, Ninja, curl,
patch and the Python development headers. Use a clean directory without spaces for the build.
The source download is about 90 MB. The installer writes the core under `.rm/` and builds
the device extension in place. It leaves the system installation unchanged.

```bash
python -m pip install 'Cython>=3,<4' 'setuptools>=77' wheel
work=$(mktemp -d)
CC=clang-20 CXX="$PWD/accelerators/rm/clang++.sh" python accelerators/rm/build.py "$work/inputs" "$work/build" --fetch --arm RM
CC=clang-20 python accelerators/install.py "$work"/build/dist/mujoco_core-*.whl
python -m pytest --physics-engine rm
python -m pytest --physics-engine official
```

The source and patched file checksums are in [lock.json](rm/lock.json). Omit `--fetch`
to use the verified input cache offline. Use `--arm A` in a separate directory to
build the unmodified source control for development. Only install trusted local wheels.
The scheduler build omits compiler debug sections that embed local paths.
With the same compiler, dependencies and build settings you can rebuild it in another
checkout. Keep the exact wheel and compiled extension for later playback. Runtime checks
still require identical binary hashes, including for recordings from earlier builds.
For an upstream update, repin the inputs, review the two modified source files, build
the unmodified control and RM, and compare trajectories and recovery again.

## Run a Benchmark episode

With the scene and robot files installed, use a new output folder for each run.

```bash
printf '%s\n' '[{"tool":"wait","args":{"seconds":0.2}},{"tool":"done","args":{}}]' > "$work/actions.json"
python -m roboaide.harness run benchmark/s02/tasks/d02-06 --script "$work/actions.json" --runs "$work/runs" --images mujoco
python -m roboaide.harness review "$work"/runs/*
```

`--images mujoco` selects the diagnostic image backend only. Omit that option to use
the normal camera renderer.
[Render the motion for human review](../docs/motion-preview.md). Add `--debug` to retain requested RGB and depth images. A batch may
set top-level `engine: official` or `engine: rm`. Set `dev.debug: true` for a Debug batch.
The engine selection and native fingerprints are frozen with the batch.

Python callers can pass `engine="official"` to `run_task`, `run_inproc` or `prepare_run`.
If importing drivers or scene modules first, call `roboaide.acceleration.configure()`
before those imports. An incompatible loaded engine, missing RM installation or missing
native scheduler stops the launch. Start a new process to change engines.

## What runs in native code

For bodies with multiple collision shapes, RM computes spatial velocity once in the original joint order. With at least 512 eligible bodies, compatible threaded configurations can divide projection work among workers. The next stage can reuse each shape’s displacement from that same collision pass. If broadphase results grow into the scratch area, the engine discards that cache. No values are carried into the next step.

RM reuses motion bounds within a collision pass. It caches body bounds by collision mask where possible. For eligible rigid pairs with at least 32 geometry combinations, a conservative sphere test eliminates distant pairs in groups of four when AVX is available. The remaining candidates go through the original swept test in the original order. Custom callbacks and insufficient scratch space use the general path. Defining `ROBOAIDE_CHECK_SCREEN` checks rejections against the original filter.

**Upgrading RM** requires rebuilding the wheel with the current patch. Use a fresh
checkout for the new installation and preserve the old checkout, core and scheduler
together to read earlier recordings. An existing wheel does not acquire changes to the source patch.
The device scheduler runs in HOME and in the six individual rooms. Rebuild the
device extension after scheduler changes, even if the core wheel is unchanged:

```bash
CC=clang-20 python accelerators/devices/build.py build_ext --inplace --force
```

The scheduler preserves execution order, immediate writes, original periods,
sleep and wake transitions. A phase table skips devices that are not due. Eligible buttons, latches, rockers and dials skip idempotent updates. Attached lids and hanging objects only read poses when their current state needs them. Held buttons keep their original time increments.
Custom readers, locks and output changes use the general path. Contact helpers select
indices and check sleeping joint positions before rebuilding the changed-tree list. Live forces are read at the original cadence.

## Compare runs

Run `python accelerators/check_collision.py` with both engines installed to compare short collision cases in separate processes. These exercise serial and threaded projection, near-tangent contacts and dense candidate lists without the scene pack.

Use a fresh output path per run. Pin CPU sets to one NUMA node. Test both orders,
warm inputs, and use identical assets, threads and CPU affinity for paired timings.

```bash
export MUJOCO_GL=disable OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PYTHONPATH=. python accelerators/measure.py baseline --engine official --audit
PYTHONPATH=. python accelerators/measure.py candidate --audit
cmp baseline/ticks candidate/ticks
cmp baseline/episode/motion.bin candidate/episode/motion.bin
```

Compare the loop times in `timing.json`.
Repeat without `--audit` for timing. Add `--kitchen` for a 7,160-step moving-base
probe. The default 1,840-step HOME probe turns the head and waits. Timings exclude
startup from loop_s. Neither test uses image generation, an LLM or a successful
manipulation. A different thread count requires a fresh process.

## Recording size

```bash
PYTHONPATH=. python tools/recording_size.py candidate/episode
```

See the [retention policy](../docs/recordings.md) for the two recording modes and the rolling recovery file.
