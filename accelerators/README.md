# RM and native device dispatch

The Benchmark defaults to RM in both Production and Debug. The official MuJoCo 4.1.0
installation remains available through `--engine official`. Each process loads one engine.
Keep the same engine, bindings, plugins, device extension, source and assets for the entire
batch, including restart and explicit physics audits.

## Install RM

For a new installation, follow [the full setup](../docs/install.md#install-the-full-simulator). It includes both engines. The manual steps below are for developers rebuilding the native runtime.

Start in the checkout root with the [simulator dependencies](../docs/running.md#before-simulating-a-room)
and CPython 3.13. The tested target is Linux x86-64 with AVX, Clang 20, LLD 20, libc++ 20, CMake, Ninja, curl,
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
With Clang and `ld.lld-20` on PATH the RM engine uses ThinLTO. Without LLD the build
uses standard linking. The build log identifies the selected path. Use the same
linker on every host that must resume or replay the same recording. ThinLTO drops
private symbols with path-dependent suffixes before computing the build ID.
The scheduler build omits compiler debug sections that embed local paths.
With the same compiler, dependencies and build settings you can rebuild it in another
checkout. Keep the exact wheel and compiled extension for later playback. Runtime checks
still require identical binary hashes, including for recordings from earlier builds.
For an upstream update, repin the inputs, review every file listed in `patched`, build
the unmodified control and RM, and compare trajectories and recovery again.

## Run a Benchmark episode

With the scene and robot files installed, use a new output folder for each run.

```bash
printf '%s\n' '[{"tool":"wait","args":{"seconds":0.2}},{"tool":"done","args":{}}]' > "$work/actions.json"
python -m roboaide.harness run benchmark/s02/tasks/s02-02 --script "$work/actions.json" --runs "$work/runs" --images mujoco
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

All rooms and HOME use the same engine. Activity follows MuJoCo trees and
contacts across room boundaries. An object can wake when hit, moved directly,
or updated by a device writer. The robot's room does not determine eligibility.

* Sparse and dense passes use MuJoCo's covariance frame and sweep axis.
  Even a slight gap at the end of a step can generate a speculative contact.
  Keeping the same projection and float rounding on the sweep axis prevents a
  distant wake from changing those contacts when the active count crosses a
  threshold. Large models can compute this frame while another worker
  selects the collidable bodies. Both passes retain their input order.
  With at most 96 active bodies and flexes in a sparse pass, workers can
  project them independently before grouping their bounds in body order,
  12 per group. A worker first tests each passive object's loose bounds
  against a group, then against individual members.
  Only a possible overlap requires a tight projection. The workers own
  disjoint ranges of the pair buffer. The engine merges them in input order
  before the normal filters and final sort by body signature. Larger active
  sets use sweep and prune.
* For eligible lists of 96 to 1024 body pairs, workers can traverse rigid
  bounding volume trees in parallel. Each pair has room for 16 leaf hits in
  the unused part of the pair buffer. Deep or crowded traversals fall back
  to serial processing. The serial loop still handles exclusions, explicit
  pairs, swept tests, contact allocation and sorting in the original order.
* For large models the worker pool can process separate world subtrees in
  parallel during kinematics and the forward pass for force sensors. Each
  subtree retains parent order. The backward force sum stays in original order.
* The smooth Newton solve can use a compact system with at least 512 total
  degrees of freedom and at most one eighth awake. It checks tree boundaries,
  active mass rows, numeric ranges, metric terms and scratch space before
  dropping disconnected trees. A failed check selects the full solve.
  The warm-start cost can also use a reduced mass product after checking
  that all omitted acceleration differences are zero.
* With one active tree, the discrete Newton path can omit the stiffness
  matrix of fully sleeping simple flexes. Each step checks the sleep state
  again. A vertex wake, an interpolated flex or a second active tree
  restores the general assembly.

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

An idle button or door depends on its joint and local state, parameters and
calibration. A concrete device declares its complete `idle_inputs` signature
and decides whether it can pause in `_idle()`. A rocker with a damping output
must also match the live coefficient and the last applied value. Subclasses
without their own declaration use normal dispatch. The scheduler can use one
CPython dictionary watcher to invalidate those checks on edits. Its counters
hold no device references. Two dictionaries
sharing a counter can cause an extra check. If the watcher is unavailable,
the scheduler checks the values directly. Commands still see the latest clock.
Attachments also check live equality flags and recorded forces. A sealed suction
cup keeps integrating leakage and slip even when its pose is fixed.

The robot drivers still choose targets, gains and trajectories. The native
motor kernels evaluate the same per-step controls from live positions,
velocities, feed-forward forces and limits. Changes to `motors.pxi` also
require rebuilding the device extension.

## Compare runs

Run `python accelerators/check_collision.py` with both engines installed to compare
short collision cases in separate processes. These exercise serial and threaded
projection, near-tangent contacts, dense candidate lists, sleeping pose edits,
wake-up on collision and sensor forces without the scene pack. The sliding
plate cases check that waking a remote slider across the one-eighth threshold
preserves local contacts, forces and motion in both engines. The row tests
exercise parallel tree traversal, overflow fallback and swept contacts with
explicit pairs and exclusions.

With the scene pack, use `python tools/verify_physics.py --move --tasks all` to compare
the assigned openings. See [physics checks](../docs/assets.md) for timing scope.
The default four MuJoCo workers can run beside the calling thread. A single
simulator can therefore use five CPU cores during parallel stages. The
number of workers is independent of the number of simultaneous episodes.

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
Repeat without `--audit` for timing. Add `--kitchen` for a 6,700-step moving-base
probe in S02-02. The default 1,840-step HOME probe in H02-04 turns the head and waits. Timings exclude
startup from loop_s. Neither test uses image generation, an LLM or a successful
manipulation. A different thread count requires a fresh process.

## Recording size

```bash
PYTHONPATH=. python tools/recording_size.py candidate/episode
```

See the [retention policy](../docs/recordings.md) for the two recording modes and the rolling recovery file.
